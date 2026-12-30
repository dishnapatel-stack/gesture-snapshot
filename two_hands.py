import math
import sys
import time

import cv2
import mediapipe as mp

import stage1
import stage2
import stage4
import stage5
from box import MIN_SIZE

from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication

MATCH_DISTANCE = 0.25   # furthest a hand can move between two frames


class Hand:
    """Smoothing and pinch state for one hand."""

    def __init__(self):
        self.fx, self.fy = stage2.OneEuroFilter(), stage2.OneEuroFilter()
        self.pinching = False
        self.change_frames = 0

    def update(self, marks, w, h, t):
        self.last_seen = time.monotonic()
        self.palm = (marks[9].x, marks[9].y)
        self.pose = stage5.get_pose(marks, w, h)
        ratio = stage2.pinch_ratio(marks, w, h)
        if self.pinching:
            changed = ratio > stage2.PINCH_END
        else:
            changed = ratio < stage2.PINCH_START
        self.change_frames = self.change_frames + 1 if changed else 0
        if self.change_frames >= 2:
            self.pinching = not self.pinching
            self.change_frames = 0
        x = stage2.to_screen((marks[4].x + marks[8].x) / 2)
        y = stage2.to_screen((marks[4].y + marks[8].y) / 2)
        self.cursor = (self.fx.update(x, t), self.fy.update(y, t))


class TwoHandInput:
    def __init__(self):
        if not stage1.MODEL_PATH.exists():
            raise SystemExit("Run stage1.py once first to download the model.")
        self.camera = cv2.VideoCapture(stage1.CAMERA_INDEX, cv2.CAP_DSHOW)
        if not self.camera.isOpened():
            raise SystemExit("Could not open the webcam.")
        vision = mp.tasks.vision
        self.tracker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_buffer=stage1.MODEL_PATH.read_bytes()
                ),
                running_mode=vision.RunningMode.LIVE_STREAM,
                num_hands=2,
                result_callback=stage2.on_result,
            )
        )
        self.hands = []
        self.last_timestamp = -1
        self.last_processed = -1

    def match(self, detections, w, h, t):
        """Work out which detection belongs to which known hand."""
        unique = []
        for marks in detections:
            # Sometimes one hand is reported twice, so skip duplicates
            if all(math.hypot(marks[9].x - u[9].x, marks[9].y - u[9].y) > 0.05
                   for u in unique):
                unique.append(marks)

        pairs = sorted(
            ((math.hypot(m[9].x - hand.palm[0], m[9].y - hand.palm[1]), i, j)
             for i, m in enumerate(unique)
             for j, hand in enumerate(self.hands)),
        )
        used_marks, used_hands = set(), set()
        for distance, i, j in pairs:
            if (distance < MATCH_DISTANCE
                    and i not in used_marks and j not in used_hands):
                self.hands[j].update(unique[i], w, h, t)
                used_marks.add(i)
                used_hands.add(j)

        for i, marks in enumerate(unique):
            if i not in used_marks:
                hand = Hand()
                hand.update(marks, w, h, t)
                self.hands.append(hand)
        # Keep the two most recently seen hands, without swapping their order
        if len(self.hands) > 2:
            newest = sorted(self.hands, key=lambda k: k.last_seen)[-2:]
            self.hands = [k for k in self.hands if k in newest]

    def read(self):
        ok, frame = self.camera.read()
        if not ok:
            return None
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(int(time.monotonic() * 1000), self.last_timestamp + 1)
        self.last_timestamp = timestamp
        self.tracker.detect_async(image, timestamp)

        with stage2.lock:
            result_time, detections = stage2.latest
        if detections and result_time != self.last_processed:
            self.last_processed = result_time
            self.match(detections, w, h, result_time / 1000)

        now = time.monotonic()
        self.hands = [k for k in self.hands
                      if now - k.last_seen <= stage2.LOST_GRACE]
        for marks in detections:
            stage1.draw_hand(frame, marks)
        return frame

    def close(self):
        self.tracker.close()
        self.camera.release()


class TwoHandThread(stage4.HandThread):
    def run(self):
        source = None
        try:
            source = TwoHandInput()
            while not self.isInterruptionRequested():
                frame = source.read()
                if frame is None:
                    self.failed.emit("Could not read from the webcam.")
                    break
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (320, int(320 * h / w)))
                small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                sh, sw = small.shape[:2]
                image = QImage(small.data, sw, sh, small.strides[0],
                               QImage.Format.Format_RGB888).copy()
                hands = [(k.cursor, k.pinching, k.pose) for k in source.hands]
                self.updated.emit(hands, False, image)
        except (Exception, SystemExit) as error:
            self.failed.emit(str(error))
        finally:
            if source:
                source.close()


class TwoHandOverlay(stage5.CaptureOverlay):
    def __init__(self, screen):
        super().__init__(screen)
        self.dots = []              # (position, pinching) for each hand
        self.stretching = False     # both hands are setting the corners
        self.wait_release = False   # ignore pinches until all are released
        self.before = None

    def on_hand(self, hands, _pinching, _image):
        if self.capturing:
            return
        w, h = self.selection.width, self.selection.height
        self.dots = [((c[0] * w, c[1] * h), pinch and pose != "fist")
                     for c, pinch, pose in hands]
        pinched = [point for point, pinch in self.dots if pinch]
        self.cursor_pos = self.dots[0][0] if self.dots else None

        if len(pinched) == 2:
            self.stretch(*pinched)
        else:
            self.one_hand(pinched)
        self.update_hold(hands, pinched)
        self.update()

    def stretch(self, a, b):
        if not self.stretching:
            self.selection.update(None, False)   # end any one-hand drag
            self.before = self.selection.box
            self.stretching = True
        self.selection.box = (min(a[0], b[0]), min(a[1], b[1]),
                              max(a[0], b[0]), max(a[1], b[1]))

    def one_hand(self, pinched):
        selection = self.selection
        if self.stretching:
            # One hand let go: lock the box
            self.stretching = False
            self.wait_release = True
            l, t, r, b = selection.box or (0, 0, 0, 0)
            if r - l < MIN_SIZE or b - t < MIN_SIZE:
                selection.box = self.before

        if not pinched:
            self.wait_release = False
            selection.update(None, False)
        elif not self.wait_release:
            point = pinched[0]
            if (selection.mode == "idle"
                    and selection.hit_test(*point)[0] == "create"):
                self.wait_release = True   # empty space: wait for 2nd hand
            else:
                selection.update(point, True)

    def update_hold(self, hands, pinched):
        if self.selection.box is None or pinched:
            self.hold.reset()
            self.progress = 0.0
            return
        pose = "other"
        for (point, _), (_, _, hand_pose) in zip(self.dots, hands):
            if hand_pose in ("palm", "fist"):
                pose = hand_pose
                self.cursor_pos = point   # draw the ring on this hand
                break
        self.progress = self.hold.update(pose)
        if self.progress >= 1.0:
            action = self.hold.pose
            self.hold.reset()
            self.progress = 0.0
            if action == "palm":
                self.start_capture()
            else:
                self.clear()
                self.show_message("Cancelled")

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(0, 0, 0), 2))
        for point, pinch in self.dots:
            mode = self.selection.hit_test(*point)[0]
            color = stage4.COLORS["idle" if mode == "create" else mode]
            if pinch:
                color = stage4.COLORS["create"]
            size = 14 if pinch else 9
            painter.setBrush(color)
            painter.drawEllipse(QPointF(*point), size, size)


def main():
    app = QApplication(sys.argv)
    overlay = TwoHandOverlay(app.primaryScreen())
    controls = stage4.ControlWindow(overlay)
    overlay.controls = controls

    thread = TwoHandThread()
    thread.updated.connect(overlay.on_hand)
    thread.updated.connect(controls.on_hand)
    thread.failed.connect(controls.on_failed)

    overlay.show()
    controls.show()
    # Move the camera window to the top-right corner
    margin = 10
    area = app.primaryScreen().availableGeometry()
    frame = controls.frameGeometry()   # includes the title bar and borders
    controls.move(area.right() - frame.width() - margin + 1,
                  area.top() + margin)
    # controls.showMinimized()
    thread.start()

    exit_code = app.exec()
    thread.requestInterruption()
    thread.wait(5000)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()