import math
import sys
import time
from datetime import datetime
from pathlib import Path

import stage2
import stage4            # loads MediaPipe before PySide6

import mss
import mss.tools
from PySide6.QtCore import QPointF, QRectF, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication

# --- Settings to tune ---
HOLD_TIME = 1.5      # seconds to hold a palm or fist
HOLD_GRACE = 0.2     # ignore tracking glitches shorter than this
HIDE_DELAY = 150     # ms for our windows to vanish before capturing
MIN_SPREAD = 1.0     # index-to-little fingertip gap, in palm lengths
MIN_THUMB = 0.7      # thumb-to-index fingertip gap, in palm lengths
MIN_STRAIGHT = 0.95  # 1.0 = perfectly straight finger

FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]   # (tip, middle joint)


def get_pose(hand, w, h):
    """Return 'palm', 'fist' or 'other'."""
    def dist(a, b):
        return math.hypot((hand[a].x - hand[b].x) * w,
                          (hand[a].y - hand[b].y) * h)

    if all(dist(tip, 0) < dist(joint, 0) for tip, joint in FINGERS):
        return "fist"

    def straightness(tip):
        # Direct knuckle-to-tip distance / distance along the finger
        along = sum(dist(i, i + 1) for i in range(tip - 3, tip))
        return dist(tip - 3, tip) / max(along, 1e-6)

    palm = max(dist(0, 9), 1e-6)
    straight = all(straightness(tip) > MIN_STRAIGHT
                   and dist(tip, 0) > 1.1 * dist(joint, 0)
                   for tip, joint in FINGERS)
    spread = dist(8, 20) / palm > MIN_SPREAD
    thumb_out = dist(4, 8) / palm > MIN_THUMB

    # Middle finger must point up, not sideways or down
    up = (hand[0].y - hand[12].y) * h
    sideways = abs(hand[12].x - hand[0].x) * w
    upright = up > sideways

    if straight and spread and thumb_out and upright:
        return "palm"
    return "other"


class HoldTimer:
    """Measures how long the same pose has been held."""

    def __init__(self):
        self.pose = None
        self.start = 0.0
        self.last_seen = 0.0

    def reset(self):
        self.pose = None

    def update(self, pose):
        """Return progress from 0 to 1."""
        now = time.monotonic()
        if pose in ("palm", "fist"):
            if pose != self.pose:
                self.pose, self.start = pose, now
            self.last_seen = now
        elif self.pose and now - self.last_seen > HOLD_GRACE:
            self.reset()
        if self.pose is None:
            return 0.0
        return min((now - self.start) / HOLD_TIME, 1.0)


class CaptureOverlay(stage4.Overlay):
    def __init__(self, screen):
        super().__init__(screen)
        self.hold = HoldTimer()
        self.progress = 0.0
        self.capturing = False
        self.controls = None
        self.message = ""
        self.message_until = 0.0

    def show_message(self, text):
        self.message = text
        self.message_until = time.monotonic() + 2.5
        self.update()

    def on_hand(self, cursor, pinching, image):
        if self.capturing:
            return
        with stage2.lock:
            _, hands = stage2.latest
        pose = "other"
        if hands:
            pose = get_pose(hands[0], image.width(), image.height())

        # A fist can look like a pinch, so it must not drag the box
        super().on_hand(cursor, pinching and pose != "fist", image)

        if self.selection.box is None or self.selection.mode != "idle":
            self.hold.reset()
            self.progress = 0.0
            return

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

    def start_capture(self):
        self.capturing = True
        self.setWindowOpacity(0)
        self.controls.setWindowOpacity(0)
        QTimer.singleShot(HIDE_DELAY, self.finish_capture)

    def finish_capture(self):
        try:
            path = self.save_screenshot()
            QApplication.clipboard().setImage(QImage(str(path)))
            self.selection.box = None
            print("Saved:", path)
            self.show_message("Saved and copied to clipboard")
        except Exception as error:
            print("Capture failed:", error)
            self.show_message("Capture failed, see terminal")
        finally:
            self.setWindowOpacity(1)
            self.controls.setWindowOpacity(1)
            self.capturing = False

    def save_screenshot(self):
        pictures = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.PicturesLocation)
        folder = Path(pictures) / "Gesture Snapshot"
        folder.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("snapshot_%Y-%m-%d_%H-%M-%S.png")
        path = folder / name

        # Capture the whole main screen with Qt
        screen = QApplication.primaryScreen()
        full = screen.grabWindow(0).toImage()
        if full.isNull():
            raise RuntimeError("Qt could not capture the screen")
        full.setDevicePixelRatio(1)

        # Find where the box really is on that screen, then convert to pixels
        area = screen.geometry()
        sx = full.width() / area.width()
        sy = full.height() / area.height()
        l, t, r, b = self.selection.box
        p1 = self.mapToGlobal(QPointF(l, t)) - QPointF(area.topLeft())
        p2 = self.mapToGlobal(QPointF(r, b)) - QPointF(area.topLeft())
        left, top = round(p1.x() * sx), round(p1.y() * sy)
        width = round(p2.x() * sx) - left
        height = round(p2.y() * sy) - top

        if not full.copy(left, top, width, height).save(str(path)):
            raise RuntimeError("Could not save the image")

        print("Screen:", area, "| Overlay:", self.geometry())
        print(f"Scale {sx:.2f} | Box {left}, {top}, {width} x {height}")
        return path

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Countdown ring: green to capture, red to cancel
        if self.progress > 0 and self.cursor_pos:
            x, y = self.cursor_pos
            color = QColor(0, 255, 0)
            if self.hold.pose == "fist":
                color = QColor(255, 60, 60)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color, 6))
            painter.drawArc(QRectF(x - 30, y - 30, 60, 60),
                            90 * 16, int(-360 * 16 * self.progress))

        if time.monotonic() < self.message_until:
            area = QRectF(self.width() / 2 - 200, 40, 400, 50)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 200))
            painter.drawRoundedRect(area, 10, 10)
            painter.setPen(QColor(255, 255, 255))
            painter.setFont(QFont("Segoe UI", 13))
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, self.message)


def main():
    app = QApplication(sys.argv)
    overlay = CaptureOverlay(app.primaryScreen())
    controls = stage4.ControlWindow(overlay)
    overlay.controls = controls

    thread = stage4.HandThread()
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
    thread.start()

    exit_code = app.exec()
    thread.requestInterruption()
    thread.wait(5000)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()