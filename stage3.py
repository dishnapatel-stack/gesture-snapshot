import time

import cv2
import mediapipe as mp
import numpy as np

import stage1
import stage2
from box import SelectionBox

W, H = stage2.PREVIEW_W, stage2.PREVIEW_H
COLORS = {
    "idle": (255, 255, 255),
    "create": (0, 255, 0),
    "move": (255, 200, 0),
    "resize": (0, 165, 255),
}


class HandInput:
    """Turns webcam frames into a cursor position and a pinch state."""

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
                num_hands=1,
                result_callback=stage2.on_result,
            )
        )
        self.last_timestamp = -1
        self.last_processed = -1
        self.last_seen = 0.0
        self.reset()

    def reset(self):
        self.cursor = None       # (x, y), each from 0 to 1
        self.pinching = False
        self.change_frames = 0
        self.ratio = 1.0
        self.fx = stage2.OneEuroFilter()
        self.fy = stage2.OneEuroFilter()

    def read(self):
        """Process one frame. Returns the image, or None on failure."""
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
            result_time, hands = stage2.latest

        if hands and result_time != self.last_processed:
            self.last_processed = result_time
            self.last_seen = time.monotonic()
            hand = hands[0]
            self.ratio = stage2.pinch_ratio(hand, w, h)

            # A change must last 2 frames to count
            if self.pinching:
                changed = self.ratio > stage2.PINCH_END
            else:
                changed = self.ratio < stage2.PINCH_START
            self.change_frames = self.change_frames + 1 if changed else 0
            if self.change_frames >= 2:
                self.pinching = not self.pinching
                self.change_frames = 0

            x = stage2.to_screen((hand[4].x + hand[8].x) / 2)
            y = stage2.to_screen((hand[4].y + hand[8].y) / 2)
            t = result_time / 1000
            self.cursor = (self.fx.update(x, t), self.fy.update(y, t))

        if self.cursor and time.monotonic() - self.last_seen > stage2.LOST_GRACE:
            self.reset()

        for hand in hands:
            stage1.draw_hand(frame, hand)
        state = "PINCH" if self.pinching else "open"
        cv2.putText(frame, f"{self.ratio:.2f} {state}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        return frame

    def close(self):
        self.tracker.close()
        self.camera.release()


def draw(selection, cursor):
    canvas = np.zeros((H, W, 3), np.uint8)
    # While idle, preview what a pinch here would do
    mode = selection.mode
    if mode == "idle" and cursor:
        mode = selection.hit_test(*cursor)[0]
    color = COLORS[mode]

    if selection.box:
        l, t, r, b = (int(v) for v in selection.box)
        cv2.rectangle(canvas, (l, t), (r, b), (255, 255, 255), 2)
        for corner in selection.corners():
            cv2.circle(canvas, (int(corner[0]), int(corner[1])), 7,
                       COLORS["resize"], -1)
        cv2.putText(canvas, f"{r - l} x {b - t}", (l, max(t - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if cursor:
        size = 9 if selection.mode == "idle" else 14
        cv2.circle(canvas, (int(cursor[0]), int(cursor[1])), size, color, -1)
        cv2.putText(canvas, mode, (10, H - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return canvas


def main():
    hand_input = HandInput()
    selection = SelectionBox(W, H)
    try:
        while True:
            frame = hand_input.read()
            if frame is None:
                print("Could not read from the webcam.")
                break
            cursor = None
            if hand_input.cursor:
                cursor = (hand_input.cursor[0] * W, hand_input.cursor[1] * H)
            selection.update(cursor, hand_input.pinching)

            cv2.imshow("Camera", frame)
            cv2.imshow("Screen preview", draw(selection, cursor))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("c") and selection.mode == "idle":
                selection.box = None
            if key in (27, ord("q")):
                break
    finally:
        hand_input.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()