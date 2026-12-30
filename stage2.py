import math
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

import stage1

# --- Settings to tune ---
PINCH_START = 0.14   # pinch begins below this
PINCH_END = 0.18     # pinch ends above this
MARGIN = 0.2         # camera border ignored on each side
MIN_CUTOFF = 1.0     # lower = steadier when still, but more lag
BETA = 10.0           # higher = less lag when moving fast
LOST_GRACE = 0.3     # seconds the hand can vanish before we let go
PREVIEW_W, PREVIEW_H = 960, 540

vision = mp.tasks.vision
lock = threading.Lock()
latest = (-1, [])    # (timestamp in ms, hands)


def on_result(result, image, timestamp_ms):
    global latest
    with lock:
        latest = (timestamp_ms, result.hand_landmarks)


class OneEuroFilter:
    """Smooths a lot when the hand is slow, and less when it is fast."""

    def __init__(self):
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def alpha(cutoff, dt):
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def update(self, x, t):
        if self.x is None:
            self.x, self.t = x, t
            return x
        dt = max(t - self.t, 1e-3)
        speed = (x - self.x) / dt
        self.dx += self.alpha(1.0, dt) * (speed - self.dx)
        cutoff = MIN_CUTOFF + BETA * abs(self.dx)
        self.x += self.alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


def pinch_ratio(hand, w, h):
    """Thumb-to-index distance divided by palm size."""
    def dist(a, b):
        return math.hypot((hand[a].x - hand[b].x) * w,
                          (hand[a].y - hand[b].y) * h)
    return dist(4, 8) / max(dist(0, 9), 1e-6)


def to_screen(v):
    """Stretch the central camera area to the full 0-1 range."""
    return min(max((v - MARGIN) / (1 - 2 * MARGIN), 0.0), 1.0)


def main():
    if not stage1.MODEL_PATH.exists():
        raise SystemExit("Run stage1.py once first to download the model.")

    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=stage1.MODEL_PATH.read_bytes()
        ),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        result_callback=on_result,
    )

    camera = cv2.VideoCapture(stage1.CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam.")

    fx, fy = OneEuroFilter(), OneEuroFilter()
    cursor = None
    pinching = False
    ratio = 0.0
    last_seen = 0.0
    last_processed = -1
    last_timestamp = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read from the webcam.")
                    break

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
                last_timestamp = timestamp
                tracker.detect_async(image, timestamp)

                with lock:
                    result_time, hands = latest

                # Only process each tracking result once
                if hands and result_time != last_processed:
                    last_processed = result_time
                    last_seen = time.monotonic()
                    hand = hands[0]

                    ratio = pinch_ratio(hand, w, h)
                    if pinching and ratio > PINCH_END:
                        pinching = False
                        print("Pinch ended")
                    elif not pinching and ratio < PINCH_START:
                        pinching = True
                        print("Pinch started")

                    # Cursor = midpoint between thumb tip and index tip
                    x = to_screen((hand[4].x + hand[8].x) / 2)
                    y = to_screen((hand[4].y + hand[8].y) / 2)
                    t = result_time / 1000
                    cursor = (fx.update(x, t), fy.update(y, t))

                # Hand gone for too long: let go and reset
                if cursor and time.monotonic() - last_seen > LOST_GRACE:
                    if pinching:
                        print("Pinch ended (hand lost)")
                    cursor, pinching = None, False
                    fx, fy = OneEuroFilter(), OneEuroFilter()

                # Camera window
                for hand in hands:
                    stage1.draw_hand(frame, hand)
                cv2.rectangle(frame,
                              (int(MARGIN * w), int(MARGIN * h)),
                              (int((1 - MARGIN) * w), int((1 - MARGIN) * h)),
                              (255, 200, 0), 1)
                cv2.putText(frame, f"Pinch ratio: {ratio:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                # Preview window, standing in for your real screen
                preview = np.zeros((PREVIEW_H, PREVIEW_W, 3), np.uint8)
                if cursor:
                    point = (int(cursor[0] * (PREVIEW_W - 1)),
                             int(cursor[1] * (PREVIEW_H - 1)))
                    color = (0, 255, 0) if pinching else (255, 255, 255)
                    cv2.circle(preview, point, 14 if pinching else 9, color, -1)

                cv2.imshow("Camera", frame)
                cv2.imshow("Screen preview", preview)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()