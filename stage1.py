import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
CAMERA_INDEX = 0

# Pairs of landmark numbers to join with lines
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # little
    (0, 17),                                 # palm edge
]

vision = mp.tasks.vision
lock = threading.Lock()
latest_hands = []


def on_result(result, image, timestamp_ms):
    """MediaPipe calls this from another thread when a result is ready."""
    global latest_hands
    with lock:
        latest_hands = result.hand_landmarks


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    # Landmarks run from 0 to 1, so scale them to pixels
    points = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], (0, 200, 0), 2)
    for i, point in enumerate(points):
        # Thumb tip (4) and index tip (8) are red: we need them for pinching
        color = (0, 0, 255) if i in (4, 8) else (255, 255, 255)
        cv2.circle(frame, point, 5, color, -1)


def main():
    if not MODEL_PATH.exists():
        print("Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=MODEL_PATH.read_bytes()
        ),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        result_callback=on_result,
    )

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam.")

    last_timestamp = -1
    last_time = time.perf_counter()
    fps = 0.0

    try:
        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read from the webcam.")
                    break

                frame = cv2.flip(frame, 1)  # mirror view
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # Timestamps must always increase
                timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
                last_timestamp = timestamp
                tracker.detect_async(image, timestamp)

                with lock:
                    hands = latest_hands
                for hand in hands:
                    draw_hand(frame, hand)

                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
                last_time = now
                cv2.putText(frame, f"FPS: {fps:.0f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                cv2.imshow("Gesture Snapshot - Stage 1", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):  # Esc or q
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()