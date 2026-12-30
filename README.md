# Gesture Snapshot

Take screenshots on Windows using only hand gestures and a webcam.

## Gestures
- **Pinch with both hands:** stretch open a selection box
- **Pinch with one hand:** move the box, or resize it from a corner
- **High five (hold):** capture, save and copy to clipboard
- **Fist (hold):** cancel

## Setup (Python 3.12)
```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python two_hands.py
```

Pinch settings are in `stage2.py` and may need tuning for your hand.

Built with MediaPipe, OpenCV and PySide6.