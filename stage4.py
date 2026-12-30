import sys

import cv2
import stage3            # keep above PySide6 so MediaPipe loads first
from box import SelectionBox

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget
)

COLORS = {
    "idle": QColor(255, 255, 255),
    "create": QColor(0, 255, 0),
    "move": QColor(0, 200, 255),
    "resize": QColor(255, 165, 0),
}


class HandThread(QThread):
    """Runs the camera and tracking so the windows never freeze."""

    updated = Signal(object, bool, QImage)   # cursor, pinching, camera image
    failed = Signal(str)

    def run(self):
        hand_input = None
        try:
            hand_input = stage3.HandInput()
            while not self.isInterruptionRequested():
                frame = hand_input.read()
                if frame is None:
                    self.failed.emit("Could not read from the webcam.")
                    break
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (320, int(320 * h / w)))
                small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                sh, sw = small.shape[:2]
                image = QImage(small.data, sw, sh, small.strides[0],
                               QImage.Format.Format_RGB888).copy()
                self.updated.emit(hand_input.cursor, hand_input.pinching, image)
        except (Exception, SystemExit) as error:
            self.failed.emit(str(error))
        finally:
            if hand_input:
                hand_input.close()


class Overlay(QWidget):
    """Transparent, click-through window covering the main screen."""

    def __init__(self, screen):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool                      # no taskbar button
            | Qt.WindowType.WindowTransparentForInput # clicks pass through
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        area = screen.geometry()
        self.setGeometry(area)
        self.selection = SelectionBox(area.width(), area.height())
        self.cursor_pos = None

    def on_hand(self, cursor, pinching, _image):
        self.cursor_pos = None
        if cursor:
            self.cursor_pos = (cursor[0] * self.selection.width,
                               cursor[1] * self.selection.height)
        self.selection.update(self.cursor_pos, pinching)
        self.update()   # ask Qt to repaint

    def clear(self):
        if self.selection.mode == "idle":
            self.selection.box = None
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        selection = self.selection

        if selection.box:
            l, t, r, b = selection.box
            rect = QRectF(l, t, r - l, b - t)

            # Dim everything outside the box
            shade = QPainterPath()
            shade.addRect(QRectF(self.rect()))
            shade.addRect(rect)
            painter.fillPath(shade, QColor(0, 0, 0, 90))

            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(COLORS["idle"], 2))
            painter.drawRect(rect)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(COLORS["resize"])
            for x, y in selection.corners():
                painter.drawEllipse(QPointF(x, y), 7, 7)

        if self.cursor_pos:
            mode = selection.mode
            if mode == "idle":
                mode = selection.hit_test(*self.cursor_pos)[0]
            size = 9 if selection.mode == "idle" else 14
            # Dark outline keeps the dot visible on white pages
            painter.setPen(QPen(QColor(0, 0, 0), 2))
            painter.setBrush(COLORS[mode])
            painter.drawEllipse(QPointF(*self.cursor_pos), size, size)


class ControlWindow(QWidget):
    """Small window with the camera view and buttons."""

    def __init__(self, overlay):
        super().__init__()
        self.setWindowTitle("Gesture Snapshot")
        self.camera_label = QLabel("Starting camera...")
        self.camera_label.setMinimumSize(320, 180)
        clear_button = QPushButton("Clear box")
        clear_button.clicked.connect(overlay.clear)
        quit_button = QPushButton("Quit")
        quit_button.clicked.connect(self.close)

        layout = QVBoxLayout(self)
        layout.addWidget(self.camera_label)
        layout.addWidget(clear_button)
        layout.addWidget(quit_button)

    def on_hand(self, _cursor, _pinching, image):
        self.camera_label.setPixmap(QPixmap.fromImage(image))

    def on_failed(self, message):
        QMessageBox.critical(self, "Gesture Snapshot", message)
        self.close()

    def closeEvent(self, event):
        event.accept()
        QApplication.quit()


def main():
    app = QApplication(sys.argv)
    overlay = Overlay(app.primaryScreen())
    controls = ControlWindow(overlay)

    thread = HandThread()
    thread.updated.connect(overlay.on_hand)
    thread.updated.connect(controls.on_hand)
    thread.failed.connect(controls.on_failed)

    overlay.show()
    controls.show()
    thread.start()

    exit_code = app.exec()
    thread.requestInterruption()
    thread.wait(5000)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()