"""Reusable widgets: camera views, the 3D twin, finger bars, history plot and step windows."""

from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..driver import FINGERS, NUM_DOF
from ..session import Snapshot
from .style import BLUE, FINGER_LABELS, GREEN, MUTED, ORANGE, RED

HISTORY_S = 10.0


class Bridge(QObject):
    """Carries messages from worker threads to the GUI thread."""

    message = Signal(str)
    routine_done = Signal(str)


def _pixmap(rgb: np.ndarray, size) -> QPixmap:
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(image).scaled(
        size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )


class VideoView(QLabel):
    def __init__(self, placeholder: str = "Camera off", min_size: tuple[int, int] = (480, 360)):
        super().__init__(placeholder)
        self.placeholder = placeholder
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(*min_size)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:#111; color:{MUTED}; font-size:16px; border-radius:6px;")

    def show_frame(self, frame: np.ndarray | None) -> None:
        if frame is None:
            self.setPixmap(QPixmap())
            self.setText(self.placeholder)
            return
        self.setPixmap(_pixmap(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), self.size()))


class TwinView(QLabel):
    """3D model of the hand posed from the measured angles; drag to rotate, scroll to zoom."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:#000; color:{MUTED}; font-size:14px; border-radius:6px;")
        self.setWordWrap(True)
        self.setToolTip("Digital twin of the hand. Drag to rotate, scroll to zoom.")
        self.renderer = None
        self._drag = None
        self._shown: tuple | None = None
        try:
            from ..twin.view import TwinRenderer

            self.renderer = TwinRenderer()
        except Exception as exc:  # no GPU/EGL, missing system libraries
            self.setText(f"3D view unavailable:\n{exc}")

    def show_angles(self, angles: np.ndarray) -> None:
        key = (tuple(np.round(angles)), self.width(), self.height())
        if self.renderer is None or key == self._shown:
            return
        self._shown = key
        self.setPixmap(_pixmap(np.ascontiguousarray(self.renderer.render(angles)), self.size()))

    def mousePressEvent(self, event) -> None:
        self._drag = event.position()

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None

    def mouseMoveEvent(self, event) -> None:
        if self.renderer is None or self._drag is None:
            return
        delta = event.position() - self._drag
        self._drag = event.position()
        self.renderer.orbit(delta.x(), delta.y())
        self._shown = None

    def wheelEvent(self, event) -> None:
        if self.renderer is not None:
            self.renderer.zoom(event.angleDelta().y() / 120)
            self._shown = None

    def close_renderer(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class FingerBars(QWidget):
    """Per-actuator closure: filled bar = webcam target, line = measured on the hand,
    blue ticks = predicted by the shadow twin."""

    def __init__(self):
        super().__init__()
        self.target: np.ndarray | None = None
        self.actual = np.full(NUM_DOF, np.nan)
        self.predicted = np.full(NUM_DOF, np.nan)
        self.lagging = np.zeros(NUM_DOF, dtype=bool)
        self.forces = np.full(NUM_DOF, np.nan)
        self.contact = np.zeros(NUM_DOF, dtype=bool)
        self.setMinimumSize(360, 220)
        self.setToolTip(
            "Orange bar: closure the webcam asks for. Green line: closure measured on the hand. "
            "Blue ticks: where the twin predicts the actuator should be by now; a red outline "
            "means the actuator stays behind that (an object or another finger in the way). "
            "F: fingertip force in grams, green when the finger touches something."
        )

    def update_values(self, snap: Snapshot) -> None:
        self.target, self.actual, self.forces = snap.target, snap.actual, snap.forces
        self.predicted, self.lagging = snap.predicted, snap.lagging
        self.contact = snap.contact
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        top, bottom = 44, h - 40
        slot = w / NUM_DOF
        bar_w = min(44.0, slot * 0.55)
        p.setPen(QColor(MUTED))
        p.setFont(QFont(self.font().family(), 8))
        p.drawText(
            QRectF(0, 0, w, 18),
            Qt.AlignmentFlag.AlignLeft,
            "Closure  (orange target, green measured, blue predicted, F force in g)",
        )
        for i in range(NUM_DOF):
            x = slot * i + (slot - bar_w) / 2
            frame = QRectF(x, top, bar_w, bottom - top)
            p.setPen(pg.mkPen(RED, width=2) if self.lagging[i] else QColor(70, 70, 70))
            p.setBrush(QColor(30, 30, 30))
            p.drawRoundedRect(frame, 4, 4)
            if self.target is not None:
                closure = 1 - self.target[i] / 1000
                fill = QRectF(x, bottom - closure * (bottom - top), bar_w, closure * (bottom - top))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(ORANGE)
                p.drawRoundedRect(fill, 4, 4)
            if not np.isnan(self.actual[i]):
                y = bottom - (1 - self.actual[i] / 1000) * (bottom - top)
                p.setPen(pg.mkPen(GREEN, width=3))
                p.drawLine(int(x - 5), int(y), int(x + bar_w + 5), int(y))
            if not np.isnan(self.predicted[i]):
                y = bottom - (1 - self.predicted[i] / 1000) * (bottom - top)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(BLUE)
                for edge, tip in ((x - 10, x - 2), (x + bar_w + 10, x + bar_w + 2)):
                    p.drawPolygon([QPointF(edge, y - 5), QPointF(tip, y), QPointF(edge, y + 5)])
            p.setPen(RED if self.lagging[i] else QColor(220, 220, 220))
            label_rect = QRectF(slot * i, bottom + 4, slot, 34)
            p.drawText(label_rect, Qt.AlignmentFlag.AlignHCenter, FINGER_LABELS[i])
            if not np.isnan(self.forces[i]):
                p.setPen(GREEN if self.contact[i] else QColor(MUTED))
                p.drawText(
                    QRectF(slot * i, 22, slot, 18),
                    Qt.AlignmentFlag.AlignHCenter,
                    f"F {self.forces[i]:.0f}",
                )
        p.end()


class HistoryPlot(QWidget):
    """The last seconds of one actuator: webcam target, measured and predicted by the twin."""

    def __init__(self):
        super().__init__()
        self.history: deque[tuple[float, float, float, float]] = deque()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        header.addWidget(QLabel("History"))
        self.plot_finger = QComboBox()
        self.plot_finger.addItems([f.replace("_", " ") for f in FINGERS])
        self.plot_finger.setCurrentIndex(FINGERS.index("index"))
        self.plot_finger.currentIndexChanged.connect(lambda _: self.history.clear())
        header.addWidget(self.plot_finger)
        header.addStretch()
        layout.addLayout(header)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#151515")
        self.plot.setYRange(0, 1000)
        self.plot.setXRange(-HISTORY_S, 0)
        self.plot.setLabel("left", "angle (0 closed, 1000 open)")
        self.plot.setLabel("bottom", "seconds")
        self.plot.addLegend(offset=(10, 10))
        self.curve_target = self.plot.plot(pen=pg.mkPen(ORANGE, width=2), name="webcam target")
        self.curve_actual = self.plot.plot(pen=pg.mkPen(GREEN, width=2), name="measured on hand")
        self.curve_predicted = self.plot.plot(
            pen=pg.mkPen(BLUE, width=1.5, style=Qt.PenStyle.DashLine), name="predicted by twin"
        )
        layout.addWidget(self.plot)

    def add(self, snap: Snapshot) -> None:
        i = self.plot_finger.currentIndex()
        now = time.monotonic()
        target = snap.target[i] if snap.target is not None else np.nan
        self.history.append((now, target, snap.actual[i], snap.predicted[i]))
        while self.history and now - self.history[0][0] > HISTORY_S:
            self.history.popleft()
        data = np.array(self.history)
        t = data[:, 0] - now
        self.curve_target.setData(t, data[:, 1], connect="finite")
        self.curve_actual.setData(t, data[:, 2], connect="finite")
        self.curve_predicted.setData(t, data[:, 3], connect="finite")


class StepsWindow(QWidget):
    """Steps that open from a button in the main window, in a window of their own."""

    def __init__(self, parent: QWidget, title: str) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle(title)
        self.panel = QWidget()
        self.col = QVBoxLayout(self.panel)
        self.col.setSpacing(10)
        self.area = QScrollArea()
        self.area.setWidget(self.panel)
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.area)

    def finish(self) -> None:
        self.col.addStretch()
        scrollbar_w = self.area.verticalScrollBar().sizeHint().width()
        self.resize(max(440, self.panel.sizeHint().width() + scrollbar_w + 24), 900)

    def bring_up(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()
