"""Colors, the dark theme and small label/slider helpers shared by the panels."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QGridLayout, QLabel, QSlider

ORANGE = QColor(255, 170, 0)
GREEN = QColor(80, 220, 100)
RED = QColor(230, 80, 70)
BLUE = QColor(90, 180, 255)
MUTED = "#9aa0a6"
FINGER_LABELS = ("Little", "Ring", "Middle", "Index", "Thumb\nbend", "Thumb\nrotate")
RUN_STYLE = "font-size:14px; font-weight:bold;"


def dot(color: str) -> str:
    return f"<span style='color:{color}; font-size:14px'>●</span>"


def hint(text: str) -> QLabel:
    """Muted, wrapped explanation at the top of a step."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color:{MUTED}")
    return label


def wrapped() -> QLabel:
    label = QLabel()
    label.setWordWrap(True)
    return label


def section(title: str, text: str) -> QLabel:
    label = QLabel(
        f"<span style='color:{ORANGE.name()}; font-weight:600'>{title}</span><br>"
        f"<span style='color:{MUTED}'>{text}</span>"
    )
    label.setWordWrap(True)
    label.setContentsMargins(2, 8, 2, 0)
    return label


def add_slider(grid: QGridLayout, row: int, name: str, lo: int, hi: int, value: int) -> QSlider:
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(lo, hi)
    slider.setValue(value)
    label = QLabel(str(value))
    label.setFixedWidth(36)
    slider.valueChanged.connect(lambda v: label.setText(str(v)))
    grid.addWidget(QLabel(name), row, 0)
    grid.addWidget(slider, row, 1)
    grid.addWidget(label, row, 2)
    return slider


def run_style(running: bool, can_run: bool) -> str:
    """Run/stop button: red while running, green when it can start."""
    if running:
        return RUN_STYLE + "background:#b3412f;"
    return RUN_STYLE + ("background:#2e7d46;" if can_run else "")


def dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in {
        QPalette.ColorRole.Window: "#1e1f22",
        QPalette.ColorRole.WindowText: "#e8e8e8",
        QPalette.ColorRole.Base: "#151515",
        QPalette.ColorRole.AlternateBase: "#2a2b2e",
        QPalette.ColorRole.Text: "#e8e8e8",
        QPalette.ColorRole.Button: "#2c2e33",
        QPalette.ColorRole.ButtonText: "#e8e8e8",
        QPalette.ColorRole.Highlight: "#ffaa00",
        QPalette.ColorRole.HighlightedText: "#000000",
        QPalette.ColorRole.ToolTipBase: "#2c2e33",
        QPalette.ColorRole.ToolTipText: "#e8e8e8",
    }.items():
        palette.setColor(role, QColor(color))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#666"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#666"))
    app.setPalette(palette)
    app.setStyleSheet(
        "QGroupBox { font-weight: bold; border: 1px solid #3a3c42; border-radius: 6px;"
        " margin-top: 10px; padding: 10px 8px 8px 8px; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #ffaa00; }"
        "QPushButton { padding: 6px 10px; border-radius: 4px; background: #2c2e33;"
        " border: 1px solid #4a4d55; }"
        "QPushButton:hover { background: #363940; border-color: #ffaa00; }"
        "QPushButton:disabled { color: #666; border-color: #33353a; background: #25262a; }"
    )
