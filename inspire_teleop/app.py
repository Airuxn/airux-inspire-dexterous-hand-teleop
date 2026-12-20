"""Graphical app: connect, test, calibrate and teleoperate the hand from one window.

Each numbered step is a panel in `inspire_teleop.ui`; this module lays them out, feeds them
the session snapshot about 30 times a second and reports crashes.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .paths import APP_SLUG, cache_app_dir
from .session import Snapshot, TeleopSession
from .twin import serial as twin_serial
from .ui.calibration import CalibrationPanel
from .ui.cameras import CamerasPanel
from .ui.hand import ConnectionPanel, HandTestPanel
from .ui.imitation import PolicyPanel, RecordPanel, TrainPanel
from .ui.planning import CalibratePanel, DepthCameraPanel, GraspPlanning, GripPanel
from .ui.reinforcement import GraspPanel, SimTrainPanel
from .ui.style import dark_palette, section
from .ui.teleop import TeleopPanel
from .ui.widgets import Bridge, FingerBars, HistoryPlot, StepsWindow, TwinView, VideoView


class MainWindow(QMainWindow):
    def __init__(self, calibration_path: Path, camera_index: int | None = None):
        """`camera_index` picks the tracking camera; None uses the one chosen last time."""
        super().__init__()
        self.setWindowTitle("Inspire Hand Teleop")
        self.resize(1400, 860)
        self.session = TeleopSession(calibration_path)
        self._last_snapshot = Snapshot()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(140)
        self.log_view.setStyleSheet("font-family: monospace; font-size: 11px;")
        self.stats = QLabel()
        self.stats.setStyleSheet("font-family: monospace;")
        self.bridge = Bridge()
        self.bridge.message.connect(self.log)

        session, log = self.session, self.log
        self.connection = ConnectionPanel(session, log)
        self.cameras = CamerasPanel(session, log, camera_index)
        self.calibration = CalibrationPanel(
            session, log, lambda: self._update_controls(self.session.snapshot())
        )
        self.teleop = TeleopPanel(session, log, lambda: self.calibration.flow.active)
        self.hand_test = HandTestPanel(session, log, self.bridge, self.teleop)
        self.policy = PolicyPanel(session, log)
        self.train = TrainPanel(session, log, trained=self.policy.find_models)
        self.record = RecordPanel(session, log, episodes_changed=self.train.refresh_tasks)
        self.record.count_episodes()
        self.grasp = GraspPanel(session, log)
        self.sim = SimTrainPanel(session, log, trained=self.grasp.find_models)
        self.planning = GraspPlanning(session, log)
        self.depth_camera = DepthCameraPanel(session, log, self.planning)
        self.hand_eye = CalibratePanel(session, log, self.planning)
        self.grip = GripPanel(session, log, self.planning)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.addLayout(self._build_main_area(), stretch=1)
        root.addWidget(self._build_sidebar())

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self.log(
            "Welcome. Follow steps 1-5 on the right, top to bottom; the buttons below them "
            "open imitation and reinforcement learning."
        )
        if self.session.calibration_warning:
            self.log(self.session.calibration_warning)
        self.cameras.toggle_camera()

    # layout ---------------------------------------------------------------

    def _build_main_area(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.addWidget(self.calibration.banner)
        self.video = VideoView()
        top = QHBoxLayout()
        top.addWidget(self.video, stretch=3)
        self.twin_view = TwinView() if twin_serial.twin_available() else None
        if self.twin_view is not None:
            top.addWidget(self.twin_view, stretch=2)
        layout.addLayout(top, stretch=3)
        bottom = QHBoxLayout()
        self.bars = FingerBars()
        bottom.addWidget(self.bars, stretch=1)
        self.history_plot = HistoryPlot()
        bottom.addWidget(self.history_plot, stretch=1)
        layout.addLayout(bottom, stretch=2)
        return layout

    def _build_sidebar(self) -> QScrollArea:
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setSpacing(10)
        for step in (self.connection, self.cameras, self.hand_test, self.calibration, self.teleop):
            col.addWidget(step)

        self.il_window = StepsWindow(self, "Imitation learning · Inspire Hand Teleop")
        self.rl_window = StepsWindow(self, "Reinforcement learning · Inspire Hand Teleop")
        self.mb_window = StepsWindow(self, "Model-based grasp planning · Inspire Hand Teleop")
        row = QHBoxLayout()
        for text, window, tip in (
            ("Imitation Learning", self.il_window, "Record demonstrations, train, run (6–8)."),
            ("Reinforcement Learning", self.rl_window, "Train in the twin, grasp (9–10)."),
        ):
            b = QPushButton(text)
            b.setMinimumHeight(44)
            b.setStyleSheet("font-size:14px; font-weight:bold;")
            b.setToolTip(tip)
            b.clicked.connect(window.bring_up)
            row.addWidget(b)
        col.addLayout(row)
        b = QPushButton("Model-based grasp planning")
        b.setMinimumHeight(44)
        b.setStyleSheet("font-size:14px; font-weight:bold;")
        b.setToolTip("Depth camera measures the object, the twin plans the grip (11–13).")
        b.clicked.connect(self.mb_window.bring_up)
        col.addWidget(b)

        self.il_window.col.addWidget(
            section(
                "Imitation learning (steps 6–8)",
                "The hand learns to copy you: you teleoperate it while a camera records, and a "
                "policy is trained on those demonstrations to repeat them on the real hand.",
            )
        )
        for step in (self.record, self.train, self.policy):
            self.il_window.col.addWidget(step)
        self.il_window.finish()
        self.rl_window.col.addWidget(
            section(
                "Reinforcement learning (steps 9–10)",
                "The hand learns by trial and error in the simulation, without demonstrations: "
                "the can is handed over in thousands of ways and a policy is rewarded for "
                "grasping and holding it.",
            )
        )
        for step in (self.sim, self.grasp):
            self.rl_window.col.addWidget(step)
        self.rl_window.finish()
        self.mb_window.col.addWidget(
            section(
                "Model-based grasp planning (steps 11–13)",
                "Nothing learned: a depth camera measures the object you hand over, the twin "
                "tries every grip on exactly that shape and the hand runs the one that held.",
            )
        )
        for step in (self.depth_camera, self.hand_eye, self.grip):
            self.mb_window.col.addWidget(step)
        self.mb_window.finish()

        col.addWidget(self.stats)
        col.addWidget(self.log_view, stretch=1)
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scrollbar_w = scroll.verticalScrollBar().sizeHint().width()
        scroll.setFixedWidth(max(400, panel.sizeHint().width() + scrollbar_w + 8))
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        return scroll

    def log(self, text: str) -> None:
        self.log_view.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")
        self.log_view.verticalScrollBar().setValue(self.log_view.verticalScrollBar().maximum())

    # refresh --------------------------------------------------------------

    def _tick(self) -> None:
        snap = self.session.snapshot()
        if snap.frame is not self._last_snapshot.frame or not snap.camera_on:
            self.video.show_frame(snap.frame if snap.camera_on else None)
        if snap.connection_lost and not self._last_snapshot.connection_lost:
            self.log(
                f"Lost the connection to the hand ({snap.connection_lost}). It holds its last "
                "pose. Check the USB cable and the power supply, then connect again."
            )
        if snap.scene_frame is not self._last_snapshot.scene_frame or not snap.scene_on:
            for view in (self.record.scene_view, self.grasp.rl_scene_view):
                view.show_frame(snap.scene_frame if snap.scene_on else None)
        if self.session.episode_ended:
            self.log(f"Recording stopped: {self.session.episode_ended}")
            self.session.episode_ended = ""
            self.record.count_episodes()
        if self.session.policy_ended:
            self.log(f"Policy stopped: {self.session.policy_ended}. The hand opened.")
            if self.session.policy_log:
                self.log("Last output of the policy:")
            for line in self.session.policy_log:
                self.log(f"  {line[-160:]}")
            self.session.policy_ended = ""
            self.policy.count_trials()
            self.grasp.count_trials()
        if snap.recording_error and not self._last_snapshot.recording_error:
            self.log(f"Recording error: {snap.recording_error}")
        was_logging = self._last_snapshot.logging_to
        if snap.logging_to != was_logging:
            if was_logging:
                self.log(f"Saved the log to {was_logging}")
            if snap.logging_to:
                self.log(f"Logging to {snap.logging_to}")
        self._last_snapshot = snap
        self.bars.update_values(snap)
        if self.twin_view is not None:
            self.twin_view.show_angles(snap.actual)
        self.history_plot.add(snap)
        self._update_controls(snap)

    def _update_controls(self, snap: Snapshot) -> None:
        for step in (
            self.connection,
            self.cameras,
            self.hand_test,
            self.calibration,  # before step 5: a running calibration blocks teleoperation
            self.teleop,
            self.record,
            self.policy,
            self.grasp,
            self.depth_camera,
            self.hand_eye,
            self.grip,
        ):
            step.refresh(snap)
        self.train.refresh()
        self.sim.refresh()

        def fmt(v: float) -> str:
            return "   –" if np.isnan(v) else f"{v:5.1f}"

        self.stats.setText(
            f"modbus write    {fmt(snap.write_ms)} ms\n"
            f"camera → hand   {fmt(snap.pipeline_ms)} ms\n"
            f"bus errors      {snap.bus_errors}"
            + (f"\nlast error: {snap.last_error[:40]}" if snap.last_error else "")
        )

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.train.close_process()
        self.sim.close_processes()
        self.planning.close()
        self.session.close()
        if self.twin_view is not None:
            self.twin_view.close_renderer()
        super().closeEvent(event)


ICON_PATH = Path(__file__).parent / "assets" / "icon.svg"
CRASH_LOG = cache_app_dir() / "app.log"


def _report_unhandled(exc_type, exc, tb) -> None:
    """Without a terminal (desktop launcher) uncaught errors would vanish; log and show them."""
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with CRASH_LOG.open("a") as f:
        f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}\n")
    if sys.__stderr__ is not None:
        sys.__stderr__.write(text)
    QMessageBox.critical(None, "Airux Inspire Hand", f"{exc}\n\nDetails in {CRASH_LOG}")


def run_app(calibration_path: Path, camera_index: int | None = None) -> None:
    QApplication.setApplicationName(APP_SLUG)
    QApplication.setDesktopFileName(APP_SLUG)
    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(ICON_PATH)))
    sys.excepthook = _report_unhandled
    dark_palette(app)
    window = MainWindow(calibration_path, camera_index)
    window.show()
    app.exec()
