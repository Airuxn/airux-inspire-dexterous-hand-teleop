"""Step 4: the guided calibration, with its banner above the camera view."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from ..calibration_flow import STEPS, CalibrationFlow
from ..session import CALIBRATION_SAMPLES, Snapshot, TeleopSession
from .panel import Log, Panel
from .style import MUTED, dot


class CalibrationPanel(Panel):
    def __init__(self, session: TeleopSession, log: Log, refresh_all: Callable[[], None]) -> None:
        """`refresh_all` updates every step at once, so starting shows its effect right away."""
        super().__init__("4  Calibrate to your hand", session, log)
        self.refresh_all = refresh_all
        self.flow = CalibrationFlow(session)
        self._flow_was_active = False
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setStyleSheet(
            "background:#1f3a5a; color:white; font-size:20px; padding:10px; border-radius:6px;"
        )
        self.banner.setVisible(False)

        v = QVBoxLayout(self)
        self.calib_status = QLabel()
        self.calib_start_btn = QPushButton("Start calibration")
        self.calib_start_btn.setMinimumHeight(40)
        self.calib_start_btn.setToolTip(
            "Guides you through 5 poses (about 30 s). Each pose records by itself once your "
            "hand has been in view for 2 seconds; the calibration is saved at the end."
        )
        self.calib_start_btn.clicked.connect(self._start_calibration)

        self.flow_panel = QWidget()
        fv = QVBoxLayout(self.flow_panel)
        fv.setContentsMargins(0, 0, 0, 0)
        self.flow_steps = QLabel()
        self.flow_steps.setStyleSheet(f"color:{MUTED}")
        self.flow_title = QLabel()
        self.flow_title.setStyleSheet("font-size:15px; font-weight:bold;")
        self.flow_text = QLabel()
        self.flow_text.setWordWrap(True)
        self.calib_progress = QProgressBar()
        self.calib_progress.setRange(0, CALIBRATION_SAMPLES)
        self.calib_progress.setTextVisible(False)
        self.calib_progress.setFixedHeight(8)
        self.flow_msg = QLabel()
        self.flow_msg.setWordWrap(True)
        self.flow_msg.setStyleSheet("color:#ffaa00")
        flow_row = QHBoxLayout()
        self.flow_ready_btn = QPushButton("I'm ready")
        self.flow_back_btn = QPushButton("Back")
        self.flow_redo_btn = QPushButton("Redo")
        self.flow_skip_btn = QPushButton("Skip")
        self.flow_keep_btn = QPushButton("Keep anyway")
        self.flow_cancel_btn = QPushButton("Cancel")
        self.flow_ready_btn.clicked.connect(lambda: self.flow.ready())
        self.flow_back_btn.clicked.connect(lambda: self.flow.back())
        self.flow_redo_btn.clicked.connect(lambda: self.flow.redo())
        self.flow_skip_btn.clicked.connect(lambda: self.flow.skip())
        self.flow_keep_btn.clicked.connect(lambda: self.flow.accept())
        self.flow_cancel_btn.clicked.connect(self._cancel_calibration)
        for b in (
            self.flow_ready_btn,
            self.flow_back_btn,
            self.flow_redo_btn,
            self.flow_skip_btn,
            self.flow_keep_btn,
            self.flow_cancel_btn,
        ):
            flow_row.addWidget(b)
        for w in (self.flow_steps, self.flow_title, self.flow_text, self.calib_progress):
            fv.addWidget(w)
        fv.addWidget(self.flow_msg)
        fv.addLayout(flow_row)

        v.addWidget(self.calib_status)
        v.addWidget(self.calib_start_btn)
        v.addWidget(self.flow_panel)

    def _start_calibration(self) -> None:
        if self.session.teleop_on:
            self.session.set_teleop(False)
            self.log("Teleoperation paused for calibration.")
        self.flow.start()
        self.log("Calibration started: follow the instructions above the camera view.")
        self.refresh_all()

    def _cancel_calibration(self) -> None:
        self.flow.cancel()
        self.log(self.flow.message)

    def refresh(self, snap: Snapshot) -> None:
        flow = self.flow
        flow.tick(snap, time.monotonic())
        was_active, self._flow_was_active = self._flow_was_active, flow.active
        if was_active and flow.state == CalibrationFlow.DONE:
            self.log(flow.message)

        active = flow.active
        self.flow_panel.setVisible(active)
        self.calib_start_btn.setVisible(not active)
        self.calib_start_btn.setEnabled(snap.camera_on)
        self.calib_start_btn.setText(
            "Start calibration" if snap.camera_on else "Start the camera to calibrate"
        )
        self.banner.setVisible(active)
        if flow.state == CalibrationFlow.DONE or (flow.state == flow.IDLE and flow.message):
            self.calib_status.setText(
                f"{dot('#50dc64' if snap.calibrated else '#ffaa00')} {flow.message}"
            )
        else:
            self.calib_status.setText(
                f"{dot('#50dc64')} Calibrated"
                if snap.calibrated
                else f"{dot('#ffaa00')} Using default calibration: calibrate for best tracking"
            )
        if not active:
            return

        step = flow.step
        n = len(STEPS)
        self.flow_steps.setText(
            "  ".join(
                ("✓ " if i < flow.index else "● " if i == flow.index else "○ ") + s.title
                for i, s in enumerate(STEPS)
            )
        )
        optional = " (optional)" if step.optional else ""
        self.flow_title.setText(f"Step {flow.index + 1} of {n}: {step.title}{optional}")
        self.flow_text.setText(step.instruction)
        left = math.ceil(flow.seconds_left(time.monotonic()))
        status = {
            flow.READING: f"Read this and get into position. Countdown starts in {left} s.",
            flow.WAITING: "Show your hand to the camera.",
            flow.COUNTDOWN: f"Hold the pose… recording in {left}",
            flow.RECORDING: "Hold still — recording.",
            flow.CHECK: "Pose not clear enough: Redo, or Keep anyway (panel on the right).",
        }[flow.state]
        self.banner.setText(f"{step.title}: {step.instruction}\n{status}")
        self.flow_msg.setText(flow.message if flow.state == flow.CHECK else status)
        self.flow_msg.setStyleSheet(f"color:{'#ffaa00' if flow.state == flow.CHECK else MUTED}")
        recording = flow.state == flow.RECORDING
        self.calib_progress.setValue(snap.calib_progress if recording else 0)
        self.flow_back_btn.setEnabled(flow.index > 0)
        self.flow_skip_btn.setVisible(step.optional)
        self.flow_keep_btn.setVisible(flow.state == flow.CHECK)
        self.flow_ready_btn.setVisible(flow.state == flow.READING)
