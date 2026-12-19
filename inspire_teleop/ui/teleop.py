"""Step 5: teleoperate the hand, with motion limits, pinch assist, gentle grip and logging."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from PySide6.QtWidgets import QCheckBox, QGridLayout, QLabel, QPushButton, QVBoxLayout

from ..driver import ModbusError
from ..latency import analyze
from ..session import Snapshot, TeleopSession
from .panel import Log, Panel
from .style import FINGER_LABELS, MUTED, add_slider, dot


def _names(mask: np.ndarray) -> str:
    return ", ".join(FINGER_LABELS[i].replace("\n", " ") for i in np.flatnonzero(mask))


class TeleopPanel(Panel):
    def __init__(self, session: TeleopSession, log: Log, calibrating: Callable[[], bool]) -> None:
        """`calibrating` tells whether step 4 is running, which blocks teleoperation."""
        super().__init__("5  Teleoperate", session, log)
        self.calibrating = calibrating
        self.latency_seconds = 10
        self._latency_end = 0.0
        v = QVBoxLayout(self)
        self.teleop_btn = QPushButton("▶  Start teleoperation")
        self.teleop_btn.setMinimumHeight(48)
        self.teleop_btn.clicked.connect(self._toggle_teleop)
        self.open_btn = QPushButton("Open hand (stops teleoperation)")
        self.open_btn.clicked.connect(self._open_hand)
        self.latency_btn = QPushButton(f"Measure latency ({self.latency_seconds} s)")
        self.latency_btn.setToolTip(
            "With teleoperation running, open and close your whole hand fully, about once per "
            "second. Times each stage from camera frame to finger motion."
        )
        self.latency_btn.clicked.connect(self._latency_benchmark)
        v.addWidget(self.teleop_btn)
        v.addWidget(self.open_btn)
        v.addWidget(self.latency_btn)
        grid = QGridLayout()
        self.speed_slider = add_slider(grid, 0, "Speed", 100, 1000, session.speed)
        self.force_slider = add_slider(grid, 1, "Grip force", 100, 1000, session.force)
        self.smooth_slider = add_slider(grid, 2, "Smoothing", 0, 100, 46)
        self.speed_slider.sliderReleased.connect(self.apply_limits)
        self.force_slider.sliderReleased.connect(self.apply_limits)
        self.smooth_slider.valueChanged.connect(self._apply_smoothing)
        self._apply_smoothing(self.smooth_slider.value())
        v.addLayout(grid)
        cfg = session.pinch.config
        self.pinch_check = QCheckBox("Pinch assist (fixed grasp sequence)")
        self.pinch_check.setChecked(session.pinch.enabled)
        self.pinch_check.setToolTip(
            f"When you pinch thumb and index tips, the thumb first goes to bend "
            f"{cfg.thumb_bend} / rotate {cfg.thumb_rotate} with the index held at "
            f"{cfg.index_min} or more; then the index closes to {cfg.index_final}."
        )
        self.pinch_check.toggled.connect(self._toggle_pinch_assist)
        v.addWidget(self.pinch_check)
        self.pinch_status = QLabel()
        self.pinch_status.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.pinch_status)
        self.gentle_check = QCheckBox("Gentle grip: a finger stops closing at the limit")
        self.gentle_check.setToolTip(
            "The force sensors cannot tell a light object from a heavy one: use a low limit "
            "for soft or fragile things like an empty can or a plastic cup, a high one for "
            "heavy objects that would slip. Below about 80 g a finger can stop in mid-air: "
            "closing without an object read up to 76 g. Open your hand to release."
        )
        self.gentle_check.toggled.connect(self._toggle_gentle_grip)
        v.addWidget(self.gentle_check)
        gentle_grid = QGridLayout()
        self.gentle_slider = add_slider(
            gentle_grid, 0, "Limit (g)", 50, 1000, int(session.grip.grams)
        )
        self.gentle_slider.valueChanged.connect(self._set_grip_limit)
        v.addLayout(gentle_grid)
        self.grasp_status = QLabel()
        v.addWidget(self.grasp_status)
        self.lag_status = QLabel()
        self.lag_status.setWordWrap(True)
        self.lag_status.setToolTip(
            "A shadow twin gets the same commands as the hand and predicts where each actuator "
            "should be. An actuator that stays more than 150 units behind that for 0.3 s is "
            "blocked by something the twin does not know about."
        )
        v.addWidget(self.lag_status)
        self.log_check = QCheckBox("Log each teleoperation session to CSV")
        self.log_check.setToolTip(
            "Targets, measured and predicted angles, forces, contact and lag flags, one file "
            f"per session in {session.calibration_path.parent / 'logs'}"
        )
        self.log_check.toggled.connect(self._toggle_logging)
        self.log_check.setChecked(True)
        v.addWidget(self.log_check)

    def _toggle_pinch_assist(self, on: bool) -> None:
        self.session.pinch.enabled = on
        self.log("Pinch assist on." if on else "Pinch assist off: thumb follows the webcam.")

    def _toggle_gentle_grip(self, on: bool) -> None:
        self.session.grip.enabled = on
        self.log(
            f"Gentle grip on: fingers stop closing at {self.session.grip.grams:.0f} g."
            if on
            else "Gentle grip off: fingers close as far as the webcam asks."
        )

    def _set_grip_limit(self, grams: int) -> None:
        self.session.grip.grams = float(grams)

    def _toggle_teleop(self) -> None:
        self.session.set_teleop(not self.session.teleop_on)
        self.log("Teleoperation started." if self.session.teleop_on else "Teleoperation paused.")

    def _latency_benchmark(self) -> None:
        if not self.session.start_latency_benchmark():
            self.log("Start teleoperation first, then measure latency.")
            return
        self._latency_end = time.monotonic() + self.latency_seconds
        self.log(
            f"Latency benchmark: open and close your whole hand fully, about once per second, "
            f"for {self.latency_seconds} s."
        )

    def _finish_latency_benchmark(self) -> None:
        self._latency_end = 0.0
        self.latency_btn.setText(f"Measure latency ({self.latency_seconds} s)")
        recorder = self.session.stop_latency_benchmark()
        if recorder is None:
            return
        for line in analyze(recorder).lines():
            self.log(line)
        out = (
            self.session.calibration_path.parent
            / "measurements"
            / f"latency_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        )
        recorder.save(out)
        self.log(f"Saved raw latency data to {out}")

    def _open_hand(self) -> None:
        try:
            self.session.open_hand()
            self.log("Hand opened; teleoperation stopped.")
        except ModbusError as exc:
            self.log(f"Open failed: {exc}")

    def apply_limits(self) -> None:
        try:
            self.session.set_motion_limits(self.speed_slider.value(), self.force_slider.value())
        except ModbusError as exc:
            self.log(f"Could not set speed/force: {exc}")

    def _apply_smoothing(self, value: int) -> None:
        """0 = 6 Hz cutoff (raw, jittery) ... 100 = 0.3 Hz (very smooth, laggy); log scale."""
        self.session.filter.min_cutoff = 0.3 * 20 ** (1 - value / 100)

    def _toggle_logging(self, on: bool) -> None:
        folder = self.session.calibration_path.parent / "logs"
        self.session.set_auto_log(folder if on else None)
        if not on:
            self.log("CSV logging off.")

    def refresh(self, snap: Snapshot) -> None:
        connected, busy = snap.connected, bool(snap.busy)
        phase_text = {
            "thumb": "placing thumb (index held open)",
            "close": "thumb in place, index closing",
        }.get(snap.pinch_phase, "not pinching")
        gap = "–" if np.isnan(snap.pinch_gap) else f"{snap.pinch_gap:.2f}"
        enter = self.session.pinch.config.enter_gap
        self.pinch_status.setText(f"Pinch: {phase_text} · tip gap {gap} (pinch below {enter:.2f})")

        if snap.grasping:
            text = f"{dot('#50dc64')} Holding an object"
        elif snap.contact.any():
            text = f"{dot('#ffaa00')} Contact: {_names(snap.contact)}"
        else:
            text = f"{dot(MUTED)} No contact"
        if snap.held.any():
            text += f"<br>Gentle grip stopped: {_names(snap.held)}"
        self.grasp_status.setText(text)

        if np.isnan(snap.predicted).all():
            text = f"{dot(MUTED)} Prediction starts with teleoperation"
        elif snap.lagging.any():
            text = (
                f"{dot('#e65046')} Behind the prediction: {_names(snap.lagging)} "
                "(an object or another finger in the way)"
            )
        else:
            text = f"{dot('#5ab4ff')} Following the prediction ({snap.shadow_model})"
        self.lag_status.setText(text)

        self.open_btn.setEnabled(connected and not busy)
        can_teleop = (
            connected and snap.camera_on and not busy and not self.calibrating()
            and not snap.policy
        )  # fmt: skip
        self.teleop_btn.setEnabled(can_teleop)
        style = "font-size:15px; font-weight:bold;"
        if busy:
            self.teleop_btn.setText(f"Busy: {snap.busy}…")
        elif snap.policy:
            self.teleop_btn.setText("The policy drives the hand (step 8)")
        elif snap.teleop_on:
            self.teleop_btn.setText("⏸  Pause teleoperation")
            style += "background:#b3412f;"
        elif can_teleop:
            self.teleop_btn.setText("▶  Start teleoperation")
            style += "background:#2e7d46;"
        else:
            self.teleop_btn.setText("Connect hand and camera first")
        self.teleop_btn.setStyleSheet(style)

        if self._latency_end:
            left = self._latency_end - time.monotonic()
            if left <= 0 or not snap.teleop_on:
                self._finish_latency_benchmark()
            else:
                self.latency_btn.setText(f"Open and close your hand… {left:.0f} s")
        self.latency_btn.setEnabled(snap.teleop_on and not self._latency_end)
