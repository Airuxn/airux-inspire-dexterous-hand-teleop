"""Step 1 (connect the hand) and step 3 (test it)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..driver import (
    FINGERS,
    NO_REPLY_HINT,
    ModbusError,
    describe_errors,
    find_ch340_ports,
    list_serial_ports,
)
from ..routines import SWEEP_SPEEDS, hand_check, step_sweep, write_step_csv
from ..session import Snapshot, TeleopSession
from .panel import Log, Panel
from .style import MUTED, dot, hint
from .widgets import Bridge

if TYPE_CHECKING:
    from .teleop import TeleopPanel


class ConnectionPanel(Panel):
    def __init__(self, session: TeleopSession, log: Log) -> None:
        super().__init__("1  Connect the hand", session, log)
        grid = QGridLayout(self)
        self.port_combo = QComboBox()
        refresh = QPushButton("↻")
        refresh.setFixedWidth(34)
        refresh.setToolTip("Rescan serial ports")
        refresh.clicked.connect(self.refresh_ports)
        self.mock_check = QCheckBox("Simulated hand (no hardware)")
        self.mock_check.toggled.connect(lambda on: self.port_combo.setEnabled(not on))
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self._toggle_connection)
        self.hand_status = QLabel()
        grid.addWidget(QLabel("Port"), 0, 0)
        grid.addWidget(self.port_combo, 0, 1)
        grid.addWidget(refresh, 0, 2)
        grid.addWidget(self.mock_check, 1, 0, 1, 3)
        grid.addWidget(self.connect_btn, 2, 0, 1, 3)
        grid.addWidget(self.hand_status, 3, 0, 1, 3)
        self.refresh_ports()

    def refresh_ports(self) -> None:
        ch340 = set(find_ch340_ports())
        ports = sorted(list_serial_ports(), key=lambda p: p.device not in ch340)
        self.port_combo.clear()
        for p in ports:
            label = f"{p.device}  (Inspire adapter)" if p.device in ch340 else p.device
            self.port_combo.addItem(label, p.device)
        if not ports:
            self.port_combo.addItem("no serial ports found", None)
            self.mock_check.setChecked(True)

    def _toggle_connection(self) -> None:
        if self.session.hand is not None:
            self.session.disconnect()
            self.log("Disconnected (hand opened).")
            return
        mock = self.mock_check.isChecked()
        port = None if mock else self.port_combo.currentData()
        try:
            hand_id = self.session.connect(port, mock)
        except ModbusError as exc:
            self.log(f"Connection failed: {exc}")
            if "got 0" in str(exc):
                self.log(NO_REPLY_HINT)
            return
        except (ValueError, OSError) as exc:
            self.log(f"Connection failed: {exc}")
            return
        except Exception as exc:  # serial.SerialException (permissions, unplugged)
            self.log(f"Cannot open {port}: {exc}")
            return
        self.log(f"Connected to hand id {hand_id} ({'simulated' if mock else port}).")
        self._log_errors()

    def _log_errors(self) -> None:
        hand = self.session.hand
        if hand is None:
            return
        try:
            errors = hand.get_errors()
            temps = hand.get_temperatures()
        except ModbusError as exc:
            self.log(f"Could not read status: {exc}")
            return
        bad = [f"{f}: {describe_errors(e)}" for f, e in zip(FINGERS, errors, strict=True) if e]
        self.log("Error flags: " + ("; ".join(bad) if bad else "none"))
        self.log("Temperatures (C): " + ", ".join(str(t) for t in temps))

    def refresh(self, snap: Snapshot) -> None:
        connected = snap.connected
        if connected:
            source = "hand"
            if snap.mock:
                source = "simulated hand (MuJoCo twin)" if snap.twin else "simulated hand"
            self.hand_status.setText(f"{dot('#50dc64')} Connected to {source}")
        elif snap.connection_lost:
            self.hand_status.setText(f"{dot('#e65046')} Connection lost: connect again")
        else:
            self.hand_status.setText(f"{dot(MUTED)} Not connected")
        self.connect_btn.setText("Disconnect" if connected else "Connect")
        self.port_combo.setEnabled(not connected and not self.mock_check.isChecked())
        self.mock_check.setEnabled(not connected)


class HandTestPanel(Panel):
    """Uses the speed and force of step 5 and restores them when a routine ends."""

    def __init__(
        self, session: TeleopSession, log: Log, bridge: Bridge, teleop: TeleopPanel
    ) -> None:
        super().__init__("3  Test the hand", session, log)
        self.bridge = bridge
        self.teleop = teleop
        bridge.routine_done.connect(self._routine_done)
        v = QVBoxLayout(self)
        self.test_btn = QPushButton("Test the hand")
        self.test_btn.setMinimumHeight(40)
        self.test_btn.clicked.connect(self._hand_test)
        v.addWidget(
            hint(
                "Open palm, nothing in or near the hand. Takes about 30 s: each finger closes "
                "and reopens in turn (check order and direction), then the hand zeroes its "
                "force sensors and moves by itself for about 15 s."
            )
        )
        v.addWidget(self.test_btn)

        self.advanced_check = QCheckBox("Advanced: measure response times")
        self.advanced_check.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.advanced_check)
        advanced = QWidget()
        av = QVBoxLayout(advanced)
        av.setContentsMargins(0, 0, 0, 0)
        self.step_finger_combo = QComboBox()
        self.step_finger_combo.addItems(["All actuators", *FINGERS])
        self.step_speed_combo = QComboBox()
        self.step_speed_combo.addItems(
            [f"Speeds {' / '.join(map(str, SWEEP_SPEEDS))}", "Speed slider only"]
        )
        step_row = QHBoxLayout()
        step_row.addWidget(self.step_finger_combo)
        step_row.addWidget(self.step_speed_combo)
        self.step_btn = QPushButton("Measure response times")
        self.step_btn.clicked.connect(self._step_test)
        av.addWidget(
            hint(
                "Steps each actuator 1000 → 200 → 1000 and measures dead time and 10–90 % rise "
                "time. Raw samples are saved as CSV."
            )
        )
        av.addLayout(step_row)
        av.addWidget(self.step_btn)
        advanced.setVisible(False)
        self.advanced_check.toggled.connect(advanced.setVisible)
        v.addWidget(advanced)

    def _report_done(self, exc: BaseException | None) -> None:
        self.bridge.routine_done.emit(str(exc) if exc else "")

    def _hand_test(self) -> None:
        self.log("Hand test started. Keep the hand clear.")
        self.session.set_motion_limits(300, 300)
        self.session.run_routine(
            "hand test",
            lambda hand: hand_check(hand, report=self.bridge.message.emit),
            on_done=self._report_done,
        )

    def _step_test(self) -> None:
        choice = self.step_finger_combo.currentText()
        fingers = FINGERS if choice == "All actuators" else [choice]
        sweep = self.step_speed_combo.currentIndex() == 0
        speed, force = self.teleop.speed_slider.value(), self.teleop.force_slider.value()
        speeds = SWEEP_SPEEDS if sweep else (speed,)
        self.session.set_motion_limits(speed, force)
        out = (
            self.session.calibration_path.parent
            / "measurements"
            / f"step_response_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        )
        self.log(
            f"Measuring response times: {len(fingers)} actuator(s) at speed "
            f"{', '.join(map(str, speeds))}. Keep the hand free to move."
        )

        def routine(hand) -> None:
            rows = step_sweep(hand, fingers, speeds, report=self.bridge.message.emit)
            count = write_step_csv(out, rows)
            self.bridge.message.emit(f"Saved {count} samples to {out}")

        self.session.run_routine("response test", routine, on_done=self._report_done)

    def _routine_done(self, error: str) -> None:
        self.log(f"Routine failed: {error}" if error else "Routine finished.")
        self.teleop.apply_limits()

    def refresh(self, snap: Snapshot) -> None:
        for btn in (self.test_btn, self.step_btn):
            btn.setEnabled(snap.connected and not snap.busy)
