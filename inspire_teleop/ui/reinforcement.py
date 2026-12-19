"""Reinforcement learning: train in the MuJoCo twin (9) and run the policy on the hand (10)."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable

import pyqtgraph as pg
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ..policy import Model
from ..rl import (
    DEFAULT_RL_STEPS,
    RLProgress,
    RLRun,
    find_runs,
    hand_models,
    train_command,
    watch_command,
)
from ..session import Snapshot, TeleopSession
from ..training import find_uv, stop_tree
from .helpers import UV_HINT, make_process, output_lines, read_output, refill, trials_text
from .panel import Log, Panel
from .style import MUTED, ORANGE, dot, hint, run_style, wrapped
from .widgets import VideoView


def _stop(proc: QProcess | None) -> None:
    if proc is not None:
        stop_tree(proc.processId())
        if not proc.waitForFinished(3000):
            proc.kill()


class SimTrainPanel(Panel):
    """Trains in a child process and plays a result in the MuJoCo viewer in another."""

    def __init__(self, session: TeleopSession, log: Log, trained: Callable[[], None]) -> None:
        """`trained` runs when a training run ends (step 10 lists its policies)."""
        super().__init__("9  Train in simulation · reinforcement learning", session, log)
        self.trained = trained
        v = QVBoxLayout(self)
        v.addWidget(
            hint(
                "Trains the can handover in thousands of MuJoCo twins at once on the graphics "
                "card; 100 million steps take about 13 hours on an RTX 4070 Laptop, and the "
                "computer is kept awake meanwhile. About every 10 minutes the policy is tested "
                "on handovers it never trained on. For the real hand, the policy may only use "
                "what the hand measures; otherwise it also uses where the can is, which only "
                "the simulation knows. Needs an NVIDIA graphics card."
            )
        )
        grid = QGridLayout()
        self.rl_steps = QSpinBox()
        self.rl_steps.setRange(1, 1000)
        self.rl_steps.setValue(DEFAULT_RL_STEPS // 1_000_000)
        self.rl_steps.setSuffix(" million")
        self.rl_steps.setToolTip("Simulated control steps in total, over all twins.")
        grid.addWidget(QLabel("Steps"), 0, 0)
        grid.addWidget(self.rl_steps, 0, 1)
        self.rl_hand_only = QCheckBox("For the real hand (step 10)")
        self.rl_hand_only.setChecked(True)
        self.rl_hand_only.setToolTip(
            "The policy sees only the finger angles and forces and when the scene camera saw "
            "the object in the palm, like on the hand; the critic still sees everything."
        )
        grid.addWidget(self.rl_hand_only, 1, 0, 1, 2)
        v.addLayout(grid)
        row = QHBoxLayout()
        self.rl_btn = QPushButton("Train in simulation")
        self.rl_btn.setMinimumHeight(36)
        self.rl_btn.clicked.connect(self.start)
        self.rl_stop_btn = QPushButton("Stop")
        self.rl_stop_btn.setToolTip(
            "The policy is saved at every test (about every 10 minutes) and kept."
        )
        self.rl_stop_btn.clicked.connect(self.stop)
        row.addWidget(self.rl_btn, stretch=2)
        row.addWidget(self.rl_stop_btn, stretch=1)
        v.addLayout(row)
        self.rl_progress = QProgressBar()
        self.rl_progress.setTextVisible(False)
        self.rl_progress.setFixedHeight(8)
        v.addWidget(self.rl_progress)
        self.rl_status = wrapped()
        v.addWidget(self.rl_status)
        self.rl_plot = pg.PlotWidget()
        self.rl_plot.setBackground("#151515")
        self.rl_plot.setFixedHeight(130)
        self.rl_plot.setYRange(0, 100)
        self.rl_plot.setLabel("left", "held %")
        self.rl_plot.setLabel("bottom", "million steps")
        self.rl_curve = self.rl_plot.plot(
            pen=pg.mkPen(ORANGE, width=2), symbol="o", symbolSize=5, symbolBrush=ORANGE
        )
        self.rl_plot.setVisible(False)
        v.addWidget(self.rl_plot)
        grid = QGridLayout()
        self.rl_run_combo = QComboBox()
        self.rl_run_combo.currentIndexChanged.connect(lambda _: self._show_run())
        refresh = QPushButton("↻")
        refresh.setFixedWidth(32)
        refresh.setToolTip("Look for new training runs.")
        refresh.clicked.connect(self.find_runs)
        grid.addWidget(QLabel("Result"), 0, 0)
        grid.addWidget(self.rl_run_combo, 0, 1)
        grid.addWidget(refresh, 0, 2)
        v.addLayout(grid)
        self.rl_watch_btn = QPushButton("Watch in the twin")
        self.rl_watch_btn.setToolTip(
            "Opens the MuJoCo viewer and plays the policy on the test handovers in real time."
        )
        self.rl_watch_btn.clicked.connect(self.watch)
        v.addWidget(self.rl_watch_btn)
        self.rl_result = wrapped()
        self.rl_result.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.rl_result)
        self.rl_proc: QProcess | None = None
        self.rl_watch_proc: QProcess | None = None
        self._watch_partial = ""
        self.rl_progress_data = RLProgress()
        self.rl_tail: deque[str] = deque(maxlen=12)
        self._rl_stopping = False
        self.find_runs()

    def start(self) -> None:
        if self.rl_proc is not None:
            return
        uv = find_uv()
        if uv is None:
            self.log(f"Training in simulation needs uv; {UV_HINT}")
            return
        steps = self.rl_steps.value() * 1_000_000
        self.rl_progress_data = RLProgress()
        self.rl_tail.clear()
        self.rl_curve.setData([], [])
        self.rl_plot.setVisible(False)
        self._rl_stopping = False
        self.log(f"Reinforcement learning in the twin: {steps:,} steps.")
        command = train_command(uv, steps, self.rl_hand_only.isChecked())
        self.rl_proc = make_process(self, self._output, self._finished)
        self.rl_proc.start(command[0], command[1:])
        self.rl_proc.errorOccurred.connect(self._error)
        self.refresh()

    def _output(self) -> None:
        if self.rl_proc is None:
            return
        text = read_output(self.rl_proc)
        before = len(self.rl_progress_data.evals)
        self.rl_progress_data.feed(text)
        self.rl_tail.extend(output_lines(text))
        evals = self.rl_progress_data.evals
        if len(evals) > before:
            steps, held = evals[-1]
            self.log(f"Simulation test at {steps:.1f}M steps: {held:.0%} held.")

    def _finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._output()
        self.rl_proc = None
        if self._rl_stopping:
            self.log("Training in simulation stopped; the latest policy is kept.")
        elif code != 0 or status != QProcess.ExitStatus.NormalExit:
            self.log(f"Training in simulation failed (exit code {code}). Last output:")
            for line in self.rl_tail:
                self.log(f"  {line[-160:]}")
        else:
            self.log("Training in simulation finished.")
        self.find_runs()
        self.trained()

    def _error(self, error: QProcess.ProcessError) -> None:
        if error != QProcess.ProcessError.FailedToStart or self.rl_proc is None:
            return
        self.log(f"Could not start the training in simulation: {self.rl_proc.errorString()}")
        self.rl_proc = None

    def stop(self) -> None:
        if self.rl_proc is not None:
            self._rl_stopping = True
            stop_tree(self.rl_proc.processId())

    def close_processes(self) -> None:
        """Stop the training and the viewer before the app quits."""
        _stop(self.rl_proc)
        _stop(self.rl_watch_proc)

    def refresh(self) -> None:
        running = self.rl_proc is not None
        self.rl_btn.setEnabled(not running)
        self.rl_stop_btn.setEnabled(running)
        self.rl_steps.setEnabled(not running)
        self.rl_hand_only.setEnabled(not running)
        self.rl_watch_btn.setEnabled(
            self.rl_run_combo.currentData() is not None and self.rl_watch_proc is None
        )
        p = self.rl_progress_data
        if not running:
            self.rl_status.setText(f"{dot(MUTED)} Ready to train in simulation")
            return
        if p.iterations:
            self.rl_progress.setRange(0, p.iterations)
            self.rl_progress.setValue(p.iteration)
            text = (
                f"{dot('#ffaa00')} Round {p.iteration}/{p.iterations} · {p.steps:.1f}M steps · "
                f"{p.rate:,} steps/s"
            )
            if p.evals:
                text += f" · last test {p.evals[-1][1]:.0%} held"
        elif "train" in p.targets:
            self.rl_progress.setRange(0, 0)
            ok, n = p.targets["train"]
            text = f"{dot('#ffaa00')} {ok} of {n} handovers can be held; preparing the test set…"
        else:
            self.rl_progress.setRange(0, 0)
            text = (
                f"{dot('#ffaa00')} Finding which handovers the hand can hold (first run: "
                "downloads, then about 15 minutes)…"
            )
        self.rl_status.setText(text)
        if p.evals:
            steps, held = zip(*p.evals, strict=True)
            self.rl_curve.setData(list(steps), [100 * h for h in held])
            self.rl_plot.setVisible(True)

    def find_runs(self) -> None:
        refill(self.rl_run_combo, ((r.label, r) for r in find_runs()), _same_path)
        self._show_run()

    def _show_run(self) -> None:
        run: RLRun | None = self.rl_run_combo.currentData()
        if run is None:
            self.rl_result.setText("No result yet: train in simulation first.")
            return
        if run.best is None:
            self.rl_result.setText(f"Not tested yet · {run.path}")
            return
        text = (
            f"Best test: {run.best:.0%} of {run.episodes} new handovers held "
            f"(latest {run.latest:.0%})"
        )
        if run.cpu is not None:
            text += f" · on the CPU twin {run.cpu:.0%}"
        self.rl_result.setText(f"{text} · {run.path}")

    def watch(self) -> None:
        run: RLRun | None = self.rl_run_combo.currentData()
        if run is None or self.rl_watch_proc is not None:
            return
        uv = find_uv()
        if uv is None:
            self.log(f"Watching needs uv; {UV_HINT}")
            return
        self.log(f"Playing {run.policy} in the MuJoCo viewer; close the viewer to stop.")
        self._watch_partial = ""
        command = watch_command(uv, run.policy)
        self.rl_watch_proc = make_process(self, self._watch_output, self._watch_finished)
        self.rl_watch_proc.start(command[0], command[1:])

    def _watch_output(self) -> None:
        if self.rl_watch_proc is None:
            return
        text = read_output(self.rl_watch_proc)
        *lines, self._watch_partial = re.split(r"[\r\n]+", self._watch_partial + text)
        for line in lines:
            if line.startswith("handover "):
                self.log(line)

    def _watch_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._watch_output()
        self.rl_watch_proc = None
        if code != 0 or status != QProcess.ExitStatus.NormalExit:
            self.log(f"The viewer stopped (exit code {code}).")


class GraspPanel(Panel):
    def __init__(self, session: TeleopSession, log: Log) -> None:
        super().__init__("10  Run a policy · reinforcement learning", session, log)
        v = QVBoxLayout(self)
        v.addWidget(
            hint(
                "Fix the scene camera so it films the palm of the robot hand from the front. "
                "Run opens the hand to the ready pose and pictures the empty palm: keep it "
                "clear. Lay the object in the palm and let go; once it lies still, the hand "
                "grasps. Mark each try; the hand opens and pictures the empty palm again. Every "
                "try is filmed to tune when the camera counts the palm as occupied."
            )
        )
        grid = QGridLayout()
        self.grasp_combo = QComboBox()
        self.grasp_combo.setToolTip(
            "Hand-only policies from step 9, or the scripted pinch to compare with."
        )
        self.grasp_combo.currentIndexChanged.connect(lambda _: self.count_trials())
        refresh = QPushButton("↻")
        refresh.setFixedWidth(32)
        refresh.setToolTip("Look for new training runs.")
        refresh.clicked.connect(self.find_models)
        grid.addWidget(QLabel("Policy"), 0, 0)
        grid.addWidget(self.grasp_combo, 0, 1)
        grid.addWidget(refresh, 0, 2)
        v.addLayout(grid)
        self.rl_scene_view = VideoView("Scene camera off (step 2)", (320, 240))
        v.addWidget(self.rl_scene_view)
        self.grasp_btn = QPushButton("▶  Run policy")
        self.grasp_btn.setMinimumHeight(40)
        self.grasp_btn.clicked.connect(self._toggle)
        v.addWidget(self.grasp_btn)
        row = QHBoxLayout()
        self.grasp_ok_btn = QPushButton("Try: success")
        self.grasp_fail_btn = QPushButton("Try: failed")
        for b, ok in ((self.grasp_ok_btn, True), (self.grasp_fail_btn, False)):
            b.setToolTip("Saves the result; the hand opens for the next try.")
            b.clicked.connect(lambda _=False, ok=ok: self._end_trial(ok))
            row.addWidget(b)
        v.addLayout(row)
        self.rl_hand_status = wrapped()
        v.addWidget(self.rl_hand_status)
        self.grasp_trials = wrapped()
        self.grasp_trials.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.grasp_trials)
        self.find_models()

    def find_models(self) -> None:
        refill(self.grasp_combo, ((m.label, m) for m in hand_models()), _same_path)
        self.count_trials()

    def count_trials(self) -> None:
        model: Model | None = self.grasp_combo.currentData()
        if model is not None:
            self.grasp_trials.setText(trials_text(model))

    def _toggle(self) -> None:
        if self.session.policy is not None:
            self.session.stop_policy()
            self.log("Stopped; the hand opened.")
            return
        model: Model | None = self.grasp_combo.currentData()
        if model is None:
            return
        reason = self.session.start_grasp(model)
        if reason:
            self.log(f"Cannot run on the hand: {reason}.")
            return
        self.log(f"{model.label}: the hand opens; keep the palm clear until it is ready.")

    def _end_trial(self, success: bool) -> None:
        path = self.session.end_trial(success)
        if path is not None:
            self.log(f"Try saved as {'success' if success else 'failed'} in {path}")
            self.count_trials()

    def refresh(self, snap: Snapshot) -> None:
        running = snap.palm is not None
        can_run = (
            snap.connected and snap.scene_on and not snap.busy and not snap.recording
            and not snap.policy
        )  # fmt: skip
        self.grasp_btn.setEnabled(running or can_run)
        self.grasp_combo.setEnabled(not snap.policy)
        for b in (self.grasp_ok_btn, self.grasp_fail_btn):
            b.setEnabled(running and snap.policy == "running")
        self.grasp_btn.setText("■  Stop policy (opens the hand)" if running else "▶  Run policy")
        self.grasp_btn.setStyleSheet(run_style(running, bool(can_run)))
        if snap.palm is not None and snap.policy == "running":
            occupied, moving, seen = snap.palm
            state = "grasping" if seen else "waiting for an object in the palm"
            text = (
                f"{dot('#e65046' if seen else '#ffaa00')} {state} · palm {occupied:.0%} "
                f"occupied, {moving:.0%} moving · try {snap.trial_seconds:.0f} s · peak "
                f"force {snap.trial_peak:.0f} g"
            )
        elif snap.palm is not None:
            text = f"{dot('#ffaa00')} Opening the hand and picturing the empty palm…"
        elif snap.policy:
            text = f"{dot(MUTED)} The policy of step 8 is running"
        elif not snap.connected:
            text = f"{dot(MUTED)} Connect the hand first"
        elif not snap.scene_on:
            text = f"{dot(MUTED)} Start the scene camera (step 2)"
        else:
            text = f"{dot('#50dc64')} Ready to run"
        self.rl_hand_status.setText(text)


def _same_path(a: Model | RLRun, b: Model | RLRun) -> bool:
    return a.path == b.path
