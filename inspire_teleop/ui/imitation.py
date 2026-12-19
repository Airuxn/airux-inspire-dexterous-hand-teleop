"""Imitation learning: record demonstrations (6), train an ACT policy (7) and run it (8)."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ..demos import list_episodes
from ..policy import DEFAULT_ACTION_STEPS, Model, find_models
from ..session import Snapshot, TeleopSession
from ..training import DEFAULT_STEPS, Progress, TrainingJob, find_uv, stop_tree, task_counts
from .helpers import UV_HINT, make_process, output_lines, read_output, refill, trials_text
from .panel import Log, Panel
from .style import MUTED, ORANGE, dot, hint, run_style, wrapped
from .widgets import VideoView


class RecordPanel(Panel):
    def __init__(
        self, session: TeleopSession, log: Log, episodes_changed: Callable[[], None]
    ) -> None:
        """`episodes_changed` runs after the saved episodes change (step 7 lists their tasks)."""
        super().__init__("6  Record demonstrations · imitation learning", session, log)
        self.episodes_changed = episodes_changed
        v = QVBoxLayout(self)
        v.addWidget(
            hint(
                "Aim the scene camera (step 2) at the robot hand and the object. An episode "
                "saves that camera with the measured angles, forces and the commands sent to "
                "the hand. The webcam that tracks you is not saved."
            )
        )
        grid = QGridLayout()
        self.task_edit = QLineEdit()
        self.task_edit.setPlaceholderText("e.g. pick up the Red Bull can")
        self.task_edit.setToolTip("Describes the episode; a policy can be trained per task.")
        grid.addWidget(QLabel("Task"), 0, 0)
        grid.addWidget(self.task_edit, 0, 1)
        v.addLayout(grid)
        self.scene_view = VideoView("Scene camera off", (320, 240))
        v.addWidget(self.scene_view)
        self.record_btn = QPushButton("●  Start episode")
        self.record_btn.setMinimumHeight(40)
        self.record_btn.clicked.connect(self._start_episode)
        v.addWidget(self.record_btn)
        row = QHBoxLayout()
        self.success_btn = QPushButton("Save: success")
        self.failed_btn = QPushButton("Save: failed")
        self.discard_btn = QPushButton("Discard")
        self.success_btn.setToolTip("Exported for training by default.")
        self.failed_btn.setToolTip("Kept with a label; the export skips it unless asked.")
        self.discard_btn.setToolTip("Delete this episode.")
        self.success_btn.clicked.connect(lambda: self._stop_episode(True))
        self.failed_btn.clicked.connect(lambda: self._stop_episode(False))
        self.discard_btn.clicked.connect(lambda: self._stop_episode(None))
        for b in (self.success_btn, self.failed_btn, self.discard_btn):
            row.addWidget(b)
        v.addLayout(row)
        self.record_status = wrapped()
        v.addWidget(self.record_status)
        folder_row = QHBoxLayout()
        self.episodes_label = wrapped()
        self.episodes_label.setStyleSheet(f"color:{MUTED}")
        self.folder_btn = QPushButton("Folder…")
        self.folder_btn.setToolTip("Choose where episodes are saved; the choice is remembered.")
        self.folder_btn.clicked.connect(self.choose_demo_dir)
        folder_row.addWidget(self.episodes_label, stretch=1)
        folder_row.addWidget(self.folder_btn)
        v.addLayout(folder_row)

    def _start_episode(self) -> None:
        folder = self.session.start_episode(self.task_edit.text())
        if folder is not None:
            self.log(f"Recording {folder.name}: {self.task_edit.text().strip()}")

    def _stop_episode(self, success: bool | None) -> None:
        name = Path(self.session.episode.folder).name if self.session.episode else ""
        folder = self.session.stop_episode(success)
        if folder is not None:
            self.log(f"Saved {name} as {'success' if success else 'failed'} in {folder.parent}")
        elif name:
            self.log(f"Discarded {name}.")
        self.count_episodes()

    def choose_demo_dir(self) -> None:
        current = self.session.demo_dir
        start = current if current.exists() else current.parent
        chosen = QFileDialog.getExistingDirectory(self, "Save demonstrations in", str(start))
        if not chosen:
            return
        if not self.session.set_demo_dir(Path(chosen)):
            self.log("Stop the episode before changing the folder.")
            return
        self.log(f"Demonstrations are saved in {chosen}")
        self.count_episodes()

    def count_episodes(self) -> None:
        episodes = list_episodes(self.session.demo_dir)
        good = sum(1 for e in episodes if e["success"])
        self.episodes_label.setText(
            f"{len(episodes)} episodes saved ({good} success, {len(episodes) - good} failed) "
            f"in {self.session.demo_dir}"
        )
        self.episodes_changed()

    def refresh(self, snap: Snapshot) -> None:
        recording = bool(snap.recording)
        self.task_edit.setEnabled(not recording)
        has_task = bool(self.task_edit.text().strip())
        self.record_btn.setEnabled(snap.scene_on and snap.teleop_on and has_task and not recording)
        for b in (self.success_btn, self.failed_btn, self.discard_btn):
            b.setEnabled(recording)
        self.folder_btn.setEnabled(not recording)
        if recording:
            text = (
                f"{dot('#e65046')} Recording {Path(snap.recording).name} · "
                f"{snap.episode_seconds:.1f} s · {snap.episode_frames} frames"
            )
        elif not snap.scene_on:
            text = f"{dot(MUTED)} Start the scene camera (step 2)"
        elif not snap.teleop_on:
            text = f"{dot(MUTED)} Start teleoperation to record"
        elif not has_task:
            text = f"{dot(MUTED)} Describe the task first"
        else:
            text = f"{dot('#50dc64')} Ready to record"
        self.record_status.setText(text)


class TrainPanel(Panel):
    """Exports the episodes of one task, then trains on them, each in a child process."""

    def __init__(self, session: TeleopSession, log: Log, trained: Callable[[], None]) -> None:
        """`trained` runs when a policy is ready (step 8 lists it)."""
        super().__init__("7  Train from demonstrations · imitation learning", session, log)
        self.trained = trained
        v = QVBoxLayout(self)
        v.addWidget(
            hint(
                "Trains an ACT policy (LeRobot) on the graphics card from the successful "
                "episodes of one task, to copy what you did: first the episodes are exported, "
                "then the training runs. Needs an NVIDIA graphics card. The first run "
                "downloads LeRobot and PyTorch (several GB)."
            )
        )
        grid = QGridLayout()
        self.train_task = QComboBox()
        self.train_steps = QSpinBox()
        self.train_steps.setRange(100, 1_000_000)
        self.train_steps.setSingleStep(10_000)
        self.train_steps.setValue(DEFAULT_STEPS)
        self.train_steps.setToolTip("LeRobot's default for ACT is 100 000 steps.")
        grid.addWidget(QLabel("Task"), 0, 0)
        grid.addWidget(self.train_task, 0, 1)
        grid.addWidget(QLabel("Steps"), 1, 0)
        grid.addWidget(self.train_steps, 1, 1)
        v.addLayout(grid)
        row = QHBoxLayout()
        self.train_btn = QPushButton("Train")
        self.train_btn.setMinimumHeight(36)
        self.train_btn.clicked.connect(self.start)
        self.train_stop_btn = QPushButton("Stop")
        self.train_stop_btn.clicked.connect(self.stop)
        row.addWidget(self.train_btn, stretch=2)
        row.addWidget(self.train_stop_btn, stretch=1)
        v.addLayout(row)
        self.train_progress = QProgressBar()
        self.train_progress.setTextVisible(False)
        self.train_progress.setFixedHeight(8)
        v.addWidget(self.train_progress)
        self.train_status = wrapped()
        v.addWidget(self.train_status)
        self.loss_plot = pg.PlotWidget()
        self.loss_plot.setBackground("#151515")
        self.loss_plot.setFixedHeight(130)
        self.loss_plot.setLogMode(y=True)
        self.loss_plot.setLabel("left", "loss")
        self.loss_plot.setLabel("bottom", "step")
        self.loss_curve = self.loss_plot.plot(pen=pg.mkPen(ORANGE, width=2))
        self.loss_plot.setVisible(False)
        v.addWidget(self.loss_plot)
        self.train_proc: QProcess | None = None
        self.train_job: TrainingJob | None = None
        self.train_phase = ""
        self.train_episodes = 0
        self.train_progress_data = Progress()
        self.train_tail: deque[str] = deque(maxlen=12)
        self._train_stopping = False
        self._uv = ""

    def refresh_tasks(self) -> None:
        current = self.train_task.currentData()
        self.train_task.clear()
        for task, n in task_counts(self.session.demo_dir).items():
            self.train_task.addItem(f"{task} ({n} episodes)", task)
        if current is not None and (i := self.train_task.findData(current)) >= 0:
            self.train_task.setCurrentIndex(i)

    def start(self) -> None:
        task = self.train_task.currentData()
        if task is None or self.train_proc is not None:
            return
        uv = find_uv()
        if uv is None:
            self.log(f"Training needs uv; {UV_HINT}")
            return
        self.train_job = TrainingJob(
            task,
            self.session.demo_dir,
            steps=self.train_steps.value(),
            stamp=time.strftime("%Y%m%d_%H%M%S"),
        )
        self.train_job.clear_dataset()
        self.train_episodes = task_counts(self.session.demo_dir).get(task, 0)
        self.train_progress_data = Progress()
        self.loss_curve.setData([], [])
        self.loss_plot.setVisible(False)
        self._train_stopping = False
        self._uv = uv
        self.log(f"Exporting the episodes of '{task}' to {self.train_job.dataset}")
        self._run_step("export", self.train_job.export_command(uv))

    def _run_step(self, phase: str, command: list[str]) -> None:
        self.train_phase = phase
        self.train_tail.clear()
        proc = make_process(self, self._output, self._finished)
        proc.errorOccurred.connect(self._error)
        self.train_proc = proc
        proc.start(command[0], command[1:])
        self.refresh()

    def _output(self) -> None:
        if self.train_proc is None:
            return
        text = read_output(self.train_proc)
        self.train_progress_data.feed(text)
        self.train_tail.extend(output_lines(text))

    def _finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._output()
        self.train_proc = None
        job = self.train_job
        assert job is not None
        if self._train_stopping:
            self.log("Training stopped.")
        elif code != 0 or status != QProcess.ExitStatus.NormalExit:
            self.log(f"The {self.train_phase} step failed (exit code {code}). Last output:")
            for line in self.train_tail:
                self.log(f"  {line[-160:]}")
        elif self.train_phase == "export":
            self.log(f"Exported {self.train_progress_data.exported} episodes; training starts.")
            self._run_step("train", job.train_command(self._uv))
            return
        else:
            self.log(f"Training finished. The policy is in {job.model}")
            self.trained()
        self.train_phase = ""

    def _error(self, error: QProcess.ProcessError) -> None:
        """A process that never started sends no `finished`."""
        if error != QProcess.ProcessError.FailedToStart or self.train_proc is None:
            return
        self.log(f"Could not start the {self.train_phase} step: {self.train_proc.errorString()}")
        self.train_proc = None
        self.train_phase = ""

    def stop(self) -> None:
        if self.train_proc is not None:
            self._train_stopping = True
            stop_tree(self.train_proc.processId())

    def close_process(self) -> None:
        """Stop a running export or training before the app quits."""
        if self.train_proc is None:
            return
        self._train_stopping = True
        stop_tree(self.train_proc.processId())
        if not self.train_proc.waitForFinished(3000):
            self.train_proc.kill()

    def refresh(self) -> None:
        running = self.train_proc is not None
        self.train_btn.setEnabled(not running and self.train_task.count() > 0)
        self.train_stop_btn.setEnabled(running)
        self.train_task.setEnabled(not running)
        self.train_steps.setEnabled(not running)
        p = self.train_progress_data
        if self.train_phase == "export":
            n = self.train_episodes
            self.train_progress.setRange(0, max(n, 1))
            self.train_progress.setValue(p.exported)
            text = f"{dot('#ffaa00')} Exporting episode {p.exported}/{n}"
        elif self.train_phase == "train":
            self.train_progress.setRange(0, max(p.total_steps, 1))
            self.train_progress.setValue(p.step)
            if p.total_steps:
                text = f"{dot('#ffaa00')} Training step {p.step:,}/{p.total_steps:,}"
            else:
                text = f"{dot('#ffaa00')} Preparing the training (first run: downloads)…"
            if p.losses:
                text += f" · loss {p.losses[-1][1]:.3f}"
            if len(p.losses) >= 2:
                steps, losses = zip(*p.losses, strict=True)
                self.loss_curve.setData(list(steps), list(losses))
                self.loss_plot.setVisible(True)
        elif self.train_task.count() == 0:
            text = f"{dot(MUTED)} Record successful episodes first"
        else:
            text = f"{dot(MUTED)} Ready to train"
        self.train_status.setText(text)


class PolicyPanel(Panel):
    def __init__(self, session: TeleopSession, log: Log) -> None:
        super().__init__("8  Run a policy · imitation learning", session, log)
        v = QVBoxLayout(self)
        v.addWidget(
            hint(
                "A policy from step 7 drives the hand from the scene camera; the webcam that "
                "tracks you does nothing. Set up the scene as in the recordings, turn on Gentle "
                "grip in step 5 to limit the force, hand the object over as you did then, and "
                "mark each try. Stop opens the hand."
            )
        )
        grid = QGridLayout()
        self.policy_combo = QComboBox()
        self.policy_combo.currentIndexChanged.connect(lambda _: self.count_trials())
        refresh = QPushButton("↻")
        refresh.setFixedWidth(32)
        refresh.setToolTip("Look for newly trained policies.")
        refresh.clicked.connect(self.find_models)
        grid.addWidget(QLabel("Policy"), 0, 0)
        grid.addWidget(self.policy_combo, 0, 1)
        grid.addWidget(refresh, 0, 2)
        self.policy_steps = QSpinBox()
        self.policy_steps.setRange(1, 100)
        self.policy_steps.setValue(DEFAULT_ACTION_STEPS)
        self.policy_steps.setSuffix(" frames")
        self.policy_steps.setToolTip(
            "ACT plans 100 actions (3.3 s) at once. It looks at the camera again after this "
            "many: 10 is every third of a second, fewer reacts faster."
        )
        grid.addWidget(QLabel("Look again every"), 1, 0)
        grid.addWidget(self.policy_steps, 1, 1, 1, 2)
        v.addLayout(grid)
        self.policy_btn = QPushButton("▶  Run policy")
        self.policy_btn.setMinimumHeight(40)
        self.policy_btn.clicked.connect(self.toggle)
        v.addWidget(self.policy_btn)
        row = QHBoxLayout()
        self.trial_ok_btn = QPushButton("Try: success")
        self.trial_fail_btn = QPushButton("Try: failed")
        for b, ok in ((self.trial_ok_btn, True), (self.trial_fail_btn, False)):
            b.setToolTip("Saves the result; the next try starts.")
            b.clicked.connect(lambda _=False, ok=ok: self.end_trial(ok))
            row.addWidget(b)
        v.addLayout(row)
        self.policy_status = wrapped()
        v.addWidget(self.policy_status)
        self.trials_label = wrapped()
        self.trials_label.setStyleSheet(f"color:{MUTED}")
        v.addWidget(self.trials_label)
        self.find_models()

    def find_models(self) -> None:
        refill(self.policy_combo, ((m.label, m) for m in find_models()), _same_path)
        self.count_trials()

    def count_trials(self) -> None:
        model: Model | None = self.policy_combo.currentData()
        if model is None:
            self.trials_label.setText("No trained policy yet: train one in step 7.")
            return
        self.trials_label.setText(trials_text(model))

    def toggle(self) -> None:
        if self.session.policy is not None:
            self.session.stop_policy()
            self.log("Policy stopped; the hand opened.")
            return
        model: Model | None = self.policy_combo.currentData()
        if model is None:
            return
        uv = find_uv()
        if uv is None:
            self.log(f"Running a policy needs uv; {UV_HINT}")
            return
        reason = self.session.start_policy(model, uv, self.policy_steps.value())
        if reason:
            self.log(f"Cannot run the policy: {reason}.")
            return
        self.log(f"Loading {model.label}; the hand opens and waits for the policy.")

    def end_trial(self, success: bool) -> None:
        path = self.session.end_trial(success)
        if path is not None:
            self.log(f"Try saved as {'success' if success else 'failed'} in {path}")
            self.count_trials()

    def refresh(self, snap: Snapshot) -> None:
        if snap.palm is not None:  # step 10 drives the hand
            self.policy_btn.setEnabled(False)
            self.policy_combo.setEnabled(False)
            self.policy_steps.setEnabled(False)
            for b in (self.trial_ok_btn, self.trial_fail_btn):
                b.setEnabled(False)
            self.policy_status.setText(f"{dot(MUTED)} Step 10 drives the hand")
            return
        running = bool(snap.policy)
        has_model = self.policy_combo.count() > 0
        can_run = snap.connected and snap.scene_on and not snap.busy and not snap.recording
        self.policy_btn.setEnabled(running or (can_run and has_model))
        self.policy_combo.setEnabled(not running)
        self.policy_steps.setEnabled(not running)
        for b in (self.trial_ok_btn, self.trial_fail_btn):
            b.setEnabled(snap.policy == "running")
        self.policy_btn.setText("■  Stop policy (opens the hand)" if running else "▶  Run policy")
        self.policy_btn.setStyleSheet(run_style(running, can_run and has_model))
        if snap.policy == "loading":
            text = f"{dot('#ffaa00')} Loading the policy on the graphics card…"
        elif snap.policy == "running":
            ms = "–" if math.isnan(snap.policy_ms) else f"{snap.policy_ms:.0f}"
            text = (
                f"{dot('#e65046')} The policy drives the hand · try {snap.trial_seconds:.0f} s"
                f" · peak force {snap.trial_peak:.0f} g · {snap.policy_steps} actions · "
                f"slowest reply {ms} ms"
            )
        elif not has_model:
            text = f"{dot(MUTED)} Train a policy first (step 7)"
        elif not snap.connected:
            text = f"{dot(MUTED)} Connect the hand first"
        elif not snap.scene_on:
            text = f"{dot(MUTED)} Start the scene camera (step 2)"
        else:
            text = f"{dot('#50dc64')} Ready to run"
        self.policy_status.setText(text)


def _same_path(a: Model, b: Model) -> bool:
    return a.path == b.path
