"""Reinforcement learning in the MuJoCo twin: commands for `learning/train_grasp.py`, its
progress and the runs it has written.

Unlike imitation learning (`training.py`, ACT on recorded demonstrations), this needs no
demonstrations: the policy learns the can handover by trial and error in thousands of
simulated twins on the graphics card (MuJoCo Warp). A policy trained with `--hand-only` sees
only what the physical hand measures plus when the scene camera saw the object in the palm,
and is exported as best.npz for the hand (`grasp_policy.py`); the others also see where the
can is, which only the simulation knows.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .grasp_policy import HAND_OBS
from .policy import Model
from .training import LEARNING, data_dir

RL_SCRIPT = LEARNING / "train_grasp.py"
DEFAULT_RL_STEPS = 100_000_000

_RUN = re.compile(r"^run (.+?); \d+ training")
_TARGETS = re.compile(r"^(train|eval): (\d+) of (\d+) handovers can be held")
_ITERATION = re.compile(r"^it (\d+)/(\d+) steps ([\d.]+)M ([\d,]+)/s")
_EVAL = re.compile(r"\| eval ok ([\d.]+) drop ([\d.]+)")


def runs_dir() -> Path:
    return data_dir() / "rl"


def train_command(uv: str, steps: int, hand_only: bool = False) -> list[str]:
    """Training keeps the computer awake where systemd can: a suspend while the GPU is busy
    ended in a GPU fault that needed a reboot (docs/twin.md)."""
    command = [uv, "run", str(RL_SCRIPT), "--steps", str(steps)]
    if hand_only:
        command.append("--hand-only")
    inhibit = shutil.which("systemd-inhibit")
    if inhibit:
        command = [
            inhibit, "--what=sleep:idle:handle-lid-switch", "--who=airux-inspire-teleop",
            "--why=Reinforcement learning on the graphics card", *command,
        ]  # fmt: skip
    return command


def watch_command(uv: str, policy: Path) -> list[str]:
    return [uv, "run", str(RL_SCRIPT), "--watch", str(policy)]


@dataclass
class RLProgress:
    """Read from train_grasp.py's output."""

    run: Path | None = None
    targets: dict[str, tuple[int, int]] = field(default_factory=dict)
    iteration: int = 0
    iterations: int = 0
    steps: float = 0.0  # million
    rate: int = 0  # steps per second
    evals: list[tuple[float, float]] = field(default_factory=list)  # (million steps, held)
    _partial: str = ""

    def feed(self, text: str) -> None:
        """Output arrives in pieces; a line is read once its end has arrived."""
        *lines, self._partial = re.split(r"[\r\n]+", self._partial + text)
        for line in lines:
            if m := _RUN.match(line):
                self.run = Path(m.group(1))
            elif m := _TARGETS.match(line):
                self.targets[m.group(1)] = (int(m.group(2)), int(m.group(3)))
            elif m := _ITERATION.match(line):
                self.iteration, self.iterations = int(m.group(1)), int(m.group(2))
                self.steps = float(m.group(3))
                self.rate = int(m.group(4).replace(",", ""))
                if e := _EVAL.search(line):
                    self.evals.append((self.steps, float(e.group(1))))


@dataclass
class RLRun:
    """A training run folder with a saved policy."""

    path: Path
    steps: int = 0
    best: float | None = None  # highest test score without action noise
    latest: float | None = None
    cpu: float | None = None  # final test score on the CPU twin
    episodes: int = 0

    @property
    def policy(self) -> Path:
        best = self.path / "best.pt"
        return best if best.exists() else self.path / "policy.pt"

    @property
    def label(self) -> str:
        if self.latest is None:
            return f"{self.path.name} (no test yet)"
        return f"{self.path.name} ({self.steps / 1e6:.1f}M steps, {self.best:.0%} held)"


def load_run(path: Path) -> RLRun:
    run = RLRun(path)
    try:
        rows = json.loads((path / "progress.json").read_text())
    except (OSError, ValueError):
        rows = []
    tests = [r["eval"] for r in rows if "eval" in r]
    if rows:
        run.steps = int(rows[-1]["steps"])
    if tests:
        run.best = max(t["success_rate"] for t in tests)
        run.latest = tests[-1]["success_rate"]
        run.episodes = int(tests[-1]["episodes"])
    try:
        run.cpu = json.loads((path / "evaluation.json").read_text())["cpu"]["success_rate"]
    except (OSError, ValueError, KeyError):
        pass
    return run


def find_runs(root: Path | None = None) -> list[RLRun]:
    """Runs with a saved policy, newest first."""
    root = root or runs_dir()
    folders = sorted(root.glob("grasp_*"), reverse=True) if root.is_dir() else []
    return [load_run(f) for f in folders if (f / "policy.pt").exists()]


HAND_TRIALS = "hand_trials.csv"
SCRIPTED = "scripted_pinch"


def runs_on_hand(path: Path) -> bool:
    """Whether the exported policy needs only what the physical hand has."""
    try:
        with np.load(path / "best.npz") as f:
            return set(f["inputs"].tolist()) <= set(HAND_OBS)
    except (OSError, KeyError, ValueError):
        return False


def hand_models(root: Path | None = None) -> list[Model]:
    """What can grasp on the physical hand: hand-only runs, newest first, then the scripted
    pinch to compare with. Tries are recorded in the run's folder."""
    root = root or runs_dir()
    models = [
        Model(run.path / "best.npz", run.label, 0, run.path / HAND_TRIALS)
        for run in find_runs(root)
        if runs_on_hand(run.path)
    ]
    scripted = root / SCRIPTED
    models.append(
        Model(scripted / "none", "Scripted pinch (no learning)", 0, scripted / HAND_TRIALS)
    )
    return models
