"""Plumbing shared by the panels: child processes, refillable lists and trial counts."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment
from PySide6.QtWidgets import QComboBox

from ..policy import Model, trial_counts

UV_HINT = "install it from https://docs.astral.sh/uv/"


def make_process(parent: QObject, output: Callable[[], None], finished) -> QProcess:
    """An unstarted child process with unbuffered, merged output."""
    proc = QProcess(parent)
    proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
    env = QProcessEnvironment.systemEnvironment()
    env.insert("PYTHONUNBUFFERED", "1")
    proc.setProcessEnvironment(env)
    proc.readyReadStandardOutput.connect(output)
    proc.finished.connect(finished)
    return proc


def read_output(proc: QProcess) -> str:
    return bytes(proc.readAllStandardOutput().data()).decode(errors="replace")


def output_lines(text: str) -> list[str]:
    """Non-empty lines; progress bars rewrite their line with \\r."""
    return [line for line in re.split(r"[\r\n]+", text) if line.strip()]


def refill(combo: QComboBox, items: Iterable[tuple[str, Any]], same: Callable[[Any, Any], bool]):
    """Replace the entries and keep the current choice, without signalling the change."""
    current = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    for label, data in items:
        combo.addItem(label, data)
        if current is not None and same(data, current):
            combo.setCurrentIndex(combo.count() - 1)
    combo.blockSignals(False)


def trials_text(model: Model) -> str:
    ok, failed = trial_counts(model)
    n = ok + failed
    rate = f" ({ok / n:.0%})" if n else ""
    return f"{n} tries: {ok} success, {failed} failed{rate} · saved in {model.evaluation}"
