"""Base class of the numbered steps in the sidebar and the learning windows."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QGroupBox

from ..session import TeleopSession

Log = Callable[[str], None]


class Panel(QGroupBox):
    """One step: owns its widgets and handlers and talks to the shared session.

    `refresh(snap)` is called about 30 times a second with the latest snapshot.
    """

    def __init__(self, title: str, session: TeleopSession, log: Log) -> None:
        super().__init__(title)
        self.session = session
        self.log = log
