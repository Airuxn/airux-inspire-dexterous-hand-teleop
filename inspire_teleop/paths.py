"""XDG config, data and cache directories for this application."""

from __future__ import annotations

import os
from pathlib import Path

APP_SLUG = "airux-inspire-dexterous-hand-teleop"
LEGACY_SLUGS = ("airux-inspire-hand", "inspire-hand-teleop")


def _pick_app_dir(parent: Path) -> Path:
    new = parent / APP_SLUG
    if new.is_dir():
        return new
    for slug in LEGACY_SLUGS:
        legacy = parent / slug
        if legacy.is_dir():
            return legacy
    return new


def config_app_dir() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return _pick_app_dir(base)


def share_app_dir() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return _pick_app_dir(base)


def cache_app_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return _pick_app_dir(base)


def default_calibration_path() -> Path:
    return config_app_dir() / "calibration.json"


def default_demo_dir() -> Path:
    return share_app_dir() / "demos"


def model_cache_path() -> Path:
    return cache_app_dir() / "hand_landmarker.task"
