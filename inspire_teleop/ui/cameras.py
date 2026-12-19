"""Step 2: the camera that tracks your hand and the scene camera that films the robot hand."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QComboBox, QGridLayout, QLabel, QPushButton

from ..cameras import CameraInfo, list_cameras, pick
from ..demos import load_settings, save_setting
from ..session import Snapshot, TeleopSession
from .panel import Log, Panel
from .style import MUTED, dot

TRACKING_CAMERA, SCENE_CAMERA = "tracking_camera", "scene_camera"  # keys in settings.json


class CamerasPanel(Panel):
    def __init__(self, session: TeleopSession, log: Log, tracking_index: int | None) -> None:
        """`tracking_index` picks the tracking camera; None uses the one chosen last time."""
        super().__init__("2  Cameras", session, log)
        grid = QGridLayout(self)
        self.camera_combo = QComboBox()
        self.camera_combo.setToolTip("The camera that films your hand; remembered by name.")
        self.camera_btn = QPushButton("Start camera")
        self.camera_btn.clicked.connect(self.toggle_camera)
        self.camera_status = QLabel()
        grid.addWidget(QLabel("Camera"), 0, 0)
        grid.addWidget(self.camera_combo, 0, 1)
        grid.addWidget(self.camera_btn, 1, 0, 1, 2)
        grid.addWidget(self.camera_status, 2, 0, 1, 2)
        self.scene_combo = QComboBox()
        self.scene_combo.setToolTip(
            "A second camera that films the robot hand, for imitation and reinforcement "
            "learning; teleoperation does not need it. Remembered by name."
        )
        self.scene_btn = QPushButton("Start scene camera")
        self.scene_btn.clicked.connect(self._toggle_scene_camera)
        grid.addWidget(QLabel("Scene camera"), 3, 0)
        grid.addWidget(self.scene_combo, 3, 1)
        grid.addWidget(self.scene_btn, 4, 0, 1, 2)
        self._choose_cameras(tracking_index)

    @property
    def _config_dir(self) -> Path:
        return self.session.calibration_path.parent

    def _choose_cameras(self, tracking_index: int | None) -> None:
        """Fill both camera lists and select the cameras chosen last time, by name."""
        cameras = list_cameras()
        for combo in (self.camera_combo, self.scene_combo):
            combo.clear()
            for camera in cameras:
                combo.addItem(camera.label, camera)
        settings = load_settings(self._config_dir)
        tracking = next((c for c in cameras if c.index == tracking_index), None)
        tracking = tracking or pick(cameras, settings.get(TRACKING_CAMERA))
        scene = pick(
            cameras, settings.get(SCENE_CAMERA), avoid=tracking.index if tracking else None
        )
        for combo, camera in ((self.camera_combo, tracking), (self.scene_combo, scene)):
            if camera is not None:
                combo.setCurrentIndex(cameras.index(camera))

    def toggle_camera(self) -> None:
        if self.session.camera is not None:
            self.session.stop_camera()
            self.log("Camera stopped.")
            return
        camera: CameraInfo = self.camera_combo.currentData()
        try:
            self.session.start_camera(camera.index)
        except RuntimeError as exc:
            self.log(f"Camera error: {exc}")
            return
        save_setting(self._config_dir, TRACKING_CAMERA, camera.key)
        self.log(f"Camera {camera.label} started.")

    def _toggle_scene_camera(self) -> None:
        if self.session.scene_camera is not None:
            self.session.stop_scene_camera()
            self.log("Scene camera stopped.")
            return
        camera: CameraInfo = self.scene_combo.currentData()
        tracking: CameraInfo = self.camera_combo.currentData()
        if self.session.camera is not None and camera.index == tracking.index:
            self.log(f"{camera.label} already tracks your hand; pick the other camera.")
            return
        try:
            self.session.start_scene_camera(camera.index, camera.label)
        except RuntimeError as exc:
            self.log(f"Scene camera error: {exc}")
            return
        save_setting(self._config_dir, SCENE_CAMERA, camera.key)
        self.log(f"Scene camera {camera.label} started.")

    def refresh(self, snap: Snapshot) -> None:
        self.camera_btn.setText("Stop camera" if snap.camera_on else "Start camera")
        self.camera_combo.setEnabled(not snap.camera_on)
        if not snap.camera_on:
            self.camera_status.setText(f"{dot(MUTED)} Camera off")
        elif snap.hand_detected:
            self.camera_status.setText(
                f"{dot('#50dc64')} {snap.handedness} hand tracked · {snap.fps:.0f} fps"
            )
        else:
            self.camera_status.setText(f"{dot('#ffaa00')} No hand in view · {snap.fps:.0f} fps")
        self.scene_btn.setText("Stop scene camera" if snap.scene_on else "Start scene camera")
        self.scene_combo.setEnabled(not snap.scene_on)
