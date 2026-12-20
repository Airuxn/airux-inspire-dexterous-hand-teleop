# Development


[← Documentation](README.md)

## Project layout

```
inspire_teleop/
  driver.py      Modbus RTU client and InspireHand API
  sim_serial.py  emulated hand for --mock and tests
  tracking.py    webcam capture and MediaPipe hand landmarks
  retarget.py    landmarks -> actuator features, calibration
  pinch.py       pinch detection and the pinch assist grasp sequence
  filters.py     One Euro filter
  link.py        fixed-rate hand link thread with CSV logging
  shadow.py      predicted angles from the sent commands, fingers behind the prediction
  demos.py       demonstration episodes: scene camera video, state and action per frame;
                 splitting a recording into one episode per grasp
  training.py    export and training commands for the app and the CLI, progress parsing
  policy.py      runs a trained policy on the hand, counts successful tries
  rl.py          reinforcement learning commands for the app, progress parsing, runs
  grasp_policy.py  runs an RL grasp policy (best.npz, numpy only) or the scripted pinch on
                 the hand, filming each try
  palm_watch.py  tells from the scene camera when an object lies still in the palm
  learning/      LeRobot export, ACT and RL training and policy scripts, run in their own
                 environment
  grasp.py       contact and grasp detection from the force sensors
  session.py     camera -> tracking -> retargeting -> hand pipeline
  calibration_flow.py  guided calibration steps of the app
  routines.py    finger test, step response and force sensor zeroing
  latency.py     camera-to-motion latency recording and analysis
  app.py         Qt desktop app: main window, refresh loop, crash reporting
  ui/            the app's widgets and one panel per numbered step: hand (1, 3),
                 cameras (2), calibration (4), teleop (5), imitation (6–8),
                 reinforcement (9–10), planning (11–13); style and helpers are shared
  planning/      model-based grasp planning: objects, the twin scene, grips and the
                 planner, depth perception, RealSense reader, camera-to-hand calibration,
                 live detection, the tip pinch and grips on the real hand
  teleop.py      minimal OpenCV window for `run` and `calibrate`
  cli.py         `airux-inspire-teleop` command line
  paths.py       XDG config, data and cache paths (`airux-inspire-dexterous-hand-teleop`, legacy fallback)
  assets/        app icon
  twin/          digital twin: fitted actuator model, MuJoCo model, DigitalTwin, the
                 emulated serial port on the twin, the app's 3D rendering, the can
                 handover task and its GPU version (MuJoCo Warp)
scripts/         measurement probes, plots, twin build, fit and sim-vs-real comparison
tests/           unit, vision and headless app tests (no hardware or webcam needed)
docs/            hardware notes, digital twin, measured data and images
```

## Config and data on disk

The app stores calibration, logs, demonstrations, datasets, policies and RL runs under
`airux-inspire-dexterous-hand-teleop` in `$XDG_CONFIG_HOME`, `$XDG_DATA_HOME` and `$XDG_CACHE_HOME` (see
`inspire_teleop/paths.py`). Older folders `airux-inspire-hand` or `inspire-hand-teleop` are
used automatically when the new path does not exist yet.

## Development

```bash
uv sync --extra sim
uv run pytest --cov                                   # tests + coverage (fails below 85%)
uv run ruff check . && uv run ruff format --check .   # lint and formatting
uv run pyright                                        # static type check
```

The tests need no hand and no webcam:

- **Driver and protocol**: Modbus framing, CRC, exception replies, timeouts and register
  layout, against an emulated hand (`sim_serial.py`) with a simulated clock, so motion tests
  are exact and do not depend on machine speed.
- **Vision, end to end**: real hand photos (fist, victory, pointing, thumbs-up) go through
  MediaPipe, retargeting and calibration; the test checks which actuators open and close.
- **Pipeline**: a still image stands in for the webcam and drives the emulated hand through
  the full session, including the `run` and `calibrate` windows and video recording.
- **App**: the Qt window runs headless (`QT_QPA_PLATFORM=offscreen`) and the test clicks
  through connect, hand test, step response, calibration, gentle grip, logging and
  teleoperation.
- **Force and grasp**: the recorded free-closing and bottle-grasp data are replayed through
  the grasp detector; the emulated hand runs the force zeroing routine and simulates objects
  that stop a finger, for gentle grip.
- **Digital twin**: the fitted actuator model is checked against the recorded step responses
  (RMSE below 35 units per actuator) and for dead time, speed limits and end offsets; the
  MuJoCo twin follows commands and the thumb stops on the closed fingers. The simulated
  hand runs on the twin through the session and the app, and the 3D view renders offscreen
  (EGL). Skipped without the `sim` extra. The can handover: the scripted grip holds the can,
  a thumb left out or two fingers on top do not count as a grasp, and the reward ranks them.
  The GPU twin (`tests/test_batch.py`, skipped without MuJoCo Warp and a CUDA device) matches
  the CPU twin's stop angles, forces, geometry and observation.
- **Predicted versus measured**: the teleoperation and bottle recordings are replayed through
  the shadow twin and the lag detector (nothing flagged in free motion, all four fingers on
  the bottle); a simulated object under the index is flagged through the session and the app.
- **Demonstrations**: video frames, state and action stay in step in `scene.avi` and
  `frames.csv`; failed episodes keep their label, discarded ones are deleted; a lost
  connection or stopped scene camera saves the episode as failed; the app records, saves and
  discards episodes through its buttons.
- **Splitting and training**: a recorded episode with three grasps splits into three
  episodes with identical rows and matching video frames; the export drops frames before
  the first command and rejects gaps; progress is parsed from real LeRobot output; the app
  runs export and training as processes (stand-ins for LeRobot), shows failures with their
  output, and stops them. The LeRobot scripts are checked to parse as Python 3.12.
- **Running a policy**: a stand-in process speaks the policy protocol (checked to match
  `run_policy.py`); its actions reach the emulated hand clipped to 0–1000, tries are saved
  and counted, and a crash, a disconnect, a lost connection or a stopped scene camera ends
  the run and opens the hand, through the session and through the app's buttons.
- **CLI and routines**: `ports`, `check`, `wiggle`, `step`, `force-zero`, `latency`, `run`,
  error messages and exit codes.

CI runs lint and type checks (against Python 3.12, the oldest supported), then the tests with
coverage on Python 3.12, 3.13 and 3.14;
the coverage table is shown in each run's summary and uploaded to
[Codecov](https://codecov.io/gh/Airuxn/airux-inspire-dexterous-hand-teleop). Every Monday CI also runs
against the newest releases of all dependencies, and Dependabot opens a weekly pull request
for dependency and GitHub Actions updates.

