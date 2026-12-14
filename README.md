# inspire-hand-teleop

[![CI](https://github.com/Airuxn/inspire-hand-teleop/actions/workflows/ci.yml/badge.svg)](https://github.com/Airuxn/inspire-hand-teleop/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Airuxn/inspire-hand-teleop/graph/badge.svg)](https://codecov.io/gh/Airuxn/inspire-hand-teleop)
![Python](https://img.shields.io/badge/python-3.14-blue)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial-blue)](LICENSE)

Real-time teleoperation of the **Inspire RH56** dexterous hand from an ordinary webcam,
plus recording, imitation learning and reinforcement learning on the same hardware. MediaPipe
tracks your hand, retargeting maps 21 landmarks to six actuators, and a Modbus RTU driver
sends targets at low latency. A Qt app covers connect → calibrate → teleop → train → run a
policy on the hand.

**Contents:** [Install](#install) · [Documentation](#documentation) · [Results](#results-on-the-physical-hand) · [License](#license)

<p align="center">
  <a href="docs/images/demo.mp4">
    <img src="docs/images/demo.webp" width="300" alt="The Inspire hand following a human hand in real time">
  </a>
  <br>
  <sub>Physical RH56: the hand on the desk mirrors the operator's fingers (phone video, 25 s —
  click to play).</sub>
</p>

<p align="center">
  <img src="docs/images/app.png" width="420" alt="Desktop app with target and measured finger bars">
  <br>
  <sub>App with a simulated hand: orange = webcam target, green = measured angle; forces turn
  green on contact. Details in the <a href="docs/app.md">app guide</a>.</sub>
</p>

Teleoperation is how most robot-learning datasets start: a human demonstrates, the robot
mirrors, and the trajectories train policies. This repository is that pipeline for a dexterous
humanoid hand (the RH56 family used on platforms such as the Unitree G1): teleop, recorded
demos, ACT on LeRobot, and RL in a fitted MuJoCo twin with policies that can run on the real
hand from a scene camera.

## Install

Linux, Python 3.14 and [uv](https://docs.astral.sh/uv/) (uv can install Python for you).

```bash
git clone https://github.com/Airuxn/inspire-hand-teleop
cd inspire-hand-teleop
uv sync
uv run inspire-teleop app
```

Optional: `scripts/install_desktop.sh` for a menu launcher; `uv sync --extra sim` for the
MuJoCo twin view in the app ([digital twin](docs/twin.md)). Add your user to `dialout` for
serial access. Wiring and the register map: [docs/hardware.md](docs/hardware.md). The
MediaPipe model (~8 MB) downloads on first run.

## Documentation

Step-by-step guides live in **[docs/](docs/README.md)** so this page stays short:

| Guide | Use when you want to… |
| --- | --- |
| [**App**](docs/app.md) | Use the Qt UI: teleop, record demos, train, run policies (steps 1–10) |
| [**CLI**](docs/cli.md) | Run `inspire-teleop run`, `export`, `train`, calibration from a terminal |
| [**Imitation learning**](docs/learning.md) | Episodes, LeRobot datasets, ACT training, evaluation CSV |
| [**Architecture**](docs/architecture.md) | Retargeting, driver, pinch assist, how the session is wired |
| [**Hardware**](docs/hardware.md) | CH340 setup, latency and step-response measurements |
| [**Digital twin & RL**](docs/twin.md) | System ID, GPU handover training, `best.npz` on the physical hand |
| [**Development**](docs/development.md) | Repository layout, tests, CI |
| [**Roadmap**](docs/roadmap.md) | What is done and what is left |

## Results on the physical hand

Tested on an Inspire RH56 over a CH340 USB–RS485 adapter ([methods](docs/hardware.md#measurements)).

| | |
| --- | --- |
| **Camera → motion** | 215 ms median at 30 fps (21 ms software) |
| **Twin vs teleop** | 39–40 mean angle error on 0…1000 scale |
| **Imitation (Red Bull can)** | 25 / 33 tries success with ACT ([details](docs/learning.md#running-a-policy)) |
| **RL grasp (`grasp_20261212_125402`)** | 12 / 12 tries success; hand-only obs + palm camera ([details](docs/twin.md#running-on-the-hand)) |

[Changelog](CHANGELOG.md) lists releases.

## What is in the box

- Webcam teleop at up to 60 Hz, with open/fist calibration and optional pinch assist
- Second **scene camera** for demos and policies that watch the robot hand
- Demonstrations → LeRobot export → **ACT** on the GPU
- **RL** can handover in thousands of parallel twins; **hand-only** policies export to
  `best.npz` for step 10 on the real hand
- Simulated hand and MuJoCo twin so tests run without hardware (`uv sync --extra sim`)

## License

This project is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). You may
use, study and modify it for personal, educational and research purposes; commercial use is
not permitted.

The MediaPipe hand model is downloaded at runtime under its own license. Test images in
`tests/data` are from MediaPipe (Apache 2.0). RH56 meshes in `inspire_teleop/twin/model`
come from [rh56dfx_description](https://github.com/ookkshirsagar/rh56dfx_description)
(MIT).

## Support

- [Open an issue](https://github.com/Airuxn/inspire-hand-teleop/issues)
- Hardware and measurements: [docs/hardware.md](docs/hardware.md)

---

**If this project helped you, please give it a star** — it helps others find the repo.