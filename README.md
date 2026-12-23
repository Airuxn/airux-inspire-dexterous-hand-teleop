<div align="center">

<h1 align="center">
airux-inspire-dexterous-hand-teleop<br>

[![CI](https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop/actions/workflows/ci.yml/badge.svg)](https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Airuxn/airux-inspire-dexterous-hand-teleop/graph/badge.svg)](https://codecov.io/gh/Airuxn/airux-inspire-dexterous-hand-teleop)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

</h1>

### Teleoperate, collect data, train & deploy policies + grasp planning on the Inspire RH56

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/images/teleop.mp4">
        <img src="docs/images/teleop.webp" width="95%" alt="Inspire RH56 on a desk mirroring the operator's hand">
      </a>
      <br />
      <sub><b>Teleoperation and data collection</b> — the desk hand follows your hand through webcam and collects data</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/images/grasp_planning.mp4">
        <img src="docs/images/grasp_planning.webp" width="95%" alt="Model-based grasp planning on the physical Inspire hand">
      </a>
      <br />
      <sub><b>Model-based grasp planning on hardware</b> — the depth camera measures the object you hand over, the twin plans the grip, and the hand performs the grip</sub>
    </td>
  </tr>
</table>

**[Install in 30 seconds](#quick-start)** · **[Documentation](#documentation)** · **[Benchmarks](#benchmarks-on-hardware)** · **[License](#license)**

Webcam-based hand tracking, low-latency Modbus control, human demonstration capture for LeRobot dataset collection and imitation learning, or reinforcement learning using a calibrated MuJoCo digital twin. Trained policies are then deployed to the physical robotic hand using scene-camera perception. Additonal: Without any training, model-based grasp planning measures a presented object with a depth camera, tries grips on it in the twin and runs the succesfull grasp on the hand.

<sub>By <a href="https://github.com/Airuxn">Airuxn</a> · CLI: <code>airux-inspire-teleop</code></sub>

| Highlight | Result |
| --- | --- |
| RL grasp on the real hand | **26 / 26** on three cans, three sessions — palm camera |
| IL grasp on the real hand | **25 / 33** with ACT |
| Camera → motion | **215 ms** median @ 30 fps |
| Model-based grasp planning | depth camera calibrated to the hand without a marker, twin fit **1.8 mm**; a grip that holds in the twin in **0.4–0.8 s** |

</div>

---

## Quick start

**Linux** and **[uv](https://docs.astral.sh/uv/)** (Python 3.12, 3.13 or 3.14; uv can install it for you).

```bash
git clone https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop
cd airux-inspire-dexterous-hand-teleop
uv sync
uv run airux-inspire-teleop app
```

| Optional | Command / link |
| --- | --- |
| Menu launcher | `scripts/install_desktop.sh` |
| MuJoCo twin in the UI | `uv sync --extra sim` — [digital twin](docs/twin.md) |
| Model-based grasp planning | `uv sync --extra sim --extra camera` and an Intel RealSense (tested: D435i) — [planning](docs/planning.md) |
| USB serial access | Add your user to `dialout`; wiring: [hardware](docs/hardware.md) |
| First camera start | MediaPipe hand model (~8 MB) downloads once |
| Existing installs | Older `airux-inspire-hand` / `inspire-hand-teleop` data dirs still work |

## How it fits together

```mermaid
flowchart LR
  W[Webcam] --> M[MediaPipe]
  M --> R[Retargeting]
  R --> H[Inspire RH56]
  H --> D[Demo episodes]
  D --> I[IL policies]
  I --> H
  H --> T[MuJoCo twin]
  T --> P[RL policies]
  P --> H
  C[Depth camera] --> G[Grasp planner]
  T --> G
  G --> H
```

Human demonstrations and simulation training share the same driver and retargeting. Export
demos through LeRobot, train ACT, and run **IL policies** on the hand; or train **RL policies**
in parallel twins and deploy `best.npz` (step 10) with the scene camera watching the palm.
As an extra, **model-based grasp planning** (steps 11–13) needs no training: a depth camera
measures the object held in front of the hand, the twin tries grips on that shape and the
hand runs the first one that holds.

## Documentation

Full guides: **[docs/](docs/README.md)**

| Guide | Topics |
| --- | --- |
| [App](docs/app.md) | Connect, teleop, record, imitation window (6–8), RL window (9–10), planning window (11–13) |
| [CLI](docs/cli.md) | `run`, `calibrate`, `export`, `train`, headless workflows |
| [Imitation learning](docs/learning.md) | Episodes, datasets, ACT, evaluation |
| [Digital twin & RL](docs/twin.md) | System ID, GPU training, running on the hand |
| [Model-based grasp planning](docs/planning.md) | Depth camera, calibration, grips tried in the twin, tip pinch |
| [Hardware](docs/hardware.md) | CH340, registers, latency measurements |
| [Architecture](docs/architecture.md) | Pipeline, pinch assist, session layout |
| [Development](docs/development.md) | Layout, tests, CI |
| [Roadmap](docs/roadmap.md) | Shipped work and next steps |

## Benchmarks on hardware

Measured on an Inspire RH56 over a CH340 USB–RS485 adapter
([methods](docs/hardware.md#measurements)).

| Metric | Result |
| --- | --- |
| Camera → motion | 215 ms median at 30 fps (21 ms software) |
| Twin vs teleop | 39–40 mean angle error on 0…1000 scale |
| Imitation (Red Bull can) | 25 / 33 tries — [details](docs/learning.md#running-a-policy) |
| RL grasp `grasp_20261212_125402` | 26 / 26 tries on three cans in three sessions (lighting and background changed) — hand-only obs + palm camera — [details](docs/twin.md#running-on-the-hand) |

Release history: [CHANGELOG.md](CHANGELOG.md).

## Capabilities

- **Teleop** at up to 60 Hz from a single webcam — open/fist calibration, optional pinch assist
- **Scene camera** for demonstration episodes and policies that see the robot hand
- **Imitation** — record → LeRobot export → ACT on the GPU
- **RL** — parallel twins, hand-only policies, `best.npz` on the physical hand
- **Model-based grasp planning** (extra) — a RealSense depth camera measures the object, the twin tries grips on it and the real hand runs one; thin objects are pinched tip to tip
- **Without hardware** — simulated hand and twin for tests (`uv sync --extra sim`)

## License

Licensed under **[Apache License 2.0](LICENSE)** — commercial use allowed. Redistribution
must include [LICENSE](LICENSE) and [NOTICE](NOTICE) (copyright and **Airuxn** attribution).
For academic work, cite via [CITATION.cff](CITATION.cff).

<details>
<summary><b>Third-party components</b></summary>

The MediaPipe hand model is downloaded at runtime under its own license. Test images in
`tests/data` are from MediaPipe (Apache 2.0). RH56 meshes in `inspire_teleop/twin/model` come
from [rh56dfx_description](https://github.com/ookkshirsagar/rh56dfx_description) (MIT).

</details>

## Support

Questions and bugs: [open an issue](https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop/issues).
Hardware setup and measurements: [docs/hardware.md](docs/hardware.md).

---

<div align="center">

⭐ **If this project has been useful, please star the repo.**

[![Star on GitHub](https://img.shields.io/github/stars/Airuxn/airux-inspire-dexterous-hand-teleop?style=social&label=Star)](https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop)

</div>
