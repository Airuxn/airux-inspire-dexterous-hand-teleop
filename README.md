<div align="center">

# airux-inspire-dexterous-hand-teleop

### Teleoperate, record and collect data, train and deploy policies on the Inspire RH56

<sub>By <a href="https://github.com/Airuxn">Airuxn</a> · CLI: <code>airux-inspire-teleop</code></sub>

Webcam hand tracking, a low-latency Modbus driver, demonstration export to LeRobot, and RL in a
fitted MuJoCo twin — with policies that run on the physical hand from a scene camera.

[![CI](https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop/actions/workflows/ci.yml/badge.svg)](https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Airuxn/airux-inspire-dexterous-hand-teleop/graph/badge.svg)](https://codecov.io/gh/Airuxn/airux-inspire-dexterous-hand-teleop)
![Python](https://img.shields.io/badge/python-3.14-blue)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

<table>
  <tr>
    <td width="50%" align="center">
      <a href="docs/images/demo.mp4">
        <img src="docs/images/demo.webp" width="95%" alt="Inspire RH56 on a desk mirroring the operator's hand">
      </a>
      <br />
      <sub><b>Teleoperation and data collection</b> — the desk hand follows your hand through webcam and collects data</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/rl_grasp.webp" width="95%" alt="RL grasp policy running on the physical Inspire hand">
      <br />
      <sub><b>Trained RL policy on hardware</b> — the hand grabs the can when the object is detected</sub>
    </td>
  </tr>
</table>

| Highlight | Result |
| --- | --- |
| RL grasp on the real hand | **12 / 12** — `grasp_20261212_125402`, palm camera |
| Imitation (Red Bull can) | **25 / 33** with ACT |
| Camera → motion | **215 ms** median @ 30 fps |

<br />

**[Install in 30 seconds](#quick-start)** · **[Documentation](#documentation)** · **[Benchmarks](#benchmarks-on-hardware)** · **[License](#license)**

</div>

---

## Quick start

**Linux** and **[uv](https://docs.astral.sh/uv/)** (Python 3.14; uv can install it for you).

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
```

Human demonstrations and simulation training share the same driver and retargeting. Export
demos through LeRobot, train ACT, and run **IL policies** on the hand; or train **RL policies**
in parallel twins and deploy `best.npz` (step 10) with the scene camera watching the palm.

## Documentation

Full guides: **[docs/](docs/README.md)**

| Guide | Topics |
| --- | --- |
| [App](docs/app.md) | Connect, teleop, record, imitation window (6–8), RL window (9–10) |
| [CLI](docs/cli.md) | `run`, `calibrate`, `export`, `train`, headless workflows |
| [Imitation learning](docs/learning.md) | Episodes, datasets, ACT, evaluation |
| [Digital twin & RL](docs/twin.md) | System ID, GPU training, running on the hand |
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
| RL grasp `grasp_20261212_125402` | 12 / 12 tries — hand-only obs + palm camera — [details](docs/twin.md#running-on-the-hand) |

Release history: [CHANGELOG.md](CHANGELOG.md).

## Capabilities

- **Teleop** at up to 60 Hz from a single webcam — open/fist calibration, optional pinch assist
- **Scene camera** for demonstration episodes and policies that see the robot hand
- **Imitation** — record → LeRobot export → ACT on the GPU
- **RL** — parallel twins, hand-only policies, `best.npz` on the physical hand
- **Without hardware** — simulated hand and twin for tests (`uv sync --extra sim`)

## License

Licensed under **[Apache License 2.0](LICENSE)** — commercial use allowed. Redistribution
must include [LICENSE](LICENSE) and [NOTICE](NOTICE) (copyright and **Airuxn** attribution).

**If you use this project** in a paper, product, demo or fork, please:

1. Keep the LICENSE and NOTICE files (or the same attribution text) with your distribution.
2. Link to **https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop** in docs, README or
   credits (same as other Apache robotics projects).
3. For academic work, cite via [CITATION.cff](CITATION.cff) (GitHub shows a *Cite this repository*
   button).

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

⭐ **If this project helped you, please star the repo** — it helps others discover the work and
keeps development visible.

[![Star on GitHub](https://img.shields.io/github/stars/Airuxn/airux-inspire-dexterous-hand-teleop?style=social&label=Star)](https://github.com/Airuxn/airux-inspire-dexterous-hand-teleop)

</div>