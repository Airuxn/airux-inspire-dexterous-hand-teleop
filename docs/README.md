# Documentation

Guides for **airux-inspire-dexterous-hand-teleop** — Inspire RH56 teleoperation, imitation learning and RL.
Install and measured results are on the [project README](../README.md); everything below goes
into detail.

```bash
uv run airux-inspire-teleop app    # start here
```

| Guide | What it covers |
| --- | --- |
| [app.md](app.md) | Qt app: connect, teleop, imitation window (steps 6–8), RL window (9–10) |
| [cli.md](cli.md) | `airux-inspire-teleop` subcommands and the minimal `run` window |
| [learning.md](learning.md) | Demonstration episodes, export, ACT training, running a policy |
| [architecture.md](architecture.md) | Pipeline, retargeting, pinch assist, driver, measurements summary |
| [hardware.md](hardware.md) | Wiring, registers, benchmarks on the physical hand |
| [twin.md](twin.md) | MuJoCo twin, system ID, GPU RL, running `best.npz` on the hand |
| [planning.md](planning.md) | Model-based grasp planning: depth camera, calibration, grips in the twin, tip pinch |
| [development.md](development.md) | Source layout, tests, CI |
| [roadmap.md](roadmap.md) | Shipped work and open items |

Suggested path: [app.md](app.md) → [learning.md](learning.md) or [twin.md](twin.md) depending on
whether you use demonstrations or simulation-only RL.