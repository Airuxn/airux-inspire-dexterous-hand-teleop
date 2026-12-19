# Roadmap

## Shipped

- Webcam teleoperation, calibration, desktop app; RH56 tested on hardware
- Measured Modbus latency, step response, camera-to-motion latency, force sensors ([hardware.md](hardware.md))
- MuJoCo twin fitted to step responses; predicted vs measured in teleop ([twin.md](twin.md))
- Demonstration recording, LeRobot export, ACT training and policy runs ([learning.md](learning.md))
- Imitation on the can: 25 of 33 tries success (76 %) on the physical hand
- RL handover in simulation (pinch from ready pose); hand-only policy 85/91 on CPU twin ([twin.md](twin.md#training-on-the-gpu))
- RL on the physical hand: `grasp_20261212_125402`, **26 of 26** marked successes on three cans (2026-12-14/15; [app.md](app.md) step 10)

## Open

- [ ] Fine-tune and polish the app (structure, UX, docs)

Release notes: [CHANGELOG.md](../CHANGELOG.md).