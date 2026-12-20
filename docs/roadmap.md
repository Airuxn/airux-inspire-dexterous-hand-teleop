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
- [x] Model-based grasp planning in the twin from the fully open hand, any rigid shape
  (convex parts), measured by simulated depth cameras: with the best try sent when refused,
  32 of 60 held with two cameras and 25 with one where the real one is, against 21–22 with
  one fixed grip ([planning.md](planning.md))
- [x] Depth camera (RealSense D435i) and marker-free camera-to-hand calibration on the real
  hand; app steps 11–13 behind **Model-based grasp planning**
- [x] The first grip that holds in the twin (0.4–0.8 s in the app) and a tip pinch, without
  planning, for something thin where the thumb and index tips meet
- [ ] Planned grips on real objects, measured against the twin's prediction
- [ ] A calibration that finds the same camera pose every time (four on one day spread
  100 mm sideways)
- [ ] The object's hidden back with one camera

Release notes: [CHANGELOG.md](../CHANGELOG.md).