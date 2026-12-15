# Command line


[← Documentation](README.md)

```bash
airux-inspire-teleop ports                      # list serial ports, mark the CH340 adapter
airux-inspire-teleop check                      # read-only: id, angles, forces, temperatures, errors
airux-inspire-teleop wiggle                     # move each actuator in turn (slow, low force)
airux-inspire-teleop step --finger index        # step response: dead time, rise time -> CSV
airux-inspire-teleop force-zero                 # zero the force sensors (the hand moves ~15 s)
airux-inspire-teleop latency latency_*.csv      # analyze a latency recording saved by the app
airux-inspire-teleop calibrate                  # open hand, fist, then optional pinch, thumb in,
                                          # thumb out (S skips an optional pose)
airux-inspire-teleop run                        # teleoperate in a minimal keyboard-driven window
airux-inspire-teleop run --mock                 # same, with a simulated hand
airux-inspire-teleop run --log run.csv --record demo.mp4
airux-inspire-teleop split <episode folder>     # one episode per grasp, found from the forces
airux-inspire-teleop export --task "hold can"   # episodes -> LeRobot dataset (--help for options)
airux-inspire-teleop train --dataset.repo_id=... # arguments go to lerobot-train
```

The `run` window shows the predicted angles as blue ticks and lists the actuators that stay
behind them. Keys in the `run` window: `space` pause/resume (the hand holds its pose), `o` open hand,
`r` reset filter, `q`/`esc` quit (the hand opens on exit). If the tracked hand leaves the
image, the robot hand holds its last pose.

Per-actuator values always follow the hand's order:
`little, ring, middle, index, thumb_bend, thumb_rotate`.

## Digital twin

```bash
uv sync --extra sim                                   # adds MuJoCo
uv run --extra sim airux-inspire-teleop app                 # app with the 3D view
uv run --extra sim python scripts/view_twin.py        # replay a teleop recording in the viewer
```

With MuJoCo installed, the app shows the hand model next to the camera, posed from the
measured angles: the real hand's when connected to hardware, the twin's with *Simulated
hand*. Drag to rotate, scroll to zoom. *Simulated hand* (and `run --mock`) then runs the twin
instead of the constant-rate simulator, so fingers start after their dead time, move at the
fitted speeds and the thumb stops on closed fingers.

![The app with the 3D twin next to the camera](docs/images/app_twin.png)

![MuJoCo twin: open hand, pinch and fist](docs/images/twin.png)

`DigitalTwin` takes the same commands as the hand (angles 0–1000 and a speed) and reports
angles in the same units. Model, fit and the sim-vs-real comparison: [docs/twin.md](docs/twin.md).

