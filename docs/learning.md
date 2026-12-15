# Imitation learning


[← Documentation](README.md)

## Demonstrations

An episode folder `episode_<date>_<time>/` holds:

- `scene.avi`: the scene camera at 30 fps, MJPG (every frame compressed on its own);
- `frames.csv`: per video frame its capture time, the six measured angles and six forces
  (the state) and the last six targets sent to the hand (the action), in the hand's units
  (0 closed to 1000 open, forces in grams);
- `meta.json`: task, success or failed, the reason when the app ended the episode, frame
  count, duration, measured frame rate, camera and column names.

While an episode records, the hand link reads angles and forces every cycle (60 Hz) instead
of every third, so each camera frame gets a fresh state. The webcam that tracks your hand is
not saved.

`airux-inspire-teleop split <episode folder>` turns a recording that holds many grasps into one
episode per grasp. A grasp is at least two of the four fingers pressing with more than 150 g
for 0.5 s or longer (gaps under 0.5 s bridged); the cuts fall halfway between grasps. The
original moves to `split_originals/`, where the app and the export skip it. On an 8-minute
recording of a Red Bull can handed to the hand, this found 100 grasps of 2.6 to 8.6 s; each
part held exactly one grasp, the parts covered all 14 526 frames, and re-encoding the video
changed the frames by 1.25 / 255 on average.

`airux-inspire-teleop export` converts the successful episodes to a LeRobot dataset (format v3.0)
with the features `observation.images.scene` (video), `observation.state` (12 values) and
`action` (6 values). LeRobot needs numpy below 2.3, which has no Python 3.14 build, so the
export and the training are scripts in `inspire_teleop/learning/` that declare their own
environment (Python 3.13, `lerobot[training]==0.7.0`); `uv run` builds it on the first run
(several GB, PyTorch included) and both reuse it:

```bash
airux-inspire-teleop export                                   # successes only
airux-inspire-teleop export --task "hold red bull can"        # one task
airux-inspire-teleop export --include-failed --root ~/datasets/rh56_cans
```

The export reads episodes from the folder chosen in the app (`--demos` overrides it).
Without `--root` the dataset goes to LeRobot's cache under the `--repo-id` (default
`local/inspire_rh56_demos`). LeRobot timestamps frames as index / fps; the script warns when
an episode's measured frame rate is more than 10 % off. In a round trip with the simulated
hand (3 episodes of 89 frames, one failed), the export held the two successful episodes and
`LeRobotDataset` returned the recorded state and action exactly; the AV1-encoded images
differed from the recorded frames by 0.5 % on average.

## Training

The app's *Train* step runs two commands one after the other and reads their output for the
progress bar and the loss curve:

1. the export of the task's successful episodes to
   `~/.local/share/airux-inspire-dexterous-hand-teleop/datasets/<task>/` (rebuilt on every run, since
   LeRobot does not write into an existing dataset);
2. `lerobot-train` with an ACT policy on the GPU (`--policy.type=act --policy.device=cuda`),
   batch size 8, into `~/.local/share/airux-inspire-dexterous-hand-teleop/policies/<task>_<date>_<time>/`.
   The trained policy is in `checkpoints/last/pretrained_model`; LeRobot also keeps a
   checkpoint every 20 000 steps.

On this project's laptop (RTX 4070 laptop GPU, 8 GB), exporting 100 Red Bull episodes took
6.6 minutes, and ACT trained at about 7 steps per second with at most 3.2 GB of graphics
memory in use, so LeRobot's default of 100 000 steps takes about 4 hours. Closing the app or
pressing *Stop* ends the training; the checkpoints written so far stay. The same steps from
a terminal:

```bash
airux-inspire-teleop export --task "hold red bull can" --repo-id local/hold_red_bull_can \
    --root ~/.local/share/airux-inspire-dexterous-hand-teleop/datasets/hold_red_bull_can
airux-inspire-teleop train --dataset.repo_id=local/hold_red_bull_can \
    --dataset.root=$HOME/.local/share/airux-inspire-dexterous-hand-teleop/datasets/hold_red_bull_can \
    --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --output_dir=$HOME/.local/share/airux-inspire-dexterous-hand-teleop/policies/hold_red_bull_can
```

## Running a policy

*Run policy* starts `inspire_teleop/learning/run_policy.py` in the same LeRobot environment
and loads the policy on the graphics card. For every new scene camera frame the app sends
the image (RGB, as the export stored it) and the state (six measured angles and six forces)
over a pipe, and submits the six actions it gets back to the hand, clipped to 0–1000. The
hand opens at the start; teleoperation, the hand tests and recording are off while the
policy runs. A lost connection, a stopped scene camera or a policy that exits stops the run
and opens the hand when it still answers; the log shows the policy's last output.

ACT predicts 100 actions (3.3 s) from one frame. *Look again every* sets how many of them
run before the policy looks at the camera again (LeRobot's `n_action_steps`), 10 by
default, so the hand reacts to the object every third of a second instead of every 3.3 s.

Each try is appended to `evaluation.csv` in the training run's folder: time, model, result,
duration, the highest finger force in grams, *Look again every* and the gentle grip limit
(empty when off). The app shows the count and success rate for the chosen policy.

With the Red Bull policy (ACT, 100 000 steps), the simulated hand, and a recorded episode
played back as the scene camera, the policy was ready 2.5 s after *Run policy*, answered 29.7
frames per second, and took 9 ms per prediction (171 ms for the first). It closed the index
when the can came into view and opened it again about 2.5 s later, as in the recording.
This only shows that the chain works: a policy is tested by trying it on the hand.

