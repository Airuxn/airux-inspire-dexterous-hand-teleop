# Desktop app


[← Documentation](README.md)

```bash
uv run airux-inspire-teleop app
```


The sidebar walks through steps 1–5. Below them, *Imitation Learning* opens steps 6–8,
*Reinforcement Learning* steps 9–10 and *Model-based grasp planning* steps 11–13, each in a
window of its own:

1. **Connect the hand.** The CH340 adapter is preselected; tick *Simulated hand* to try
   everything without hardware. With the `sim` extra installed, the simulated hand is the
   MuJoCo digital twin and a 3D view of the hand appears next to the camera (see
   [Digital twin](cli.md#digital-twin)). If the USB cable or the power drops, the hand holds its
   pose and the app shows *Connection lost*; connect again once it is back.
2. **Cameras.** The tracking camera starts automatically and shows which hand is tracked.
   The scene camera, a second camera aimed at the robot hand, is started here for imitation
   and reinforcement learning. The app remembers both by name, so a reboot that renumbers
   them changes nothing.
3. **Test the hand.** One button: clears error flags, moves each finger in turn (slow, low
   force), then zeroes the force sensors (the hand moves by itself for about 15 s) and reports
   the error flags. Tick *Advanced* to measure the step response.
4. **Calibrate.** One button starts a guided flow through five poses: open hand, fist, thumb
   out, thumb in and pinch (the last three can be skipped). Instructions appear above the camera
   view; each step gives you 5 s to read (or press *I'm ready*), then records by itself after a
   3 s countdown with your hand in view. A fist or thumb-in pose that barely differs from its
   counterpart is flagged right away with *Redo* or *Keep anyway*; kept actuators retain their
   previous calibration instead of amplifying tracking noise. The result is saved at the end to
   `~/.config/airux-inspire-dexterous-hand-teleop/calibration.json`.

   ![Calibration step 2 of 5: instructions above the camera view](docs/images/calibration.png)
5. **Teleoperate.** Start/pause, open the hand, adjust speed, grip force and smoothing. Each
   teleoperation session is logged to its own CSV in `~/.config/airux-inspire-dexterous-hand-teleop/logs/`
   (`teleop_<date>_<time>.csv`, about 0.3 MB per minute of motion); the app log names the
   file, and unticking *Log each teleoperation session to CSV* turns it off. Below the pinch status the app shows which fingers touch something
   and whether the hand holds an object; contact forces turn green in the bars. *Gentle grip*
   stops each finger once its force reaches the limit you set (low for a plastic cup, high
   for heavy objects), even when you make a full fist. Blue ticks next to each bar show where
   the twin predicts the actuator should be by now; when one stays behind that, its bar turns
   red and the status line names it ([predicted versus measured](architecture.md#predicted-versus-measured)).
6. **Record demonstrations** (steps 6–8 are imitation learning: the hand learns to copy
   you). With the scene camera running (step 2; aimed at the robot hand and the object, not
   at you), describe the task (for example *pick up the Red Bull can*) and press *Start episode* while teleoperating. Perform the task, then press *Save:
   success*, *Save: failed* or *Discard*. Each episode is a folder in
   `~/.local/share/airux-inspire-dexterous-hand-teleop/demos/` (`$XDG_DATA_HOME` when set); *Folder…* picks
   another one, for example on a disk that is backed up, and the app remembers it (see
   [Demonstrations](learning.md#demonstrations)). If the
   hand disconnects or the scene camera stops, the episode is saved as failed with the
   reason in its metadata. Record one grasp per episode; a long recording with many grasps
   can be split afterwards with `airux-inspire-teleop split`.
7. **Train a policy.** Pick a task (the list shows its successful episodes) and the number of
   steps, then press *Train*. The app exports those episodes to a LeRobot dataset and trains
   an ACT policy on the graphics card, with a progress bar, the loss curve and *Stop*. The
   app log names the folder of the trained policy (see [Training](learning.md#training)).
8. **Run a policy.** With the hand connected and the scene camera running, pick a trained
   policy and press *Run policy*: the policy drives the hand from the scene camera, the
   webcam that tracks you does nothing. Set the scene up as in the recordings, turn on
   *Gentle grip* (step 5) to limit the force, and hand the object over as you did then.
   After each try press *Try: success* or *Try: failed*; the app counts the success rate.
   *Stop policy* opens the hand (see [Running a policy](learning.md#running-a-policy)).
9. **Train in simulation** (reinforcement learning: the hand learns by trial and error in
   the MuJoCo twin, without demonstrations). Set the number of steps and press *Train in
   simulation*: the can handover trains on the graphics card in thousands of twins at once,
   with the computer kept awake, and the app shows each test on new handovers as a curve.
   *Watch in the twin* plays a run in the MuJoCo viewer. With *For the real hand* ticked
   (the default) the policy sees only what the hand measures plus when the scene camera saw
   the object in the palm, and is saved as `best.npz` for step 10; otherwise it also uses
   where the can is, which only the simulation knows (see
   [Training on the GPU](twin.md#training-on-the-gpu)).
10. **Run a policy.** Fix the scene camera so it films the palm from the front, pick a
    policy from step 9 or the scripted pinch, and press *Run policy*. The hand opens to
    the ready pose and the camera pictures the empty palm; lay the object in the palm and
    once it lies still, the hand grasps: thumb and index first, the other fingers after the
    pinch. *Try: success* or *Try: failed* records the result in `hand_trials.csv` next to
    the run and opens the hand for the next try. Every try is filmed with the camera's
    readings per frame under `hand_tries/`.
    Measured on the physical hand with `grasp_20261212_125402` / `best.npz` (2026-12-14):
    12 of 12 tries marked success on the Red Bull can (median try 7.3 s, peak finger force
    657–1244 g, Gentle grip off); with an orange can and a red can in two later sessions,
    26 of 26 ([twin.md](twin.md#running-on-the-hand)). Results:
    `~/.local/share/airux-inspire-dexterous-hand-teleop/rl/grasp_20261212_125402/hand_trials.csv`.
11. **Depth camera** (model-based grasp planning: nothing is learned; the twin tries grips
    on the shape the camera measures). Needs an Intel RealSense (tested: D435i on USB 3)
    and `uv sync --extra sim --extra camera`. *Start depth camera* shows its colour image;
    orange is what it finds in front of the open hand.
12. **Calibrate the camera to the hand.** With nothing in front of the hand, *Calibrate*
    moves it slowly through four poses and fits the twin to the depth images: no marker.
    The log gives where the camera sits and how well the twin fits; green dots show the
    fitted twin on the image. *Retake reference only* retakes the image of the hand alone.
13. **Grip what you hand over.** *Start watching*, then hold an object in front of the open
    hand for half a second. Something thin (up to 8 mm) where the thumb
    and index tips meet is pinched tip to tip at once; anything else is measured and the
    twin tries grips on it until one holds, which the hand then runs (*Grip automatically
    once planned*, or *Grip now*); little, ring and middle close only where the camera
    sees the object. The hand holds for 3 seconds, then opens on its own; *Open hand* lets
    go sooner. The next object is taken once the space in front of the hand is empty; when
    nothing was gripped it tries again once the object is in view for another half second.
    Details: [planning.md](planning.md#on-the-real-hand-app-steps-1113).

