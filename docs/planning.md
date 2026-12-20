# Model-based grasp planning

The hand grips an object it has not been taught: a depth camera measures the object's shape
and where it sits in front of the palm; the planner tries grips on exactly that shape in the
MuJoCo twin and sends the one that held to the hand. Nothing is learned per object. Code:
`inspire_teleop/planning/`, app: steps 11–13 behind the **Model-based grasp planning** button,
benchmark: `scripts/evaluate_planner.py`, viewer: `scripts/show_plan.py`.

Status: works in simulation, including from simulated depth images. On the real hand the
camera reads, calibrates and finds objects (below); grips on real objects are not measured yet.

## Pipeline

1. **Measure** (`perception.py`, on the hand `live.py`). Depth pixels nearer than an image of
   the open hand alone are the object's; in the hand's frame (palm facing +x, its surface at
   x ≈ 11 mm, fingers up along +z, thumb on the +y side) their convex hull, split into 2–3
   convex parts when the object is concave, is the shape: any rigid shape, not a list of
   primitives.
2. **Plan** (`plan`). The measured shape goes into the twin in front of the open hand and
   every candidate grip runs on it.
3. **Grip** (`live.grip_on_hand`). The chosen grip runs on the hand with the twin's timing;
   its force sensors report the hold. Something thin at the tips' meeting point skips the
   plan and is pinched tip to tip ([the tip pinch](#on-the-real-hand-app-steps-1113)).

## Handing the object over

The hand waits fully open: it cannot know the object before it is there. The object comes to
it only in poses an arm could have produced (`present.py`):

- the open hand does not touch the object, nor anywhere on a straight path up to 100 mm out
  from it (`approach`: straight at the palm first, then from in front and below, above,
  either side, or straight up from below);
- when, from open, the thumb turns and thumb and index close on it (the holder still
  holding), both read contact (above 150 g, the app's threshold in `grasp.py`).

`sample_handover` draws random shapes and poses until one passes. Of 20 handovers per shape
(seed 7), cylinders passed 54 % of the draws, boxes 51 %, random meshes 44 %, spheres 43 %.

![Nine handovers the hand can grip](images/planning-handovers.png)

`scripts/show_plan.py` plays the handover: the holder carries the object in along that path
for 0.8 s, then the grip starts from the open hand. With `--viewer --count N` one MuJoCo
window plays N random objects in turn (cylinder, sphere, box, mesh), `--camera` plans on what
the simulated cameras see:

    uv run --extra sim python scripts/show_plan.py --random 1 --count 20 --camera --viewer

## Grips

The thumb turns in only as far as opposite the index finger, so every grip holds the object
between thumb and index; little, ring and middle only add grip. A grip is:

- where the thumb turns to (`thumb_rotate` 0, 36, 120, 200, 300 or 400),
- which of little, ring and middle close as well (any of the 8 subsets),
- with at least one of them: all at once, or thumb and index first and the others once
  both read contact (as in the RL task's scripted grip).

That is 90 candidates (`candidates()`). Each closing finger is sent to fully closed and is
stopped by the twin's fitted force limit (fitted at the hand's force setting 500, which the
real grip uses) where it meets the object, like the real actuators.

## How a grip is tried

`run_grip` runs the sequence the hand does, commanded 30 times a second at speed 1000:

| time | what happens |
|---|---|
| 0 s | the object is held in front of the open hand (the twin's holder); if the open hand touches it, it does not fit |
| 0–0.7 s | the thumb turns to the grip's rotation, the fingers stay open (1000 → 0 took 0.62 s in the twin) |
| 0.7–1.5 s | the grip's fingers close |
| 1.5 s | the holder lets go |
| 1.9 s | the object is pushed along ±x, ±y, ±z in turn: its weight plus 0.2 N, 0.15 s each |

Turning first and then closing held more than both at once: 14 against 6 of 18 handovers.

The object counts as held when, after all six pushes, thumb and index still read contact,
it has moved less than 10 mm and turned less than 10° since the holder let go (for a
cylinder only its axis counts, for a sphere no turn).

The object's friction against the finger rubber takes effect through `priority=1` on its
geoms: without it MuJoCo uses the larger of the two coefficients, the rubber's 1.0.

## Choosing a grip

1. If the measured object touches the open hand, the measurement is off (it was handed over
   without touching): it moves to the nearest point, in any direction, on a 2 mm grid up to
   10 mm away, where the open hand is clear, and failing that straight out of the palm up to
   30 mm (a big object held against the real fingers measured 15 mm into the open twin's).
   Otherwise it does not fit.
2. Every candidate runs once on the measurement, at the middle of the friction range (0.75;
   a camera does not measure friction).
3. The 12 that held, the firmest first, run again on 3 perturbed copies: position
   (σ 3 mm per axis), size (σ 2 mm; a mesh scales per axis), friction (0.5–1.0), force limit
   (0.7–1.3 × fitted) and, from a camera, mass (0.5–2 × the assumed one).
4. The grip that held most often wins, then the one that moved the object least, then the
   lowest grip force. Below 75 % held the plan is refused; `Plan.attempt` is then the grip
   that held most often, which the app sends anyway (the object is in the hand already).

With 5 copies instead of 3 one camera's best try held 25 of the benchmark's 60 objects
instead of 27 and planned a second longer. Planning takes a median 3.8 s per object on an
i9-13900H (a forkserver process pool of 12 workers; forking after the cameras' OpenGL
context crashed the workers). The simulation is the cost: one grip run takes 0.12–0.3 s on
a core, and past 4 processes this laptop ran 33–40 runs a second however many it had. Grips
that turn the thumb alike share one simulated handover and turn (`run_grips`, a quarter
less work, identical outcomes on 1080 runs).

**First grip that holds** (`Search(wave, max_waves)`, what the app uses): grips go in the
order they held handed-over objects (`grip_order.json`, from `scripts/rank_grips.py` on 60
handovers of another seed), `wave` at a time, on the measurement only, and the first that
held is sent. With 12 at a time and at most 36 grips, planning took 0.4–0.8 s when a grip
held and about 1 s when none did (8 handovers seen by one camera where the real one is).
It no longer checks the copies, so a grip that holds only on the exact measurement is sent
too; how many more grips that loses on the benchmark is not measured yet.

## Measuring with depth cameras

`perception.capture` renders the twin's depth cameras with the object and once more
without it; `measure` thins the changed pixels' points to one per 3 mm voxel, drops points
with fewer than 3 neighbours within 6 mm (a pixel on the silhouette, half object and half
background, landed 85 mm off a 77 mm ball), and builds the hull. The hull closes the side
no camera sees; mirroring the points through their silhouette instead overshot by 24 mm.

Concave objects: the largest distance from a hull face that a camera sees to the nearest
point. On random handovers convex shapes (58) came out at 2.2–7.5 mm, Ls and Ts of two blocks
(10) at 9.8–22.5 mm; above 8.5 mm the points are split by k-means into 2 parts, or 3 when a
third cuts the hulls' volume by another 8 % of the single hull's.

Mass is not visible: volume × 500 kg/m³ (5–100 g), and the copies vary it 0.5–2 ×.

![Real shapes and what two simulated cameras measured](images/planning-perception.png)

Accuracy, per side of the shape along the hand's axes (16 handovers, mean / worst, mm):

| side | two cameras (above, either side) | one camera where the real one is |
|---|---:|---:|
| +x away from the palm | 0.8 / 1.7 | 1.4 / 2.2 |
| +y thumb side | 0.5 / 1.4 | 0.5 / 1.1 |
| +z up | 1.2 / 3.9 | 1.7 / 6.6 |
| −x facing the palm | 2.9 / 11.6 | **9.3 / 22.8** |
| −y little-finger side | 0.7 / 2.0 | 0.7 / 2.0 |
| −z down | 0.9 / 3.1 | 0.4 / 0.8 |

One camera looking at the palm does not see the object's back: the hull ends at its front.

## On the real hand (app, steps 11–13)

**11 Depth camera.** An Intel RealSense (tested: D435i on USB 3; `uv sync --extra sim --extra
camera`): depth at 848 × 480, and
the colour sensor's own image at 1280 × 720 (`realsense.py`). Orange in the image: what is in
front of the open hand, put there with the camera's depth-to-colour transform. Warping the
colour onto the depth image instead showed the fingers twice (beside a finger the depth
sensors see the wall, the colour sensor 15 mm away sees the finger) and black wherever
depth was missing.

**12 Calibrate.** No marker: the hand moves slowly (speed and force 300) through four poses —
open, fingers half bent, thumb turned in, fingers staggered — and the twin at the angles
the hand reports is fitted to each depth image together (`handeye.calibrate_poses`,
point-to-plane ICP from 15 guesses around a camera facing the palm). Points more than 2.5 ×
the median distance from the twin (at least 4 mm) are left out: on the first calibration a
quarter of the points were the table and the mount, 38 mm from the twin, and keeping a fixed
share of them let one open-hand image settle on poses 45 mm apart. With four poses any subset
puts a point in front of the palm within 0.3–3.5 mm of where all four do; the twin sits on
the camera's points to 1.8 mm. The open image is the reference of the hand alone. Saved in
`~/.config/airux-inspire-dexterous-hand-teleop/grasp_planning/`.

![The calibrated twin (green) on the camera's images of the four poses](images/planning-calibration.png)

**13 Grip what you hand over.** While watching, pixels 8 mm nearer than the reference, in a
box in front of the palm and more than 6 mm from the twin hand's surface, are the object (no
object: 0–1 points per frame on the real camera). The hand's surface is looked up in a 1 mm
voxel grid built once (6 ms a frame against 117 ms for the nearest twin point per pixel).
Once at least 150 points are seen in every frame for 0.5 s, it is measured, planned (first grip
that holds) and gripped; the log gives the measuring and planning times, and how many points
were at the pinch spot and how thick it was there (the points are saved as
`last_object.npy`). The status line counts the points seen and how long they have stayed
put. The twin view shows the points live and the measured shape.

Of the planned grip, little, ring and middle close only where the camera sees the object
in their way (`live.fingers_in_reach`): at least 30 of its points within 15 mm of where that
finger passes while closing in the twin. The twin's own contacts did not tell this: a
bottle held against the fingers had to move 18 mm out of the palm to fit, and there the
twin's ring finger closed in front of it. Thumb and index always close.

The hand holds for 3 seconds, then opens and watches again; the next object is taken once
the space is empty. When nothing is gripped (it does not fit, no grip held, or planning
failed) it plans again once the object has been still another 0.5 s. The person's fingers
count as the object: hold it from the side away from the camera.

**The tip pinch.** Something thin held where the thumb and index tips meet is pinched tip to
tip at once, without planning (`live.TipPinch`): the pinch assist's pose from teleoperation
(thumb bend 540 and turn 104 with the index open, then the index to 460), at which the twin's
thumb and index pads end 3 mm apart around `PINCH_SPOT` (62, 28, 191 mm). It is taken when at
least 20 of the object's points lie within 10 mm of the spot and, within 50 mm of it, the
points lie within 8 mm of a plane (`thickness_at_spot`: 5th to 95th percentile along the
direction they spread least in). Rendered from the real calibration with 2 mm depth noise,
sheets measured 2.5–6.4 mm, cans and bottles 25–45 mm in radius with their surface through
the spot 11–20 mm; those go to the planner, and the log says so. The planner never chose
this pinch for a sheet: in the twin the tips pressed a 1–3 mm sheet there with 170–1030 g,
but under the pushes it turned about them by 11–80°, past the 10° limit, and the planner's
own grips, which close thumb and index fully, held it in 2 of 10 placements.

**Calibrating again.** Four calibrations on one day, with nothing moved on purpose, agreed
on the camera's distance and height within 10 mm, but put it 48, 58, −41 and 5 mm towards
the thumb, each fitting to 1.8 mm. With the open hand nearly flat, the fit can leave out the
fingers that do not match and still fit the palm and mount; with a camera off sideways the
hand's own fingertips counted as an object. Check that the green twin lies on the real
fingers before watching, and calibrate again when it does not.

## Benchmark

`scripts/evaluate_planner.py` (seed 0): objects handed over by `sample_handover`, mass from
volume at 100–1200 kg/m³ (5–100 g), friction 0.5–1.0. The plan runs on the true object with a
friction and force limit it did not see. The fixed grip is the RL task's scripted can grip
(all fingers, thumb at 36, pinch first). "Best try" also sends `Plan.attempt` when the plan is
refused; "any grip" runs all 90 on the true object.

From the true shape, its pose off by σ 3 mm and size by σ 2 mm (`--objects 60`; cylinders,
spheres, boxes): fixed grip 19, planner 19, refused 33 (accepted 27, held 19).

From what the cameras see (`--camera --oracle --kinds mesh cylinder sphere box`):

| cameras | fixed grip | planner | refused | best try | any grip |
|---|---:|---:|---:|---:|---:|
| two, above either side | 22 | 17 | 39 | **32** | 47 |
| one, where the real one is (`--real-camera`) | 21 | 9 | 44 | **25** | 47 |

Of 60 objects (15 per shape). With two cameras the planner's accepted grips held 17 of 21,
with one 9 of 16. Cylinders stay weakest (best try 3 and 1 of 15; any grip 9 of 15).

## Next

- Grip real objects through steps 11–13 and compare with the twin's prediction.
- The back of the object from one camera: a second camera beside the hand, or bounding the
  hidden side with what the camera sees around the object.
- A calibration that lands on the same camera pose every time: score the fit on the depth
  image as well (a twin finger where the camera sees the wall behind it is wrong), and warn
  when a new calibration moves the camera more than 20 mm.
- Thin or soft objects (paper, a bag strap) are pinched by the rule above, not planned: the
  twin's objects are rigid, so it does not predict whether they hold.
