# Architecture


[← Documentation](README.md)

## How it works

```mermaid
flowchart LR
    cam[Webcam thread<br/>newest frame only] --> mp[MediaPipe<br/>HandLandmarker]
    mp -->|21 x 3D world landmarks| ret[Retargeting<br/>joint-angle features]
    ret --> cal[Per-user calibration<br/>open / fist / optional pinch]
    cal --> f[One Euro filter]
    f --> link[HandLink thread<br/>fixed rate, deadband]
    link -->|Modbus RTU 115200 baud| hand[Inspire RH56]
    hand -->|measured angles, forces| link
```

**Retargeting.** Each actuator gets one geometric feature from the 3D world landmarks:

| Actuator | Feature |
|---|---|
| little, ring, middle, index | MCP flexion (sideways spread removed) + PIP flexion; DIP is mechanically coupled on the hand |
| thumb bend | thumb MCP bend + IP bend |
| thumb rotate | signed in-plane swing (outward ↔ toward palm); optional thumb_out / thumb_in calibration |

Calibration maps each finger linearly from open (1000) to fist (0). The recorded pinch adds a
third point, so your OK gesture maps to the same pose the pinch assist uses.

**Pinch assist.** When thumb and index tips touch (held for 3 frames), the hand runs a fixed
grasp sequence: thumb to bend 540 / rotate 104 while the index stays at 500 or more, then —
once the measured thumb has been within ±25 of that pose for 3 frames — the index closes to
460. The thumb command stays 540 / 104 for the whole pinch (the real thumb settles at about
546 / 94). Only if the hand stops reporting its angles does the index close after 1.5 s
anyway. Releasing the pinch returns to webcam tracking. Toggle it under *Teleoperate*.

Touch is measured in the camera image: the thumb-tip to index-tip distance relative to the
hand's size in the image must drop below 0.20 to start a pinch and rise above 0.30 to end it,
and the index must not be curled into the palm (so a fist does not count). MediaPipe's 3D
landmarks were tried first, but touching tips read anywhere from 0.3 to 0.8 palm lengths
depending on how the hand was turned. On a labelled 40 s recording (20 s pinching while turning
the hand, 20 s other hand shapes) the image measure holds the pinch 97% of the time with 0.3%
false pinches; the 3D one recognised 4%. Record your own with `scripts/pinch_probe.py`.

**Grasp detection and gentle grip.** The fingertip force sensors are read with the angles.
After zeroing (the hand's own routine, part of *Test the hand*), a finger counts as touching
from 150 g and lets go below 100 g; the hand holds an object when thumb bend and at least one
finger touch. Closing on nothing read at most 76 g, holding a deodorant bottle 296 g or more.
With *Gentle grip* on, a finger whose force reaches the limit you set stops closing until
your hand opens past that point. The sensors cannot tell light from heavy objects, so the
limit is yours to choose.

**Predicted versus measured.** The hand link feeds every command it writes into a shadow
hand (`shadow.py`) that predicts where each actuator should be: the MuJoCo twin when the
`sim` extra is installed, otherwise the fitted actuator model alone (which does not know that
the thumb stops on the index). An actuator that stays more than 150 units further from its
target than the prediction, for at least 0.3 s, is reported as behind the prediction. It
clears once the gap drops below 75 units. On the recordings in `docs/data` the twin flags
nothing during 20 s of free teleoperation except a single thumb-bend reading, and flags all
four fingers holding a deodorant bottle, 1.3 s after the closing command at speed 300
([details](docs/twin.md#predicted-versus-measured-in-the-app)). The shadow starts from the
measured pose each time teleoperation starts; hardware routines do not go through it.

**Driver.** Each response is read by its exact expected length and its CRC is verified, so a
request takes as long as the serial transfer and the hand's reply, not a fixed delay. The
hand link runs on its own thread at a fixed rate: vision never blocks on serial I/O, and the
hand always receives the newest target.

**Session.** `TeleopSession` owns the camera, tracker, filter and hand link on a worker
thread. The Qt app and the command-line window are thin front ends over it.

## Measurements

Inspire RH56 over a CH340 RS485 adapter at 115200 baud, 200 requests each:

| Request | Median | p95 |
|---|---|---|
| Read 6 measured angles | 4.55 ms | 4.65 ms |
| Write 6 target angles | 4.92 ms | 4.99 ms |

Also measured on the hand: actuator dead time and rise time
([step response](docs/hardware.md#step-response)), camera-to-motion latency
([215 ms median at 30 fps](docs/hardware.md#camera-to-motion-latency)) and the force sensors
([force sensors](docs/hardware.md#force-sensors)). Details and method in
[docs/hardware.md](docs/hardware.md#measurements).

