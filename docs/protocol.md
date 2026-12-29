# Evaluation protocol

Every trial settles for 0.48 s after the policy finishes. The evaluator reads the physical state independently of the sensor. Solver warnings, non-finite positions, insufficient wrist clearance and controller errors fail a trial.

| Task | Checks |
| --- | --- |
| Letters | All four centers lifted to ≥45 mm. Each final position within 4 mm horizontally and 1 mm vertically. Yaw error ≤4°, tilt ≤3°. |
| Cube | Both pairs of fingers contact the corresponding layers simultaneously while lifted. Turn 90° ±3°. Base drift ≤4 mm, yaw change ≤4°, tilt ≤3°. |
| Marker | Center lifted to ≥160 mm. Bottom end within 11 mm of cup center in the horizontal plane and 3 mm of the floor height. Tilt ≤8°. |
| Earbuds | Both centers lifted to ≥85 mm. Each stem in the correct slot with ≤3.6 mm lateral and ≤1.6 mm depth error. Tilt ≤8° and lid angle error ≤3°. |
| Disturbance | All letter criteria plus two observed displacements of ≥12 mm each within 182 ms of each push. |

Letter slots are shuffled, with random offsets and yaw. The target row moves. Other tasks randomize positions and selected orientations within bounded regions. The two earbuds start on opposite sides of the case. Scene generation also varies table friction and material density. The 52 ms pushes have random direction, magnitude and torque. One occurs 0.30–0.50 s into the trial, the other after release of a selected letter.

The pose sensor adds independent Gaussian noise (0.50 mm per axis, 0.009 rad yaw) and a persistent per-object bias (0.12 mm, 0.002 rad). The stress split triples both standard deviations. The policy averages six measurements, or twelve for the cube and earbuds. The optical split uses color and depth from two calibrated orthographic views instead. Frames may be reused for up to 24 ms. Missing markers raise an error.

The policy receives object labels, task identity and measurements, with access to a Cartesian setpoint interface. Evaluation uses the same scene generator on fresh seeds. Results do not establish generalization to arbitrary geometries, uncalibrated cameras, continuous interference or full arms.

## Development history

The first batch used master seed 20261229. Inspect the [first implementation](../history/first.py) and [logs](../history/). On seed 376298603 the gripper palm contacted the case lid. The revised controller moves a nearby earbud outwards before picking it up. It also averages more readings for the two precision tasks and opens the fingers in stages after turning the cube. The final evaluation used fresh seeds under master seed 641927. The two sets retain the same scoring rules. Replay the regression with these commands from the root.

```bash
python history/first.py pods --seed 376298603 --verbose
python five_demos.py pods --seed 376298603 --verbose
```
