# Five Demos in MuJoCo

[简体中文](README.zh-CN.md) · [48-second video](media/demo.mp4) · [Read the policy](policy.py) · [Episode logs](results/)

A 4,796-byte Python policy picks up letter blocks, turns a cube face, inserts a marker, returns two earbuds to their case and recovers when blocks are pushed out of place. It uses geometry, feedback and contact physics. No training data, model weights or API keys are required.

[![Four simulated tasks: JEPA blocks, a cube turn, a marker and an earbud case](media/preview.jpg)](media/demo.mp4)

**Scope.** These are independently built simulations inspired by [RoboParty's INTACT-Zero demonstrations](https://roboparty.github.io/INTACT-Zero/). The model uses one or two Cartesian grippers, known object shapes, a fixed cup and case, and a cube with one movable layer. The default sensor supplies noisy object poses. The optional optical sensor requires calibrated RGB-D cameras, a transparent tabletop and color markers. We have no real-robot or markerless vision results.

## Run all five tasks

With Python 3.12, run these commands from the project root.

```bash
python -m pip install -r requirements.txt
python five_demos.py
python checks.py
```

The first run prints pass/fail and final errors. Try a new seed, view an episode on a desktop, or switch to the optical sensor.

```bash
python five_demos.py disturb --seed 42 --verbose
python five_demos.py cube --view
python five_demos.py --rgbd
```

The viewer replays the simulated motion after scoring and needs an OpenGL desktop. On macOS use `mjpython` for the viewer. Headless RGB-D rendering uses EGL on Linux. The recorded runs used Linux, Python 3.12.16, NumPy 2.3.5 and MuJoCo 4.2.0. Driver and solver differences may affect individual trials.

## What feedback changes

Push the first letter during approach, then push a placed letter again. On 24 layouts, feedback recovered **24/24**. Replaying the controls recorded on each undisturbed layout recovered **0/24** under the same timed pushes. The undisturbed controls completed **24/24**. Run `python checks.py --ablation` to repeat the [paired experiment](results/ablation.json).

## Held-out simulation results

Each cell reports successful episodes over attempts. The controller was frozen before the final evaluation. All three splits use different random seeds. The [earlier run](history/) informed development and is excluded from this table.

| Task | [Noisy pose](results/pose_test.json) | [RGB-D markers](results/vision.json) | [3× pose noise and bias](results/stress.json) |
| --- | ---: | ---: | ---: |
| Arrange JEPA blocks | 500/500 | 50/50 | 100/100 |
| Turn the top layer 90° | 500/500 | 50/50 | 98/100 |
| Rotate a horizontal marker upright and insert it | 500/500 | 50/50 | 100/100 |
| Seat both earbuds and close the lid | 500/500 | 50/50 | 100/100 |
| Recover from two pushes | 500/500 | 50/50 | 100/100 |

Two high-noise cube trials exceeded the 3° tolerance. Reproduce one with `python five_demos.py cube --seed 2187275887 --noise 3`. A failed trial returns exit code 1 after the report is written. A perfect sample is compatible with a lower success probability. For example, 50/50 gives a one-sided 95% exact binomial lower bound of 94.18% for a single task under independent sampling from the same distribution.

### Reproduce the batches

```bash
python five_demos.py --split test --runs 500 --jobs 6 --out repeat_pose.json
python five_demos.py --split vision --runs 50 --jobs 3 --out repeat_vision.json
python five_demos.py --split stress --runs 100 --jobs 6 --out repeat_stress.json
```

The default evaluation master seed is 641927. Use a different master seed for new experiments. To reproduce one episode, pass its seed directly without a split and add the corresponding sensor flags. The checked-in JSON reports include every trial, failure reason and SHA-256 of the script and policy.

## How the policy works

The policy reads a burst of observations, averages yaw on the circle, approaches a grasp feature and checks again before closing. It can lift, re-observe and retry. For example, if the gripper palm might hit the open case lid, the fingers slide the earbud away first. Cube rotation uses the relative angle between the two layers. The grippers transfer forces through contact and friction.

- [five_demos.py](five_demos.py) is the standalone executable. Its 36,132 bytes include the scene, sensing, servo interpolation, independent scoring and CLI. The policy budget counts just the UTF-8 source between the two policy markers, including comments and imports.
- [policy.py](policy.py) mirrors that section for reading. Edit the section in the main script and keep the mirror synchronized. [checks.py](checks.py) checks byte identity, the 5,000-byte limit, split isolation, no-action controls and the lid regression.
- [Evaluation protocol](docs/protocol.md) describes task tolerances, noise and the development history. [render_demo.py](render_demo.py) renders the example with FFmpeg, libx264, drawtext and Noto Sans CJK fonts. Set DEMO_FONT and DEMO_BOLD to override the font paths.

## Credits and license

Task inspiration comes from Junhan Sun and RoboParty. The approach follows Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) and [Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients). This independent, AI-assisted implementation uses no original robot footage, weights or demonstration trajectories. The preview and video were rendered from this repository's simulations.

[MIT](LICENSE)
