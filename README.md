# GO2B: 12-DoF Bipedal Robot

![GO2B walking](assets/walk_hero.gif)

GO2B is a 12-DoF biped robot we built at TOBB ETÜ. This repo has the simulation and the walking controllers, in Python with [MuJoCo](https://mujoco.org/).

**Everything here is simulation.** The robot was built, but the controllers in this repo have not been tested on the real robot yet. No physical test results are included.

| Walking (ZMP preview + IK) | 15 N side push, DCM on | Rough terrain |
| :---: | :---: | :---: |
| ![Walking](assets/ik_walk.gif) | ![Push recovery](assets/ik_push.gif) | ![Rough terrain](assets/rough_terrain_walk.gif) |
| Square route, torque control (WBC) | 10 N push, WBC | 180° turn, WBC |
| ![Square route](assets/wbc_square.gif) | ![WBC push](assets/wbc_push.gif) | ![Spin](assets/wbc_spin.gif) |

And two runs where it falls:

| 15 N side push, DCM off | Rough terrain `--rough 2.0` |
| :---: | :---: |
| ![Fall without DCM](assets/fall_no_dcm.gif) | ![Fall on rough terrain](assets/fall_rough2.gif) |

## Run

Python 3.10+ (tested on 3.13 with MuJoCo 4.1).

```bash
git clone https://github.com/giraycevher/12dof-biped.git
cd 12dof-biped
pip install -r requirements.txt
python main_walk.py
```

`main_walk.py` opens the viewer and the robot squats and walks 20 steps. Other things to try:

```bash
python main_walk.py --push 15 --push-axis lat     # side push at t = 6 s
python main_walk.py --push 15 --no-dcm            # same push, no foot correction -> falls
python main_wbc.py --route square                 # torque control; also turn, spin, side
python main_walk_terrain.py --rough 1.0           # rough ground
python run_tests.py                               # all scenarios, headless, writes results/scenarios.md
python -m pytest                                  # unit tests
```

All scripts take `--headless`, `--record out.mp4` and `--help`. Settings are in `params.py`. On Linux without a display use `MUJOCO_GL=egl`.

## Files

| file | what |
| --- | --- |
| `robot_walk.xml` | MuJoCo model, loads the 69 STL parts in `assets/meshes/` (1.42 kg) |
| `main_walk.py` | walking with ZMP preview control + IK + DCM |
| `main_wbc.py` | walking with whole body torque control |
| `main_walk_terrain.py` | walking on rough ground |
| `params.py` | all gains and limits |
| `kinematic.py` | leg IK / FK |
| `preview_control.py` | ZMP preview control (LQR gains from DARE) |
| `dcm.py` | capture point foot correction |
| `step_planner.py`, `footstep_planner.py` | footsteps, swing foot path, ZMP reference |
| `wbc.py`, `qp_solver.py` | whole body QP and its solver |
| `rough_gait.py`, `terrain.py` | terrain gait and heightfield |
| `mujoco_robot.py`, `logger.py` | MuJoCo wrapper, logging and plots |
| `run_tests.py` | runs all scenarios and makes the results table |

## How it works

Short version: the robot is a linear inverted pendulum, $\ddot x = \omega^2(x - p)$ with $\omega = \sqrt{g/z_c}$. Preview control plans the CoM so the ZMP $p$ follows the footsteps (its gains are an LQR solved once with the Riccati equation). When the robot is pushed, the capture point $\xi = x + \dot x/\omega$ moves, and DCM shifts the next footstep toward it. IK turns the CoM and foot targets into joint angles. The WBC version solves a QP every 1 ms for accelerations and contact forces and sends torques.

The derivations, the gain values and a worked push example are in [docs/architecture.md](docs/architecture.md).

## Results

### Unit tests

64 tests (IK vs FK, preview control, QP solver against scipy, footstep planner, terrain, short WBC runs). Full output: [results/pytest_output.txt](results/pytest_output.txt).

```
============================= 64 passed in 38.07s ==============================
```

### Scenarios

`python run_tests.py` runs these headless. Pushes are 0.1 s long at t = 6 s. "Note" is empty where I didn't have a clear expectation.

| script | args | result | sim time [s] | distance [m] | note |
| --- | --- | --- | --- | --- | --- |
| `main_walk.py` | `-` | WALKED | 14.00 | +0.722 | as expected |
| `main_walk.py` | `--push 5 --push-axis lat` | WALKED | 14.00 | +0.718 | as expected |
| `main_walk.py` | `--push 10 --push-axis lat` | WALKED | 14.00 | +0.683 |  |
| `main_walk.py` | `--push 15 --push-axis lat` | WALKED | 14.00 | +0.615 |  |
| `main_walk.py` | `--push 20 --push-axis lat` | FELL | 6.46 | +0.280 | as expected |
| `main_walk.py` | `--push 15 --push-axis lat --no-dcm` | FELL | 6.66 | +0.203 | as expected |
| `main_walk.py` | `--push 10 --push-axis fwd` | FELL | 6.37 | +0.562 |  |
| `main_wbc.py` | `-` | WALKED | 14.00 | +0.801 | as expected |
| `main_wbc.py` | `--stand` | WALKED | 14.00 | +0.001 | as expected |
| `main_wbc.py` | `--route turn` | WALKED | 14.00 | +0.286 | as expected |
| `main_wbc.py` | `--route spin` | WALKED | 14.00 | +0.001 | as expected |
| `main_wbc.py` | `--route square` | WALKED | 24.74 | +0.001 | as expected |
| `main_wbc.py` | `--route side` | WALKED | 14.00 | +0.001 | as expected |
| `main_wbc.py` | `--push 5 --push-axis lat` | WALKED | 14.00 | +0.801 | as expected |
| `main_wbc.py` | `--push 15 --push-axis lat` | FELL | 6.66 | +0.580 | as expected |
| `main_walk_terrain.py` | `--rough 0.6` | WALKED | 25.40 | +0.679 | as expected |
| `main_walk_terrain.py` | `--rough 1.0` | WALKED | 25.40 | +0.624 | as expected |
| `main_walk_terrain.py` | `--rough 1.0 --seed 7` | WALKED | 25.40 | +0.679 | as expected |
| `main_walk_terrain.py` | `--rough 1.0 --blind` | WALKED | 25.40 | +0.592 | as expected |
| `main_walk_terrain.py` | `--rough 1.5` | WALKED | 25.40 | +0.577 |  |
| `main_walk_terrain.py` | `--rough 2.0` | FELL | 17.34 | +0.642 | as expected |

So: flat walking, all WBC routes and terrain up to `--rough 1.5` work. It falls at 20 N side push, at 15 N without DCM, at a 10 N forward push and on `--rough 2.0`.

The robot is light, so a 10 N push for 0.1 s already changes its speed by 0.7 m/s and moves the capture point about 10 cm, while the foot correction is limited to 4.5 cm sideways (see the example in [docs/architecture.md](docs/architecture.md#4-dcm-push-recovery)). The result also depends on when in the step the push comes. Earlier I swept 5 push moments per force:

![Push benchmark](assets/push_benchmark.png)

### Plots

| 15 N side push, DCM on (walks) | 15 N side push, DCM off (falls) |
| :---: | :---: |
| ![15 N push, DCM](assets/result2.png) | ![15 N push, no DCM](results/fall_no_dcm_plot.png) |

### Whole-body control (`main_wbc.py`)

| Test | Result | CoM error (RMS / max) | Peak torque |
| --- | --- | --- | --- |
| Standing 6 s | stayed up | 0.5 / 1.1 mm | 2% |
| 20 × 4 cm steps | walked 0.80 m | 3.9 / 5.8 mm | 30% |
| 20 × 6 cm steps | walked 1.20 m | 4.5 / 6.8 mm | 30% |
| 90° turn | heading error 0.0° | 3.7 / 5.9 mm | 30% |
| 180° turn on the spot | heading error 0.2° | 3.3 / 5.8 mm | 30% |
| Square route | back within 3 mm of the start | 3.9 / 5.8 mm | 31% |
| Sideways and back | back within 2 mm | 3.4 / 6.9 mm | 35% |

### Rough terrain (`main_walk_terrain.py`)

24 steps of 3 cm, 0.9 s per step. For this I added terrain-aware swing, foot orientation that follows the slope and an ankle balance loop.

| Terrain | Result |
| --- | --- |
| Flat, `--rough 0.3`, `--rough 0.6` | walked 0.68 m |
| `--rough 1.0`, 6 terrains | 6 / 6 walked |
| `--rough 1.5`, 3 terrains | 2 / 3 walked |
| `--rough 2.0` | fell |
| `--rough 1.0 --blind` (no height map) | walked 0.59 m |

![Rough-terrain result](assets/rough_terrain_result.png)

![Rough terrain fall](results/rough2_fall_plot.png)

## Limitations

- Only simulation. No test on the real robot yet; servo backlash, delay and sensor noise are not modeled.
- `main_walk.py` uses MuJoCo position actuators, not a model of the real servos.
- The terrain controller gets the ground height from the simulator.
- Side pushes above ~15 N, forward pushes of 10 N and `--rough 2.0` make it fall. There is no step timing adaptation.

Next: step timing, actuator model, running the controller on the Teensy, then tests on the real robot.

## Hardware

| | |
| --- | --- |
| Processor | Teensy 4.1 (500 Hz loop) |
| Actuators | ST series serial bus servos (ST 3025) |
| Sensors | MPU6050 IMU, FSR pads under the feet |

`robot_walk.xml` loads the robot from the meshes in `assets/meshes/` (69 parts, 1.42 kg).

![CAD model](assets/model_views.png)

## Paper

Ecevit, O., Eser, G. C., Lotfi, B., Ünver, H. Ö. (2026). "Development of Model Predictive Controlled 12-DoF Bipedal Robot." In *Proceedings of the 21st International Conference on Machine Design and Production (UMTIK 2026)*, pp. 216–235, Istanbul, Türkiye. [Proceedings PDF](https://2026.umtik.com/files/Proceedings/UMTIK_2026_Proceedings.pdf)

## My part

I did most of the software and control work:

- the Python/MuJoCo simulation
- ZMP preview control and the online LQR stabilizer
- DCM-based foot placement for push recovery
- analytical inverse kinematics of the 6-DoF legs
- embedded software on the real robot, IMU and foot contact sensors
- the experiments, figures and writing the paper

The paper was done together with all the authors listed above.

## Citation

```bibtex
@inproceedings{2026go2b,
  title     = {Development of Model Predictive Controlled 12-DoF Bipedal Robot},
  author    = {Ecevit, Ozan and Eser, Giray Cevher and Lotfi, Bahram and {\"U}nver, Hakk{\i} {\"O}zg{\"u}r},
  booktitle = {Proceedings of the 21st International Conference on Machine Design and Production (UMTIK 2026)},
  pages     = {216--235},
  year      = {2026},
  publisher = {Middle East Technical University},
  address   = {Istanbul, T{\"u}rkiye},
  url       = {https://2026.umtik.com/files/Proceedings/UMTIK_2026_Proceedings.pdf}
}
```

## License

[MIT](LICENSE)
