# GO2B: 12-DoF Bipedal Robot

GO2B is a 12-DoF biped robot we built at TOBB ETÜ. This repo has the simulation and the walking controllers, in Python with [MuJoCo](https://mujoco.org/).

**Everything here is simulation.** The robot was built, but the controllers in this repo have not been tested on the real robot yet. No physical test results are included.

| Walking (ZMP preview + IK) | 15 N side push, DCM on |
| :---: | :---: |
| ![Walking](assets/ik_walk.gif) | ![Push recovery](assets/ik_push.gif) |
| Square route, torque control (WBC) | 180° turn, WBC |
| ![Square route](assets/wbc_square.gif) | ![Spin](assets/wbc_spin.gif) |

## Run

```bash
git clone https://github.com/giraycevher/12dof-biped.git
cd 12dof-biped
pip install -r requirements.txt
python main_walk.py
```

```bash
python main_walk.py --push 15 --push-axis lat     # side push at t = 6 s
python main_walk.py --push 15 --no-dcm            # same push, no foot correction
python main_walk.py --headless --record walk.mp4
python main_wbc.py --route square                 # torque control; also turn, spin, side
```

Settings are in `params.py`.

## How it works

The robot is a linear inverted pendulum, $\ddot x = \omega^2(x - p)$ with $\omega = \sqrt{g/z_c}$. Preview control plans the CoM so the ZMP $p$ follows the footsteps. When the robot is pushed, the capture point $\xi = x + \dot x/\omega$ moves, and DCM shifts the next footstep toward it. IK turns the CoM and foot targets into joint angles.

`main_wbc.py` does the same walk with torques: every 1 ms a QP picks joint accelerations and contact forces (dynamics, friction and torque limits as constraints).

| 15 N side push, DCM on |
| :---: |
| ![15 N push](assets/result2.png) |

## License

[MIT](LICENSE)
