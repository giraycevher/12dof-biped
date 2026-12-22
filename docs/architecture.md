# How the controller works

This page explains the four pieces of the walking controller (ZMP preview control, LQR, DCM and WBC), where each one lives in the code and what the numbers are for this robot. Everything here is simulation only; nothing was tested on the real robot.

Robot numbers used below: mass $m = 1.42$ kg, hip height $z_c = 0.195$ m (`GaitConfig.z_hip`), $g = 9.81$ m/s².

## 1. Overview

There are two walking programs. They share the plan and differ in how the plan reaches the motors.

```
                 step plan ──> ZMP reference ──> preview control (LQR gains) ──> CoM plan
                                                                                    │
 main_walk.py :  CoM plan + foot targets ──> analytical IK ──> 12 joint angles ──> position servos
                      ^
                      └── DCM: measured capture point error moves the next footstep

 main_wbc.py  :  CoM plan + foot targets ──> QP (every 1 ms) ──> joint accelerations + contact forces
                                                                 ──> inverse dynamics ──> 12 torques
```

| Part | File | Runs |
| --- | --- | --- |
| step plan, swing foot path | `step_planner.py`, `footstep_planner.py` | once + every 10 ms |
| ZMP preview control | `preview_control.py` | gains once, update every 10 ms |
| DCM foot placement | `dcm.py` | every 10 ms (`main_walk.py`) |
| inverse kinematics | `kinematic.py` | every 10 ms |
| whole body control | `wbc.py`, `qp_solver.py` | every 1 ms (`main_wbc.py`) |
| terrain gait | `rough_gait.py`, `terrain.py` | `main_walk_terrain.py` |

## 2. LIPM and ZMP

The robot is treated as a point mass at constant height $z_c$ on a massless leg. Taking moments about the zero moment point $p$ on the floor (the point where the total ground reaction has no horizontal moment):

$$m\ddot{x}\,z_c = m g\,(x - p)$$

so

$$\ddot{x} = \omega^2 (x - p), \qquad \omega = \sqrt{g/z_c}$$

The same equation holds for the lateral axis, so the two axes are handled separately.

For this robot $\omega = \sqrt{9.81/0.195} = 7.09$ rad/s, so the time constant is $1/\omega = 0.141$ s. If the ZMP is held still and the CoM starts 1 cm away from it, the distance after 0.45 s (one step) is $1\cdot e^{7.09\cdot0.45} \approx 24$ cm. This is why the robot cannot just stand on a fixed ZMP; the ZMP has to move ahead of time.

The ZMP must stay inside the support foot. The foot is about 9 cm wide, so the ZMP reference is the center of the stance foot and jumps from foot to foot each step (`step_planner.py`, `_build_zmp_reference`).

## 3. Preview control and LQR

Kajita's method (ICRA 2003). Take the CoM jerk $u = \dddot{x}$ as input and write the CoM as a discrete system with $\Delta t = 0.01$ s:

$$X_{k+1} = A X_k + B u_k,\qquad X = [x,\ \dot{x},\ \ddot{x}]^T$$

$$A = \begin{bmatrix}1 & \Delta t & \Delta t^2/2\\ 0 & 1 & \Delta t\\ 0&0&1\end{bmatrix},\quad B = \begin{bmatrix}\Delta t^3/6\\ \Delta t^2/2\\ \Delta t\end{bmatrix}$$

The ZMP is the output. From $\ddot{x} = \omega^2(x-p)$:

$$p_k = C X_k,\qquad C = [1,\ 0,\ -z_c/g]$$

The cost is

$$J = \sum_k Q\,(p_k - p^{ref}_k)^2 + R\,\Delta u_k^2$$

To get integral action, the state is extended with the summed ZMP error $e_k = \sum (p - p^{ref})$, which gives a 4-state system $(\tilde A, \tilde B)$. This is a standard LQR problem. Its gain comes from the discrete algebraic Riccati equation (DARE):

$$P = \tilde A^T P \tilde A - \tilde A^T P \tilde B\,(R + \tilde B^T P \tilde B)^{-1}\,\tilde B^T P \tilde A + \tilde Q$$

$$K = (R + \tilde B^T P \tilde B)^{-1}\,\tilde B^T P \tilde A = [K_s,\ K_x]$$

and the control law is

$$u_k = -K_s\,e_k - K_x X_k - \sum_{i=1}^{N} F_i\, p^{ref}_{k+i}$$

The last term is the preview part. $F_i$ comes from the same $P$ (`preview_control.py`, lines after `solve_discrete_are`).

So in this repo "LQR" means the preview controller's gains. They are solved once with `scipy.linalg.solve_discrete_are` when the controller is created; during walking only the three-term law above runs every 10 ms. There is no separate LQR loop on top.

Numbers for this robot with $Q = 10^6$, $R = 1$, $N = 160$ (1.6 s):

| gain | value |
| --- | --- |
| $K_s$ | 680.6 |
| $K_x$ | [21387, 3467, 70.7] |
| $F_1$ | −772.6 |
| $F_{50}$ | −44.3 |
| $F_{100}$ | −1.28 |

$F_i$ falls under 1% of $F_1$ after 75 samples, so only the next 0.75 s of footsteps really matters. The 1.6 s window is more than needed but it is cheap.

## 4. DCM push recovery

Define the divergent component of motion (capture point)

$$\xi = x + \frac{\dot{x}}{\omega}$$

Differentiate and use the LIPM equation:

$$\dot{\xi} = \dot{x} + \frac{\ddot{x}}{\omega} = \dot{x} + \omega(x - p) = \omega(\xi - p)$$

So $\xi$ runs away from the ZMP with rate $\omega$, and the rest of the motion ($x$ follows $\xi$) is stable. If the robot puts its foot on $\xi$, it can stop. That is the whole idea.

In `dcm.py` the measured CoM gives $\xi$, the plan gives $\xi^{ref}$ and the next footstep is moved by

$$\Delta = k\,(\xi - \xi^{ref}),\qquad k = 1.0$$

clipped to ±45 mm lateral and ±60 mm forward (`DCMConfig`). Near the end of the swing (after 80% of it) the correction is faded out so the foot doesn't jump right before touchdown.

**Example, why 10 N is already hard.** A side push of force $F$ for $\Delta t = 0.1$ s:

$$\Delta v = \frac{F\Delta t}{m} = \frac{10 \cdot 0.1}{1.42} = 0.70\ \text{m/s}, \qquad \Delta\xi = \frac{\Delta v}{\omega} = \frac{0.70}{7.09} = 99\ \text{mm}$$

The lateral correction is limited to 45 mm, so more than half of the error is left. That error keeps growing as $e^{\omega t}$ until the next foot lands. For 15 N, $\Delta\xi = 149$ mm. In the scenario runs, 15 N at $t = 6$ s still walks with DCM and falls without it; 20 N falls (`results/scenarios.md`). Whether a push is survived depends a lot on when in the step it comes.

There is also an ankle feedback from torso tilt (`AnkleStabilizer`, a PD on roll/pitch). It is off by default because it did not help in the tests.

## 5. Whole body control (WBC)

`main_wbc.py` uses the same plan but sends torques. Every 1 ms it solves a QP over joint accelerations $\ddot q$ (18 = 6 floating base + 12 joints) and contact forces $f$ (3D force at the 4 corners of each foot in contact):

$$\min_{\ddot q, f}\ \sum_i w_i\,\lVert J_i \ddot q + \dot J_i \dot q - a_i^{des}\rVert^2 + \epsilon_q\lVert\ddot q\rVert^2 + \epsilon_f\lVert f\rVert^2$$

Tasks and weights (`WBCConfig`):

| task | $a^{des}$ | weight |
| --- | --- | --- |
| CoM | DCM law, see below | 100 |
| torso orientation | PD, kp 200, kd 28 | 30 |
| swing foot position / rotation | PD, kp 400, kd 40 | 100 / 30 |
| posture (joint angles) | PD, kp 50, kd 14 | 0.01 |

Constraints:

1. Floating base dynamics, first 6 rows of $M\ddot q + h = S^T\tau + J_c^T f$. The base has no motor, so $M_b \ddot q + h_b = J_{c,b}^T f$.
2. Friction pyramid with $\mu = 0.7$: $|f_x|, |f_y| \le \mu f_z$, $0 \le f_z \le 60$ N.
3. Torque limits: $\tau = M_j\ddot q + h_j - J_{c,j}^T f$ must stay within 95% of the motor limit.
4. Stance foot stays put: $J_f\ddot q + \dot J_f \dot q = -k_d v_f$ ($k_d = 20$, a small damping instead of exactly zero so that slip doesn't build up).

After solving, the torques come from the joint rows of the same equation.

**CoM law.** Instead of a plain PD on the CoM, the desired ZMP is computed from the DCM error:

$$p^* = p^{ref} + \left(1 + \frac{k_\xi}{\omega}\right)(\xi - \xi^{ref}),\qquad k_\xi = 10$$

then clamped into the support polygon (with 8 mm margin), and the CoM acceleration is $\ddot{x}^{des} = \omega^2 (x - p^*)$. Derivation: we want $\dot e_\xi = -k_\xi e_\xi$ with $e_\xi = \xi - \xi^{ref}$. From $\dot\xi = \omega(\xi - p)$ for both the real and the reference motion, $\dot e_\xi = \omega e_\xi - \omega (p - p^{ref})$. Setting this equal to $-k_\xi e_\xi$ gives the formula above.

The QP is solved with a small dense ADMM solver (`qp_solver.py`), on average about 1.1 to 1.5 ms per solve on a laptop CPU, worst case around 35 iterations. So it runs at roughly real time in Python, not faster.

## 6. What is not done

- No test on the real robot. The real one would have servo backlash, delay and sensor noise that are not modeled.
- The servos in `main_walk.py` are MuJoCo position actuators (kp 50), not a model of the real ST3025.
- The terrain controller reads the ground height from the simulator. On the robot this would need a sensor.
- No step timing adaptation. With the swing time fixed, the capture point error grows about $e^{\omega T}$ before the foot lands, and moving the foot alone is not enough for pushes above ~15 N.

## References

- S. Kajita et al., "Biped walking pattern generation by using preview control of zero-moment point," ICRA 2003.
- J. Pratt et al., "Capture Point: A Step toward Humanoid Push Recovery," Humanoids 2006.
- J. Englsberger, C. Ott, A. Albu-Schäffer, "Three-Dimensional Bipedal Walking Control Based on Divergent Component of Motion," IEEE T-RO 2015.
