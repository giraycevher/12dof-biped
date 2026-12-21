# butun ayarlar burada (kazanclar, limitler, sim)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_path(path):
    p = Path(path).expanduser()
    if p.is_absolute() or p.exists():
        return str(p.resolve())
    return str((PROJECT_ROOT / p).resolve())


@dataclass
class RobotConfig:
    xml_path: str = str(PROJECT_ROOT / "robot_walk.xml")

    torso_body: str = "torso"
    foot_bodies: Tuple[str, str] = ("left_foot", "right_foot")
    ball_joint: str = "push_ball_free"
    ball_body: str = "push_ball"

    joint_order: Tuple[str, ...] = (
        "left_hip_yaw", "left_hip_roll", "left_hip_pitch",
        "left_knee", "left_ankle_pitch", "left_ankle_roll",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
        "right_knee", "right_ankle_pitch", "right_ankle_roll",
    )

    hip_center_left: np.ndarray = field(
        default_factory=lambda: np.array([-0.080434, 0.067676, -0.050196]))
    mirror_x: float = -0.0054341

    a_leg: float = 0.086407
    b_leg: float = 0.088407

    ankle_center_in_foot: np.ndarray = field(
        default_factory=lambda: np.array([0.000007, 0.0, -0.024512]))

    r_foot_level: np.ndarray = field(
        default_factory=lambda: np.array([[0.0, 1.0, 0.0],
                                          [0.0, 0.0, 1.0],
                                          [1.0, 0.0, 0.0]]))

    sign_map: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 1.0, -1.0, 1.0, -1.0, -1.0]))

    q_min: np.ndarray = field(
        default_factory=lambda: np.array([-0.60, -0.80, -1.00, -0.05, -0.95, -0.80]))
    q_max: np.ndarray = field(
        default_factory=lambda: np.array([+0.60, +0.80, +1.80, +2.30, +1.50, +0.80]))

    joint_limits: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "hip_yaw": (-0.60, 0.60),
        "hip_roll": (-0.80, 0.80),
        "hip_pitch": (-1.00, 1.80),
        "knee": (-0.05, 2.30),
        "ankle_pitch": (-0.95, 1.50),
        "ankle_roll": (-0.80, 0.80),
    })

    actuator_gains: Dict[str, Tuple[float, float, float]] = field(default_factory=lambda: {
        "hip_yaw": (80.0, 4.0, 8.0),
        "hip_roll": (150.0, 6.0, 12.0),
        "hip_pitch": (200.0, 8.0, 15.0),
        "knee": (200.0, 8.0, 15.0),
        "ankle_pitch": (150.0, 6.0, 12.0),
        "ankle_roll": (100.0, 5.0, 10.0),
    })

    material_density: float = 1240.0
    min_robot_mass: float = 0.05

    def __post_init__(self):
        self.hip_center_right = np.array([
            2.0 * self.mirror_x - self.hip_center_left[0],
            self.hip_center_left[1],
            self.hip_center_left[2],
        ])
        self.body_ref_offset = np.array([self.mirror_x,
                                         self.hip_center_left[1],
                                         self.hip_center_left[2]])
        self.max_reach = self.a_leg + self.b_leg

        self.m2i = np.array([[0.0, -1.0, 0.0],
                             [1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0]])
        self.i2m = self.m2i.T

        body_ik_y = float((self.m2i @ self.body_ref_offset)[1])
        self.d_left = float((self.m2i @ self.hip_center_left)[1]) - body_ik_y
        self.d_right = float((self.m2i @ self.hip_center_right)[1]) - body_ik_y

    @property
    def mid_x(self):
        return self.mirror_x

    @property
    def hip_y(self):
        return float(self.body_ref_offset[1])


@dataclass
class GaitConfig:
    z_hip: float = 0.195
    squat_start_z: float = 0.215
    squat_time: float = 1.2
    settle_time: float = 0.4

    half_stance: float = 0.075

    dt_mpc: float = 0.01
    n_preview: int = 160
    step_time: int = 45
    initial_delay: int = 60
    step_len: float = 0.04
    step_height: float = 0.022
    n_steps: int = 20

    @property
    def lat_a(self):
        return -self.half_stance

    @property
    def lat_b(self):
        return +self.half_stance

    @property
    def stop_tick(self):
        return self.initial_delay + (self.n_steps - 1) * self.step_time

    @property
    def first_step_time(self):
        return self.settle_time + self.squat_time + self.initial_delay * self.dt_mpc


@dataclass
class DCMConfig:
    enabled: bool = True
    gain: float = 1.0
    limit_lat: float = 0.045
    limit_fwd: float = 0.060
    fade_start: float = 0.80


@dataclass
class PushConfig:
    time: float = 6.0
    duration: float = 0.1
    force: float = 0.0
    axis: str = "lat"
    viz: str = "arrow"
    arrow_hold: float = 0.6


@dataclass
class AnkleFeedbackConfig:
    enabled: bool = False
    kp: float = 0.60
    kd: float = 0.06
    clamp: float = 0.30
    sign: float = 1.0


@dataclass
class TerrainConfig:
    rough: float = 0.6
    seed: int = 3
    size_x: float = 1.2
    behind: float = 0.40
    ahead: float = 1.80
    resolution: float = 0.005
    flat_ahead: float = 0.10
    blend_len: float = 0.14
    friction: float = 1.0
    solref: float = 0.008
    check_tolerance: float = 0.002


@dataclass
class TerrainGaitConfig:
    z_hip: float = 0.185
    squat_extra: float = 0.020
    squat_time: float = 1.2
    settle_time: float = 0.4
    half_stance: float = 0.075
    dt_mpc: float = 0.01
    n_preview: int = 160
    step_time: int = 90
    initial_delay: int = 60
    step_len: float = 0.03
    step_height: float = 0.028
    n_steps: int = 24
    use_map: bool = True
    use_slope: bool = True
    max_tilt: float = 0.14
    use_touchdown: bool = True
    touch_frac: float = 0.60
    touch_force_ratio: float = 0.25
    td_window: float = 0.012
    reach_frac: float = 0.95
    ground_tau: float = 0.30
    k_dcm: float = 0.0
    dcm_lim_lat: float = 0.045
    dcm_lim_fwd: float = 0.060
    dcm_start: float = 0.25
    dcm_freeze: float = 0.80
    dcm_hold: bool = True
    dcm_deadband: float = 0.008
    zmp_follow: bool = True
    ankle_balance: bool = True
    ankle_kp: float = 0.0
    ankle_kd: float = 0.0
    ankle_k_dcm: float = 2.0
    ankle_clamp: float = 0.10


@dataclass
class SimConfig:
    max_time: float = 14.0
    view_dt: float = 0.02
    speed: float = 1.0
    headless: bool = False

    record: str = ""
    fps: int = 30
    width: int = 1280
    height: int = 720

    plot_path: str = "walk_trajectory.png"
    report_period: float = 1.0
    fall_height: float = 0.08
    max_ik_failures: int = 3
    refine_ik: bool = False
    plot_enabled: bool = True

    robot: RobotConfig = field(default_factory=RobotConfig)
    gait: GaitConfig = field(default_factory=GaitConfig)
    dcm: DCMConfig = field(default_factory=DCMConfig)
    push: PushConfig = field(default_factory=PushConfig)
    ankle: AnkleFeedbackConfig = field(default_factory=AnkleFeedbackConfig)


@dataclass
class WBCConfig:
    com_kp: float = 100.0
    com_kd: float = 20.0
    w_com: float = 100.0
    com_z_weight: float = 1.0
    zmp_fwd_offset: float = 0.0
    com_mode: str = "dcm"
    dcm_k: float = 10.0
    dcm_com_kp: float = 4.0
    zmp_margin: float = 0.008
    torso_kp: float = 200.0
    torso_kd: float = 28.0
    w_torso: float = 30.0
    foot_kp: float = 400.0
    foot_kd: float = 40.0
    w_foot: float = 100.0
    w_foot_rot: float = 30.0
    posture_kp: float = 50.0
    posture_kd: float = 14.0
    w_posture: float = 0.01
    w_qdd_reg: float = 1e-4
    w_force_reg: float = 1e-3
    friction: float = 0.7
    fz_min: float = 0.0
    fz_max: float = 60.0
    contact_kd: float = 20.0
    robot_weight: float = 29.3
    torque_margin: float = 0.95
    qp_eps: float = 1e-4
    qp_max_iter: int = 200
    swing_height: float = 0.025
    ds_ratio: float = 0.2
    touchdown_force: float = 0.15
