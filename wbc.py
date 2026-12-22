# whole body control: her 1 ms'de QP -> eklem ivmeleri + temas kuvvetleri -> tork
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from qp_solver import DenseADMMSolver

N_BASE = 6
N_JOINT = 12
NV = N_BASE + N_JOINT


def rotation_error(R_ref, R):
    Re = R_ref @ R.T
    w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    s = np.linalg.norm(w)
    c = np.trace(Re) - 1.0
    if s < 1e-9:
        return 0.5 * w
    return w / s * math.atan2(s, c)


def convex_hull_2d(points):
    pts = sorted(set(map(tuple, np.round(points, 9))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def shrink_polygon(hull, margin):
    n = len(hull)
    if n < 3 or margin <= 0.0:
        return hull.copy()
    normals, offsets = [], []
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        nrm = np.array([-e[1], e[0]]) / max(np.linalg.norm(e), 1e-12)
        normals.append(nrm)
        offsets.append(float(nrm @ a) + margin)
    out = []
    for i in range(n):
        A = np.vstack([normals[i - 1], normals[i]])
        d = np.array([offsets[i - 1], offsets[i]])
        out.append(np.linalg.solve(A, d))
    out = np.array(out)
    area = 0.5 * sum(out[i, 0] * out[(i + 1) % n, 1] - out[(i + 1) % n, 0] * out[i, 1]
                     for i in range(n))
    if area <= 0.0:
        return hull.mean(axis=0, keepdims=True)
    return out


def clamp_to_polygon(p, hull, margin=0.0):
    if len(hull) < 3:
        return p.copy()
    poly = shrink_polygon(hull, margin)
    n = len(poly)
    if n == 1:
        return poly[0].copy()
    inside = True
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0:
            inside = False
            break
    if inside:
        return p.copy()
    best, best_d = p, np.inf
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
        c = a + t * ab
        d = np.linalg.norm(p - c)
        if d < best_d:
            best, best_d = c, d
    return best


@dataclass
class FootState:
    pos: np.ndarray
    R: np.ndarray
    Jp: np.ndarray
    Jr: np.ndarray
    dJp_v: np.ndarray
    dJr_v: np.ndarray
    corner_pos: np.ndarray
    corner_Jp: List[np.ndarray]


@dataclass
class RobotState:
    M: np.ndarray
    h: np.ndarray
    v: np.ndarray
    q_joints: np.ndarray
    com: np.ndarray
    com_vel: np.ndarray
    Jc: np.ndarray
    dJc_v: np.ndarray
    torso_R: np.ndarray
    torso_Jr: np.ndarray
    torso_dJr_v: np.ndarray
    feet: List[FootState]


@dataclass
class Reference:
    com_pos: np.ndarray
    com_vel: np.ndarray
    com_acc: np.ndarray
    torso_R: np.ndarray
    foot_pos: List[np.ndarray]
    foot_vel: List[np.ndarray]
    foot_acc: List[np.ndarray]
    foot_R: List[np.ndarray]
    q_posture: np.ndarray
    contact: List[bool]
    omega: float = 7.0


@dataclass
class WBCOutput:
    tau: np.ndarray = field(default_factory=lambda: np.zeros(N_JOINT))
    qdd: np.ndarray = field(default_factory=lambda: np.zeros(NV))
    forces: List[np.ndarray] = field(default_factory=lambda: [np.zeros(3), np.zeros(3)])
    cop: List[Optional[np.ndarray]] = field(default_factory=lambda: [None, None])
    iterations: int = 0
    converged: bool = True
    com_acc_cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))
    com_acc_qp: np.ndarray = field(default_factory=lambda: np.zeros(3))
    zmp_cmd: Optional[np.ndarray] = None


class WholeBodyController:

    def __init__(self, cfg, tau_min, tau_max):
        self.cfg = cfg
        self.tau_min = np.asarray(tau_min, float)
        self.tau_max = np.asarray(tau_max, float)
        self.solver = DenseADMMSolver(eps_abs=cfg.qp_eps, eps_rel=cfg.qp_eps,
                                      max_iter=cfg.qp_max_iter)
        self._last_contact = None
        self.last = WBCOutput()

    @staticmethod
    def _pd(acc_ref, pos_err, vel_err, kp, kd):
        return acc_ref + kp * pos_err + kd * vel_err

    # CoM icin DCM tabanli ivme referansi
    def _dcm_com_law(self, s, ref, contact_sides):
        cfg, w = self.cfg, ref.omega
        c, cd = s.com[:2], s.com_vel[:2]
        xi = c + cd / w
        xi_ref = ref.com_pos[:2] + ref.com_vel[:2] / w
        p_ref = ref.com_pos[:2] - ref.com_acc[:2] / w ** 2
        p_star = p_ref + (1.0 + cfg.dcm_k / w) * (xi - xi_ref)
        p_star += cfg.dcm_com_kp / w ** 2 * (c - ref.com_pos[:2])
        corners = np.vstack([s.feet[i].corner_pos[:, :2] for i in contact_sides])
        p_star = clamp_to_polygon(p_star, convex_hull_2d(corners), cfg.zmp_margin)
        acc = np.zeros(3)
        acc[:2] = w ** 2 * (c - p_star)
        acc[2] = self._pd(ref.com_acc[2], ref.com_pos[2] - s.com[2], ref.com_vel[2] - s.com_vel[2],
                          cfg.com_kp, cfg.com_kd)
        return acc, p_star

    def compute(self, s, ref):
        cfg = self.cfg
        contact_sides = [i for i in (0, 1) if ref.contact[i]]
        n_f = 3 * 4 * len(contact_sides)
        n = NV + n_f

        if contact_sides != self._last_contact:
            self.solver.reset()
            self._last_contact = contact_sides

        P = np.zeros((n, n))
        q = np.zeros(n)

        # her gorev agirlikli en kucuk kareler olarak ekleniyor
        def add_task(J_qdd, b, w):
            W = np.broadcast_to(np.asarray(w, float), (J_qdd.shape[0],))
            JtW = J_qdd.T * W
            P[:NV, :NV] += 2.0 * (JtW @ J_qdd)
            q[:NV] += -2.0 * (JtW @ b)

        if cfg.com_mode == "dcm":
            com_acc_cmd, zmp_cmd = self._dcm_com_law(s, ref, contact_sides)
        else:
            com_acc_cmd = self._pd(ref.com_acc, ref.com_pos - s.com, ref.com_vel - s.com_vel,
                                   cfg.com_kp, cfg.com_kd)
            zmp_cmd = None
        add_task(s.Jc, com_acc_cmd - s.dJc_v, cfg.w_com * np.array([1.0, 1.0, cfg.com_z_weight]))

        omega = s.torso_Jr @ s.v
        e_rot = rotation_error(ref.torso_R, s.torso_R)
        torso_acc = cfg.torso_kp * e_rot - cfg.torso_kd * omega
        add_task(s.torso_Jr, torso_acc - s.torso_dJr_v, cfg.w_torso)

        for i in (0, 1):
            if ref.contact[i]:
                continue
            f = s.feet[i]
            v_lin = f.Jp @ s.v
            v_ang = f.Jr @ s.v
            a_lin = self._pd(ref.foot_acc[i], ref.foot_pos[i] - f.pos,
                             ref.foot_vel[i] - v_lin, cfg.foot_kp, cfg.foot_kd)
            a_ang = cfg.foot_kp * rotation_error(ref.foot_R[i], f.R) - cfg.foot_kd * v_ang
            add_task(f.Jp, a_lin - f.dJp_v, cfg.w_foot)
            add_task(f.Jr, a_ang - f.dJr_v, cfg.w_foot_rot)

        S = np.zeros((N_JOINT, NV))
        S[:, N_BASE:] = np.eye(N_JOINT)
        qj, vj = s.q_joints, s.v[N_BASE:]
        post_acc = cfg.posture_kp * (ref.q_posture - qj) - cfg.posture_kd * vj
        add_task(S, post_acc, cfg.w_posture)

        P[:NV, :NV] += 2.0 * cfg.w_qdd_reg * np.eye(NV)
        if n_f:
            P[NV:, NV:] += 2.0 * cfg.w_force_reg * np.eye(n_f)
            n_c = 4 * len(contact_sides)
            fz_even = cfg.robot_weight / n_c
            for k in range(n_c):
                iz = NV + 3 * k + 2
                q[iz] += -2.0 * cfg.w_force_reg * fz_even

        rows, lo, up = [], [], []

        Jc_corners = []
        for i in contact_sides:
            Jc_corners += list(s.feet[i].corner_Jp)
        A_dyn = np.zeros((N_BASE, n))
        A_dyn[:, :NV] = s.M[:N_BASE]
        for k, Jk in enumerate(Jc_corners):
            A_dyn[:, NV + 3 * k:NV + 3 * k + 3] = -Jk[:, :N_BASE].T
        rows.append(A_dyn)
        lo.append(-s.h[:N_BASE])
        up.append(-s.h[:N_BASE])

        for i in contact_sides:
            f = s.feet[i]
            Jf = np.vstack([f.Jp, f.Jr])
            dJf_v = np.concatenate([f.dJp_v, f.dJr_v])
            v_f = Jf @ s.v
            A_c = np.zeros((6, n))
            A_c[:, :NV] = Jf
            b_c = -dJf_v - cfg.contact_kd * v_f
            rows.append(A_c)
            lo.append(b_c)
            up.append(b_c)

        mu = cfg.friction
        for k in range(len(Jc_corners)):
            ix, iy, iz = NV + 3 * k, NV + 3 * k + 1, NV + 3 * k + 2
            A_fr = np.zeros((5, n))
            A_fr[0, iz] = 1.0
            A_fr[1, ix], A_fr[1, iz] = 1.0, -mu
            A_fr[2, ix], A_fr[2, iz] = -1.0, -mu
            A_fr[3, iy], A_fr[3, iz] = 1.0, -mu
            A_fr[4, iy], A_fr[4, iz] = -1.0, -mu
            rows.append(A_fr)
            lo.append(np.array([cfg.fz_min, -np.inf, -np.inf, -np.inf, -np.inf]))
            up.append(np.array([cfg.fz_max, 0.0, 0.0, 0.0, 0.0]))

        A_tau = np.zeros((N_JOINT, n))
        A_tau[:, :NV] = s.M[N_BASE:]
        for k, Jk in enumerate(Jc_corners):
            A_tau[:, NV + 3 * k:NV + 3 * k + 3] = -Jk[:, N_BASE:].T
        rows.append(A_tau)
        lo.append(self.tau_min * cfg.torque_margin - s.h[N_BASE:])
        up.append(self.tau_max * cfg.torque_margin - s.h[N_BASE:])

        A = np.vstack(rows)
        lo = np.concatenate(lo)
        up = np.concatenate(up)

        res = self.solver.solve(P, q, A, lo, up)
        x = res.x
        qdd = x[:NV]
        f_all = x[NV:]

        tau = s.M[N_BASE:] @ qdd + s.h[N_BASE:]
        for k, Jk in enumerate(Jc_corners):
            tau -= Jk[:, N_BASE:].T @ f_all[3 * k:3 * k + 3]
        tau = np.clip(tau, self.tau_min, self.tau_max)

        forces, cops = [np.zeros(3), np.zeros(3)], [None, None]
        for j, i in enumerate(contact_sides):
            fc = f_all[12 * j:12 * j + 12].reshape(4, 3)
            F = fc.sum(axis=0)
            forces[i] = F
            if F[2] > 1e-6:
                cops[i] = (fc[:, 2:3] * s.feet[i].corner_pos).sum(axis=0) / F[2]

        self.last = WBCOutput(tau=tau, qdd=qdd, forces=forces, cop=cops,
                              iterations=res.iterations, converged=res.converged,
                              com_acc_cmd=com_acc_cmd, com_acc_qp=s.Jc @ qdd + s.dJc_v,
                              zmp_cmd=zmp_cmd)
        return self.last
