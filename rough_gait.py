# engebeli zeminde yuruyus: adim yuksekligi, ayak egimi, erken temas
import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from params import RobotConfig, TerrainGaitConfig
from preview_control import ZMPPreviewController
from kinematic import LegKinematics

REF_LEN = 20000


@dataclass
class Footprint:
    fwd_min: float = -0.030
    fwd_max: float = +0.078
    lat_min: float = -0.046
    lat_max: float = +0.046

    def samples(self, n_fwd=5, n_lat=4):
        f = np.linspace(self.fwd_min, self.fwd_max, n_fwd)
        lat = np.linspace(self.lat_min, self.lat_max, n_lat)
        L, F = np.meshgrid(lat, f)
        return L.ravel(), F.ravel()

    @property
    def width(self):
        return self.lat_max - self.lat_min


@dataclass
class Foot:
    pos: np.ndarray
    g: float = 0.0
    tilt: np.ndarray = field(default_factory=lambda: np.zeros(2))
    lift: float = 0.0


# taban egimini (a, b) rotasyon matrisine cevir
def tilt_rotation(a, b):
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    k = np.array([-n[1], n[0], 0.0])
    s = np.linalg.norm(k)
    if s < 1e-12:
        return np.eye(3), n
    k /= s
    ang = math.atan2(s, n[2])
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
    return R, n


class TerrainStepPlanner:
    def __init__(self, gait, robot=None,
                 terrain=None, ankle_h=0.0567,
                 fp_a=None, fp_b=None,
                 com_model=None, touch_force=7.3,
                 refine_ik=False):
        self.p = p = gait
        self.rcfg = robot or RobotConfig()
        self.ik = LegKinematics(self.rcfg)
        self.terrain = terrain
        self.ankle_h = float(ankle_h)
        self.fp: Dict[str, Footprint] = {"A": fp_a or Footprint(), "B": fp_b or Footprint()}
        self.com_model = com_model
        self.touch_force = float(touch_force)
        self.refine_ik = refine_ik
        self.mid_x = self.rcfg.mid_x
        self.hip_y = self.rcfg.hip_y

        self.lat_a, self.lat_b = -p.half_stance, +p.half_stance
        self.footsteps = np.array(
            [[i * p.step_len, self.lat_a if i % 2 == 0 else self.lat_b]
             for i in range(p.n_steps)])
        self.stop_tick = p.initial_delay + (p.n_steps - 1) * p.step_time
        self._build_zmp_reference()

        self.preview_lat = ZMPPreviewController(p.dt_mpc, p.z_hip, p.n_preview)
        self.preview_fwd = ZMPPreviewController(p.dt_mpc, p.z_hip, p.n_preview)
        self.step_index = 0

        self.feet = {"A": Foot(np.array([self.lat_a, 0.0])),
                     "B": Foot(np.array([self.lat_b, 0.0]))}
        for name in ("A", "B"):
            g, a, b = self._support(name, self.feet[name].pos)
            self.feet[name].g = g
            self.feet[name].tilt = np.array([a, b])
        self.start: Optional[Foot] = None
        self.swing: Optional[str] = None
        self.td_lock = False
        self.g_ref = 0.5 * (self.feet["A"].g + self.feet["B"].g)
        self.reach_drop = 0.0

        self.omega = math.sqrt(9.81 / p.z_hip)
        self.corr = np.zeros(2)
        self.raw = np.zeros(2)
        self.bias = np.zeros(2)
        self._bias_sum = np.zeros(2)
        self._bias_n = 0
        self.plan_com = None
        self.plan_vel = None
        self.early_td_count = 0
        self.ankle_corr = np.zeros(2)

    def to_model(self, lat, fwd, up):
        return np.array([self.mid_x + lat, self.hip_y - fwd, up])

    def _build_zmp_reference(self):
        p = self.p
        self.p_ref_fwd = np.zeros(REF_LEN)
        self.p_ref_lat = np.zeros(REF_LEN)
        for i in range(p.n_steps):
            s = p.initial_delay + i * p.step_time
            e = min(s + p.step_time, REF_LEN)
            if s < REF_LEN:
                self.p_ref_fwd[s:e] = self.footsteps[i, 0]
                self.p_ref_lat[s:e] = self.footsteps[i, 1]
        last = p.initial_delay + p.n_steps * p.step_time
        if last < REF_LEN:
            self.p_ref_fwd[last:] = self.footsteps[-1, 0]
            self.p_ref_lat[last:] = self.footsteps[-1, 1]
        self.p_ref_fwd[:p.initial_delay] = 0.0
        self.p_ref_lat[:p.initial_delay] = 0.0
        self.p_ref_fwd[self.stop_tick:] = self.footsteps[-1, 0]
        self.p_ref_lat[self.stop_tick:] = 0.0

    def _nominal_target(self, k):
        p = self.p
        t = min((k - p.initial_delay) // p.step_time + 1, p.n_steps - 1)
        return float(self.footsteps[t, 0]), float(self.footsteps[t, 1]), (t % 2 == 0)

    @property
    def plan_lat(self):
        return self.preview_lat.position

    @property
    def plan_fwd(self):
        return self.preview_fwd.position

    @property
    def planned_distance(self):
        return float(self.footsteps[-1, 0])

    def _support(self, name, pos, fallback_g=0.0):
        p = self.p
        if self.terrain is None or not p.use_map:
            return float(fallback_g), 0.0, 0.0
        dl, df = self.fp[name].samples()
        dX, dY = dl, -df
        X0, Y0 = self.mid_x + pos[0], self.hip_y - pos[1]
        h = self.terrain.height(X0 + dX, Y0 + dY)
        a = b = 0.0
        if p.use_slope:
            A = np.column_stack([dX, dY, np.ones_like(dX)])
            sol, *_ = np.linalg.lstsq(A, h, rcond=None)
            lim = math.tan(p.max_tilt)
            a = float(np.clip(sol[0], -lim, lim))
            b = float(np.clip(sol[1], -lim, lim))
        g = float(np.max(h - a * dX - b * dY))
        return g, a, b

    def _path_max(self, name, p0, p1):
        if self.terrain is None or not self.p.use_map:
            return -np.inf
        dl, df = self.fp[name].samples(3, 3)
        s = np.linspace(0.0, 1.0, 7)[:, None]
        lat = p0[0] + (p1[0] - p0[0]) * s + dl[None, :]
        fwd = p0[1] + (p1[1] - p0[1]) * s + df[None, :]
        return float(np.max(self.terrain.height(self.mid_x + lat, self.hip_y - fwd)))

    def tick(self, com=None, vel=None, touch_a=0.0, touch_b=0.0,
             ank_dz=None, torso_tilt=None):
        p = self.p
        si = self.step_index
        idx = np.minimum(si + np.arange(p.n_preview), REF_LEN - 1)
        cur = min(si, REF_LEN - 1)
        self.preview_lat.update(self.p_ref_lat[cur], self.p_ref_lat[idx])
        self.preview_fwd.update(self.p_ref_fwd[cur], self.p_ref_fwd[idx])
        st_l, st_f = self.preview_lat.state, self.preview_fwd.state

        have_meas = com is not None and vel is not None
        if have_meas:
            w = self.omega
            xi_meas = np.array([(float(com[0]) - self.mid_x) + float(vel[0]) / w,
                                (self.hip_y - float(com[1])) - float(vel[1]) / w])
            if self.plan_com is not None and self.plan_vel is not None:
                pc, pv = self.plan_com, self.plan_vel
                xi_plan = np.array([(pc[0] - self.mid_x) + pv[0] / w,
                                    (self.hip_y - pc[1]) - pv[1] / w])
            else:
                xi_plan = np.array([st_l[0] + st_l[1] / w, st_f[0] + st_f[1] / w])
            err = xi_meas - xi_plan
            if 1 <= si < 11:
                self._bias_sum += err
                self._bias_n += 1
                self.bias = self._bias_sum / self._bias_n
            self.raw = err - self.bias
        else:
            self.raw = np.zeros(2)
        apply_dcm = have_meas and p.k_dcm > 0.0

        self.ankle_corr = np.zeros(2)
        if p.ankle_balance and torso_tilt is not None and si >= 11:
            pitch, roll, dpitch, droll = torso_tilt
            c = p.ankle_clamp
            self.ankle_corr = np.array([
                float(np.clip(p.ankle_kp * pitch + p.ankle_kd * dpitch
                              + p.ankle_k_dcm * self.raw[1], -c, c)),
                float(np.clip(p.ankle_kp * roll + p.ankle_kd * droll
                              + p.ankle_k_dcm * self.raw[0], -c, c))])

        A, B = self.feet["A"], self.feet["B"]
        if si >= self.stop_tick:
            A.lift = B.lift = 0.0
            self.swing = None
        elif si >= p.initial_delay:
            self._swing_step(si, apply_dcm, touch_a, touch_b, ank_dz)

        self.step_index += 1

        if self.com_model is not None:
            q_a, q_b, torso_w = self.joint_targets(p.z_hip)
            c = np.asarray(self.com_model(torso_w, q_a, q_b), dtype=float)
            if self.plan_com is not None:
                self.plan_vel = (c - self.plan_com) / p.dt_mpc
            self.plan_com = c

    # erken temas gelirse ayagi o yukseklikte birak
    def _swing_step(self, si, apply_dcm, touch_a, touch_b, ank_dz):
        p = self.p
        k = si - p.initial_delay
        ph_i = k % p.step_time
        tx, ty, is_a = self._nominal_target(si)
        sw = "A" if is_a else "B"
        st = "B" if is_a else "A"

        if ph_i == 0:
            self.swing = sw
            self.td_lock = False
            f = self.feet[sw]
            self.start = Foot(f.pos.copy(), f.g, f.tilt.copy(), 0.0)
            if p.dcm_hold:
                self.corr = np.zeros(2)

        u = (ph_i + 1) / float(p.step_time)

        if apply_dcm:
            if u < p.dcm_start:
                pass
            elif u < p.dcm_freeze:
                e = np.sign(self.raw) * np.maximum(0.0, np.abs(self.raw) - p.dcm_deadband)
                want = np.array([
                    np.clip(p.k_dcm * e[0], -p.dcm_lim_lat, p.dcm_lim_lat),
                    np.clip(p.k_dcm * e[1], -p.dcm_lim_fwd, p.dcm_lim_fwd)])
                if p.dcm_hold:
                    self.corr = self.corr + 0.3 * (want - self.corr)
                else:
                    self.corr = want
            elif not p.dcm_hold:
                self.corr = self.corr * max(0.0, (1.0 - u) / (1.0 - p.dcm_freeze)) \
                    if u < 1.0 else np.zeros(2)
        else:
            self.corr = np.zeros(2)
        tgt = np.array([ty + self.corr[0], tx + self.corr[1]])

        min_gap = 0.5 * self.fp["A"].width + 0.008
        if sw == "A":
            tgt[0] = min(tgt[0], self.feet["B"].pos[0] - 2 * min_gap)
        else:
            tgt[0] = max(tgt[0], self.feet["A"].pos[0] + 2 * min_gap)

        if p.zmp_follow and u <= p.dcm_freeze + 1e-9:
            a0 = p.initial_delay + (k // p.step_time + 1) * p.step_time
            a1 = min(a0 + p.step_time, self.stop_tick)
            if a0 < a1:
                self.p_ref_lat[a0:a1] = tgt[0]
                self.p_ref_fwd[a0:a1] = tgt[1]
            if a0 + p.step_time >= self.stop_tick:
                self.p_ref_lat[self.stop_tick:] = 0.5 * (tgt[0] + self.feet[st].pos[0])
                self.p_ref_fwd[self.stop_tick:] = 0.5 * (tgt[1] + self.feet[st].pos[1])

        if p.zmp_follow and ph_i == p.step_time - 1:
            shift = tgt - np.array([ty, tx])
            t_next = k // p.step_time + 1
            if np.any(shift != 0.0) and t_next + 1 < p.n_steps:
                self.footsteps[t_next + 1:, 0] += shift[1]
                self.footsteps[t_next + 1:, 1] += shift[0]
                a1_ = p.initial_delay + (t_next + 1) * p.step_time
                self.p_ref_fwd[a1_:] += shift[1]
                self.p_ref_lat[a1_:] += shift[0]

        f = self.feet[sw]
        touch = touch_a if sw == "A" else touch_b
        g_exp = self._support(sw, tgt, fallback_g=self.feet[st].g)[0]
        window = p.td_window if (self.terrain is not None and p.use_map) else np.inf

        if (p.use_touchdown and not self.td_lock and u > p.touch_frac
                and u < 1.0 and touch > self.touch_force
                and (f.g + f.lift - g_exp) <= window):
            self.td_lock = True
            self.early_td_count += 1
            if ank_dz is not None:
                dz = ank_dz if sw == "A" else -ank_dz
                f.g = min(f.g + f.lift, self.feet[st].g + dz)
            else:
                f.g = f.g + f.lift
            f.lift = 0.0

        if not self.td_lock:
            uu = min(1.0, max(0.0, (u - 0.12) / 0.76))
            s = 0.5 * (1.0 - math.cos(math.pi * uu))
            g_t, a_t, b_t = self._support(sw, tgt, fallback_g=self.feet[st].g)
            s0 = self.start
            f.pos = s0.pos + (tgt - s0.pos) * s
            f.g = s0.g + (g_t - s0.g) * s
            f.tilt = s0.tilt + (np.array([a_t, b_t]) - s0.tilt) * s
            extra = max(0.0, self._path_max(sw, s0.pos, tgt) - max(s0.g, g_t))
            f.lift = (p.step_height + extra) * math.sin(math.pi * u)
            if u >= 1.0:
                f.lift = 0.0
            g_swing_ref = g_t
        else:
            g_swing_ref = f.g
        self.feet[st].lift = 0.0

        g_target = 0.5 * (self.feet[st].g + g_swing_ref)
        self.g_ref += (p.dt_mpc / p.ground_tau) * (g_target - self.g_ref)

    def ankle_world(self, name):
        f = self.feet[name]
        R_t, n = tilt_rotation(f.tilt[0], f.tilt[1])
        S = self.to_model(f.pos[0], f.pos[1], f.g + f.lift)
        return S + n * self.ankle_h, R_t

    def joint_targets(self, z_now):
        p, r = self.p, self.rcfg
        hip_ref_w = self.to_model(self.plan_lat, self.plan_fwd, z_now + self.g_ref)
        torso_w = hip_ref_w - r.body_ref_offset
        pA, RA = self.ankle_world("A")
        pB, RB = self.ankle_world("B")

        l_max = p.reach_frac * r.max_reach
        drop = 0.0
        for pa, hc in ((pA, r.hip_center_left), (pB, r.hip_center_right)):
            d = (torso_w + hc) - pa
            dh2 = d[0] ** 2 + d[1] ** 2
            if dh2 + d[2] ** 2 > l_max ** 2:
                v_new = math.sqrt(max(l_max ** 2 - dh2, 1e-6))
                drop = max(drop, d[2] - v_new)
        self.reach_drop = drop
        torso_w = torso_w - np.array([0.0, 0.0, drop])

        q_a = self.ik.solve(pA - torso_w, left=True, foot_R=RA @ r.r_foot_level,
                            refine=self.refine_ik)
        q_b = self.ik.solve(pB - torso_w, left=False, foot_R=RB @ r.r_foot_level,
                            refine=self.refine_ik)
        return q_a, q_b, torso_w

    def apply_ankle_correction(self, q_a, q_b):
        if not np.any(self.ankle_corr):
            return q_a, q_b
        q_a, q_b = q_a.copy(), q_b.copy()
        dp, dr = self.ankle_corr
        for name, q in (("A", q_a), ("B", q_b)):
            if self.swing == name and self.feet[name].lift > 0.0:
                continue
            q[4] -= dp
            q[5] += dr
        return q_a, q_b


def dry_run(rough, seed=3, gait=None,
            ankle_h=0.0567):
    from terrain import Terrain
    rcfg = RobotConfig()
    gait = gait or TerrainGaitConfig()
    terr = Terrain(rough=rough, seed=seed, start_y=rcfg.hip_y)
    pl = TerrainStepPlanner(gait, rcfg, terr, ankle_h)
    dl, df = Footprint().samples(6, 5)
    out = dict(ik_err=0.0, penetration=0.0, joint_jump=0.0, reach_drop=0.0,
               at_limit=0, knee_min=9.0, knee_max=0.0)
    q_prev = None
    for _ in range(pl.stop_tick + 100):
        com = pl.to_model(pl.plan_lat, pl.plan_fwd, gait.z_hip)
        vel = np.array([pl.preview_lat.velocity, -pl.preview_fwd.velocity, 0.0])
        pl.tick(com, vel, 0.0, 0.0)
        q_a, q_b, torso_w = pl.joint_targets(gait.z_hip)
        out["reach_drop"] = max(out["reach_drop"], pl.reach_drop)
        for name, q, left in (("A", q_a, True), ("B", q_b, False)):
            if np.any(q <= rcfg.q_min + 1e-9) or np.any(q >= rcfg.q_max - 1e-9):
                out["at_limit"] += 1
            out["knee_min"] = min(out["knee_min"], q[3])
            out["knee_max"] = max(out["knee_max"], q[3])
            pf, R, _, _ = pl.ik.forward(q, left)
            ank = torso_w + pf + R @ rcfg.ankle_center_in_foot
            want, _ = pl.ankle_world(name)
            out["ik_err"] = max(out["ik_err"], float(np.linalg.norm(ank - want)))
            pts = np.array([ank + R @ (rcfg.r_foot_level.T @ np.array([x, -f, -ankle_h]))
                            for x, f in zip(dl, df)])
            gap = pts[:, 2] - terr.height(pts[:, 0], pts[:, 1])
            out["penetration"] = max(out["penetration"], float(-gap.min()))
        q = np.concatenate([q_a, q_b])
        if q_prev is not None:
            out["joint_jump"] = max(out["joint_jump"], float(np.max(np.abs(q - q_prev))))
        q_prev = q
    out["dcm_corr"] = float(np.abs(pl.corr).max())
    out["distance"] = float(pl.feet["A"].pos[1])
    return out


if __name__ == "__main__":
    for rough in (0.0, 0.6, 1.0):
        r = dry_run(rough)
        print(f"rough={rough:3.1f}: IK error max {r['ik_err'] * 1000:.2f} mm | "
              f"sole penetration max {r['penetration'] * 1000:.2f} mm | "
              f"joint jump max {math.degrees(r['joint_jump']):.2f} deg/tick | "
              f"knee {math.degrees(r['knee_min']):.0f}..{math.degrees(r['knee_max']):.0f} deg | "
              f"reach guard max {r['reach_drop'] * 1000:.1f} mm | at limit {r['at_limit']} | "
              f"DCM corr {r['dcm_corr'] * 1000:.2f} mm")
