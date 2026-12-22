# donus ve yan adim icin ayak plani (cift destek fazi var)
import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

REF_LEN = 20000


def fwd_dir(psi):
    return np.array([math.sin(psi), math.cos(psi)])


def lat_dir(psi):
    return np.array([math.cos(psi), -math.sin(psi)])


def smoothstep(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u)


@dataclass
class StepCommand:
    fwd: float = 0.0
    side: float = 0.0
    turn: float = 0.0


@dataclass
class Placement:
    xy: np.ndarray
    yaw: float
    foot: int


@dataclass
class FootRef:
    xy: np.ndarray
    vel: np.ndarray
    yaw: float
    yaw_rate: float


@dataclass
class PlanSample:
    feet: List[FootRef]
    swing: Optional[int]
    phase: float
    heading: float
    heading_rate: float


def route(name, step_len):
    L = step_len
    if name == "straight":
        return [StepCommand(fwd=L) for _ in range(12)]
    if name == "turn":
        return ([StepCommand(fwd=L) for _ in range(4)]
                + [StepCommand(fwd=0.6 * L, turn=math.radians(90) / 8) for _ in range(8)]
                + [StepCommand(fwd=L) for _ in range(4)])
    if name == "square":
        leg = [StepCommand(fwd=L) for _ in range(6)]
        corner = [StepCommand(fwd=0.5 * L, turn=math.radians(90) / 6) for _ in range(6)]
        return (leg + corner) * 4
    if name == "side":
        return ([StepCommand(side=0.02) for _ in range(6)]
                + [StepCommand(side=-0.02) for _ in range(6)])
    if name == "spin":
        return [StepCommand(turn=math.radians(180) / 12) for _ in range(12)]
    raise ValueError(f"unknown route '{name}'")


ROUTES = ("straight", "turn", "square", "side", "spin")


class FootstepPlanner:
    def __init__(self, commands, half_stance,
                 step_time, ds_ratio, start_time,
                 dt=0.01, n_preview=160):
        self.hs = half_stance
        self.T = step_time
        self.T_ds = max(0.0, min(0.6, ds_ratio)) * step_time
        self.T_ss = step_time - self.T_ds
        self.t0 = start_time
        self.dt = dt
        self.n_preview = n_preview
        self.offsets = (-half_stance, +half_stance)
        self._build_footsteps(list(commands))
        self._build_zmp_reference()

    def _build_footsteps(self, commands):
        B, psi = np.zeros(2), 0.0
        self.initial = [Placement(B + self.offsets[i] * lat_dir(psi), psi, i) for i in (0, 1)]
        first_swing = 0 if (commands and commands[0].side < 0) else 1
        stance = 1 - first_swing
        self.placements: List[Placement] = [self.initial[stance]]
        if commands:
            commands = commands + [StepCommand()]
        swing = first_swing
        for c in commands:
            psi_m = psi + 0.5 * c.turn
            B = B + c.fwd * fwd_dir(psi_m) + c.side * lat_dir(psi_m)
            psi = psi + c.turn
            self.placements.append(Placement(B + self.offsets[swing] * lat_dir(psi), psi, swing))
            swing = 1 - swing
        self.n_steps = len(self.placements) - 1
        self.final_heading = psi
        self._starts: List[Placement] = []
        last = list(self.initial)
        for k in range(self.n_steps):
            p = self.placements[k + 1]
            self._starts.append(last[p.foot])
            last[p.foot] = p
        self.final = last

    @property
    def end_time(self):
        if self.n_steps == 0:
            return self.t0
        return self.t0 + self.T_ds + self.n_steps * self.T

    # cift destekte ZMP bir ayaktan digerine kayiyor
    def zmp_at(self, t):
        mid0 = 0.5 * (self.initial[0].xy + self.initial[1].xy)
        if self.n_steps == 0 or t <= self.t0:
            return mid0
        P = self.placements
        tau = t - self.t0
        if tau < self.T_ds:
            s, _ = smoothstep(tau / max(self.T_ds, 1e-9))
            return mid0 + (P[0].xy - mid0) * s
        tau -= self.T_ds
        k = int(tau // self.T)
        if k >= self.n_steps:
            last = 0.5 * (self.final[0].xy + self.final[1].xy)
            u = (tau - self.n_steps * self.T + self.T) / max(self.T_ds, 1e-9)
            s, _ = smoothstep(u)
            return P[-2].xy + (last - P[-2].xy) * s
        r = tau - k * self.T
        if r < self.T_ss:
            return P[k].xy.copy()
        s, _ = smoothstep((r - self.T_ss) / max(self.T_ds, 1e-9))
        if k == self.n_steps - 1:
            target = 0.5 * (self.final[0].xy + self.final[1].xy)
        else:
            target = P[k + 1].xy
        return P[k].xy + (target - P[k].xy) * s

    def _build_zmp_reference(self):
        ts = np.arange(REF_LEN) * self.dt
        z = np.array([self.zmp_at(t) for t in ts[: int(self.end_time / self.dt) + 2]])
        ref = np.repeat(z[-1:], REF_LEN, axis=0)
        ref[: len(z)] = z
        self.p_ref_lat, self.p_ref_fwd = ref[:, 0].copy(), ref[:, 1].copy()

    def zmp_ref(self, k):
        i = min(k, REF_LEN - 1)
        return float(self.p_ref_lat[i]), float(self.p_ref_fwd[i])

    def preview_window(self, k):
        idx = np.minimum(k + np.arange(self.n_preview), REF_LEN - 1)
        return self.p_ref_lat[idx], self.p_ref_fwd[idx]

    def sample(self, t):
        feet = [FootRef(p.xy.copy(), np.zeros(2), p.yaw, 0.0) for p in self.initial]
        swing, phase = None, 0.0
        tau = t - self.t0 - self.T_ds
        if self.n_steps and tau > 0:
            k_done = min(self.n_steps, int(tau // self.T) + (0 if tau % self.T < self.T_ss else 1))
            for j in range(k_done):
                p = self.placements[j + 1]
                feet[p.foot] = FootRef(p.xy.copy(), np.zeros(2), p.yaw, 0.0)
            k = int(tau // self.T)
            r = tau - k * self.T
            if k < self.n_steps and r < self.T_ss:
                p0, p1 = self._starts[k], self.placements[k + 1]
                s = r / self.T_ss
                b = 0.5 * (1.0 - math.cos(math.pi * s))
                db = 0.5 * math.pi * math.sin(math.pi * s) / self.T_ss
                feet[p1.foot] = FootRef(p0.xy + (p1.xy - p0.xy) * b, (p1.xy - p0.xy) * db,
                                        p0.yaw + (p1.yaw - p0.yaw) * b, (p1.yaw - p0.yaw) * db)
                swing, phase = p1.foot, s
        heading = 0.5 * (feet[0].yaw + feet[1].yaw)
        rate = 0.5 * (feet[0].yaw_rate + feet[1].yaw_rate)
        return PlanSample(feet=feet, swing=swing, phase=phase, heading=heading, heading_rate=rate)
