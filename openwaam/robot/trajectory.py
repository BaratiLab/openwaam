"""Time parametrisation of toolpaths and robot motion planning."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import SerialArm
from .toolpath import Dwell, Segment, Toolpath


@dataclass
class Trajectory:
    """Sampled TCP motion. All arrays have one entry per sample."""
    t: np.ndarray
    pos: np.ndarray          # (N, 3), part coordinates
    arc: np.ndarray          # bool: arc on over the interval that *starts* at this sample
    layer: np.ndarray
    q: np.ndarray | None = None       # (N, n_joints) once a robot has been planned
    reachable: np.ndarray | None = None
    power: np.ndarray | None = None   # arc power multiplier over the interval that starts at this sample
    info: dict = field(default_factory=dict)

    @property
    def duration(self):
        return float(self.t[-1])

    def position(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        return np.array([np.interp(t, self.t, self.pos[:, k]) for k in range(3)]).T

    def arc_on(self, t):
        i = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1)
        return self.arc[i]

    def layer_at(self, t):
        i = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1)
        return self.layer[i]

    def speed(self):
        """TCP speed over each interval (N - 1 values)."""
        dt = np.diff(self.t)
        ds = np.linalg.norm(np.diff(self.pos, axis=0), axis=1)
        return np.divide(ds, dt, out=np.zeros_like(ds), where=dt > 0)

    def arc_time(self):
        return float(np.diff(self.t)[self.arc[:-1]].sum())

    def layer_start_times(self):
        """Time at which the arc first strikes in every layer."""
        out = {}
        on = self.arc[:-1]
        for i in np.nonzero(on)[0]:
            out.setdefault(int(self.layer[i]), float(self.t[i]))
        return out


def plan_tcp_trajectory(tp: Toolpath, ds=1e-3, accel=0.5, corner_tol_deg=5.0) -> Trajectory:
    """Sample a toolpath at spacing ds and assign times.

    Speed follows each segment's commanded value, limited by `accel` (m/s2)
    with a forward/backward pass. The TCP comes to rest where the arc
    switches, at dwells, and slows through corners in proportion to
    (1 + cos(angle)) / 2.
    """
    pts, vlim, arc, layer, stop_after, dwell_after, pw = [], [], [], [], [], [], []
    items = tp.items
    segs = [(i, it) for i, it in enumerate(items) if isinstance(it, Segment)]
    for n, (i, s) in enumerate(segs):
        L = s.length
        m = max(1, int(np.ceil(L / ds)))
        for k in range(m):
            pts.append(s.p0 + (s.p1 - s.p0) * (k / m))
            vlim.append(s.speed)
            arc.append(s.arc_on)
            layer.append(s.layer)
            pw.append(s.power)
            stop_after.append(1.0)
            dwell_after.append(0.0)
        # junction with the next segment: speed factor at the first point of the next one
        dw = 0.0
        j = i + 1
        while j < len(items) and isinstance(items[j], Dwell):
            dw += items[j].duration
            j += 1
        if n + 1 < len(segs):
            s2 = segs[n + 1][1]
            if dw > 0 or s2.arc_on != s.arc_on:
                fac = 0.0
            else:
                d1 = (s.p1 - s.p0) / max(L, 1e-12)
                d2 = (s2.p1 - s2.p0) / max(s2.length, 1e-12)
                c = float(np.clip(d1 @ d2, -1, 1))
                fac = 1.0 if np.degrees(np.arccos(c)) < corner_tol_deg else 0.5 * (1 + c)
            stop_after[-1] = fac
            dwell_after[-1] = dw
    last = segs[-1][1]
    pts.append(last.p1.copy())
    vlim.append(0.0)
    arc.append(False)
    layer.append(last.layer)
    pw.append(1.0)
    stop_after.append(0.0)
    dwell_after.append(0.0)

    pts = np.array(pts)
    N = len(pts)
    v = np.array(vlim, dtype=float)
    v[0] = 0.0
    # junction speed limits apply at the first sample of the following segment
    for i in range(N - 1):
        if stop_after[i] < 1.0:
            v[i + 1] = min(v[i + 1], stop_after[i] * min(vlim[i], vlim[i + 1] if vlim[i + 1] > 0 else vlim[i]))
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    for i in range(1, N):                      # forward: acceleration
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * accel * d[i - 1]))
    for i in range(N - 2, -1, -1):             # backward: deceleration
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * accel * d[i]))
    # exact time of an accelerate / cruise / decelerate profile on each interval
    v0, v1 = v[:-1], v[1:]
    cap = np.maximum(np.array(vlim[:-1], dtype=float), 1e-9)
    vp = np.minimum(cap, np.sqrt((2 * accel * d + v0 ** 2 + v1 ** 2) / 2.0))
    vp = np.maximum(vp, np.maximum(np.maximum(v0, v1), 1e-9))
    cruise = np.maximum(d - (2 * vp ** 2 - v0 ** 2 - v1 ** 2) / (2 * accel), 0.0)
    dt = (2 * vp - v0 - v1) / accel + cruise / vp
    # insert dwells as extra samples at the same position
    T, P, A, Lr, Pw = [0.0], [pts[0]], [], [], []
    for i in range(N - 1):
        A.append(arc[i])
        Lr.append(layer[i])
        Pw.append(pw[i])
        T.append(T[-1] + dt[i])
        P.append(pts[i + 1])
        if dwell_after[i] > 0:
            A.append(False)
            Lr.append(layer[i])
            Pw.append(1.0)
            T.append(T[-1] + dwell_after[i])
            P.append(pts[i + 1])
    A.append(False)
    Lr.append(layer[-1])
    Pw.append(1.0)
    Pw = np.array(Pw)
    return Trajectory(t=np.array(T), pos=np.array(P), arc=np.array(A, dtype=bool),
                      layer=np.array(Lr, dtype=int), info=dict(ds=ds, accel=accel),
                      power=None if np.all(Pw == 1.0) else Pw)


def weave_trajectory(start, end, speed, amplitude=0.0, frequency=0.0, layer=0, rate=200.0,
                     ramp=0.25) -> Trajectory:
    """Arc-on pass from start to end at constant forward speed with a
    sinusoidal weave across the travel direction (amplitude in m, peak;
    frequency in Hz). The weave fades in and out over `ramp` seconds so the
    pass starts and ends on the centreline. Sampled at `rate` Hz."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    L = np.linalg.norm(end - start)
    T = L / speed
    n = max(2, int(np.ceil(T * rate)) + 1)
    t = np.linspace(0.0, T, n)
    tang = (end - start) / L
    side = np.cross([0.0, 0.0, 1.0], tang)
    side = side / np.linalg.norm(side)
    env = np.clip(t / ramp, 0, 1) * np.clip((T - t) / ramp, 0, 1) if ramp > 0 else 1.0
    lat = amplitude * env * np.sin(2 * np.pi * frequency * t)
    pos = start + np.outer(speed * t, tang) + np.outer(lat, side)
    arc = np.ones(n, dtype=bool)
    arc[-1] = False
    return Trajectory(t=t, pos=pos, arc=arc, layer=np.full(n, layer, dtype=int),
                      info=dict(weave_amplitude=amplitude, weave_frequency=frequency, rate=rate))


def plan_robot_motion(traj: Trajectory, arm: SerialArm, part_frame=None, torch_axis=(0, 0, -1),
                      retime=True, verbose=False) -> Trajectory:
    """Solve inverse kinematics along a TCP trajectory.

    part_frame: 4x4 transform from part coordinates to the robot world frame.
    torch_axis: wire direction in part coordinates (default straight down).
    retime:     stretch time locally wherever a joint would exceed its speed
                limit, so the returned trajectory is the motion the robot can
                actually execute. The thermal models then see the real travel
                speed, including any slow-downs.
    """
    Tp = np.eye(4) if part_frame is None else np.asarray(part_frame, dtype=float)
    pw = traj.pos @ Tp[:3, :3].T + Tp[:3, 3]
    ax = Tp[:3, :3] @ np.asarray(torch_axis, dtype=float)
    N = len(pw)
    Q = np.zeros((N, arm.n))
    ok = np.zeros(N, dtype=bool)
    q, good = arm.ik_restarts(pw[0], axis=ax)
    Q[0], ok[0] = q, good
    for i in range(1, N):
        if np.allclose(pw[i], pw[i - 1]):
            Q[i], ok[i] = Q[i - 1], ok[i - 1]
            continue
        q, good = arm.ik(pw[i], axis=ax, q0=Q[i - 1], max_iter=60)
        if not good:
            q, good = arm.ik_restarts(pw[i], axis=ax, q0=Q[i - 1], n_restarts=5, seed=i)
        Q[i], ok[i] = q, good
        if verbose and i % 500 == 0:
            print(f"  IK {i}/{N}")
    t = traj.t.copy()
    dt = np.diff(t)
    dq = np.abs(np.diff(Q, axis=0))
    need = (dq / arm.qd_max).max(axis=1)           # minimum time for each interval
    slow = need > dt + 1e-12
    if retime and slow.any():
        dt = np.maximum(dt, need)
        t = np.r_[0.0, np.cumsum(dt)]
    qd = dq / np.maximum(dt, 1e-12)[:, None]
    mu = np.array([arm.manipulability(qq) for qq in Q[:: max(1, N // 200)]])
    margin = np.minimum(Q - arm.q_min, arm.q_max - Q).min()
    arc_iv = traj.arc[:-1]
    v_cmd = traj.speed()
    out = Trajectory(t=t, pos=traj.pos.copy(), arc=traj.arc.copy(), layer=traj.layer.copy(),
                     q=Q, reachable=ok, info=dict(traj.info), power=traj.power)
    v_act = out.speed()
    dev = np.zeros_like(v_cmd)
    np.divide(v_act - v_cmd, v_cmd, out=dev, where=v_cmd > 0)
    out.info.update(
        arm=arm.name, all_reachable=bool(ok.all()), n_unreachable=int((~ok).sum()),
        retimed_intervals=int(slow.sum()),
        max_joint_speed_fraction=float((qd / arm.qd_max).max()) if len(qd) else 0.0,
        min_joint_limit_margin_deg=float(np.degrees(margin)),
        min_manipulability=float(mu.min()), mean_manipulability=float(mu.mean()),
        worst_weld_speed_deviation=float(np.abs(dev[arc_iv]).max()) if arc_iv.any() else 0.0,
        duration=float(t[-1]),
    )
    return out
