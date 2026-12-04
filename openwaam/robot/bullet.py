"""PyBullet robot cell: rigid-body dynamics, collision checking and rendering.

The cell loads the same URDF that ``UrdfArm`` reads, so the planner's
kinematics and the physics engine's agree exactly. What PyBullet adds:

* the planned joint trajectory is *executed* by joint motors against the
  arm's inertia, gravity, torque and speed limits, and the motion that results
  (not the commanded one) is handed to the thermal model;
* the deposit grows as collision geometry behind the torch, so the arm and the
  torch are checked against the part as it is at that moment;
* frames can be rendered off-screen, with the deposit coloured by the thermal
  model's temperature field.

Requires ``pip install openwaam[bullet]``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import UrdfArm, get_arm
from .trajectory import Trajectory


def _pb():
    try:
        import pybullet
    except ImportError as e:      # pragma: no cover
        raise ImportError("the PyBullet cell needs pybullet: pip install openwaam[bullet]") from e
    return pybullet


def _quat_from_matrix(R):
    """(x, y, z, w) quaternion of a rotation matrix."""
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[i] = s / 4
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q


@dataclass
class DriveModel:
    """Actuator model of the six axes: an elastic gearbox between each motor
    and its link, motor-side friction, and a cascaded servo that only sees
    the motor encoder.

            motor (rotor inertia, friction) --[ stiffness, damping ]-- link (PyBullet)

    Defaults are typical figures for cycloidal (RV) reducers and servo motors
    on a 12-20 kg, 1.65 m arm. They are NOT manufacturer data; identify them
    on your robot if the numbers matter.
    """
    stiffness: tuple = (6.0e5, 6.0e5, 3.5e5, 6.0e4, 4.0e4, 2.0e4)     # N m / rad, gear torsional stiffness
    damping_ratio: float = 0.05                                       # of the motor/gear mode
    # Lost motion. The gap is 0.2 arc minutes on every axis, well inside the 1 arc minute that
    # makers of such reducers quote, and with the output-side friction it gives the 40 to 130
    # micrometres between arriving from either side that was measured on an ABB IRB 1600 at
    # 10 mm/s (Slamani, Nubiola and Bonev 2012). Borrowed from a sibling arm, not measured on this one.
    backlash: tuple = (5.8e-5,) * 6                                    # rad, total gap of each gear: no torque passes inside it
    link_friction: tuple = (5.0, 5.0, 3.0, 0.6, 0.4, 0.2)              # N m, dry friction on the output side (bearings, seals)
    rotor_inertia: tuple = (8.0, 8.0, 4.0, 0.6, 0.4, 0.15)            # kg m2, reflected to the joint
    coulomb: tuple = (40.0, 40.0, 25.0, 6.0, 4.0, 2.0)                # N m
    viscous: tuple = (60.0, 60.0, 30.0, 6.0, 4.0, 2.0)                # N m s / rad
    kp: float = 40.0                # position loop gain, 1/s
    velocity_bandwidth: float = 190.0   # rad/s, velocity loop (acts on the rotor inertia)
    ki_ratio: float = 20.0          # velocity-loop integral gain = ki_ratio * kv
    feedforward: bool = True        # rigid-body inverse dynamics + friction
    deflection_compensation: bool = True   # command the motor ahead by torque / stiffness
    time_step: float = 5.0e-4       # physics step, s


class FlexibleJointController:
    """Steps the arm with the DriveModel. Use reset() then step() per physics tick."""

    def __init__(self, cell: "BulletCell", drive: DriveModel | None = None):
        self.cell, self.p, self._c = cell, cell.p, cell._c
        self.d = d = drive or DriveModel()
        n = cell.arm.n
        self.K = np.array(d.stiffness[:n], dtype=float)
        self.Jm = np.array(d.rotor_inertia[:n], dtype=float)
        self.D = 2.0 * d.damping_ratio * np.sqrt(self.K * self.Jm)
        self.gap = 0.5 * np.array(d.backlash[:n], dtype=float)          # half gap on either side
        self.fc = np.array(d.coulomb[:n], dtype=float)
        self.fv = np.array(d.viscous[:n], dtype=float)
        self.kv = self.Jm * d.velocity_bandwidth
        self.ki = d.ki_ratio * self.kv
        self.tau_max = np.where(cell.arm.effort > 0, cell.arm.effort, 1e4)
        self.dt = d.time_step
        self.p.setTimeStep(self.dt, **self._c)
        # switch off PyBullet's built-in joint motors: torques come from the gear springs
        # PyBullet's velocity motor, held at zero speed with a torque limit, is dry friction on the
        # output side of the gear; with a limit of zero it is switched off
        self.p.setJointMotorControlArray(cell.robot, cell.joint_idx, self.p.VELOCITY_CONTROL,
                                         targetVelocities=[0.0] * n,
                                         forces=[float(x) for x in d.link_friction[:n]], **self._c)
        for j in cell.joint_idx:
            self.p.changeDynamics(cell.robot, j, linearDamping=0.0, angularDamping=0.0,
                                  jointDamping=0.0, **self._c)
        self.external_force = None      # (link index, force vector in world), applied every step
        self.reset(cell.joints()[0])

    def inverse_dynamics(self, q, qd, qdd):
        return np.array(self.p.calculateInverseDynamics(self.cell.robot, list(map(float, q)),
                                                        list(map(float, qd)), list(map(float, qdd)),
                                                        **self._c))

    def reset(self, q):
        """Start at rest at q, with the gear springs pre-loaded against gravity."""
        q = np.asarray(q, dtype=float)
        self.cell.set_joints(q)
        z = np.zeros_like(q)
        g = self.inverse_dynamics(q, z, z)
        # motor angle: wound up against gravity, and across the gap on the flank that gravity loads
        self.theta = q + g / self.K + np.where(np.abs(g) > 1e-6, np.sign(g) * self.gap, 0.0)
        self.omega = z.copy()                # motor speed
        # gravity is carried by the feedforward when it is on, else by the integrator
        self.integ = z.copy() if self.d.feedforward else g.copy()
        self.tau_ff = g.copy()
        self.q_ref, self.qd_ref = q.copy(), z.copy()
        self._defl = (self.theta - q) if (self.d.feedforward and self.d.deflection_compensation) else 0.0
        self.tau_motor = g.copy()
        self.tau_link = g.copy()
        self.peak_motor = np.abs(g)
        self.saturated = False

    def set_reference(self, q_ref, qd_ref, qdd_ref):
        """Call at the servo's reference rate (it may be slower than step())."""
        self.q_ref = np.asarray(q_ref, dtype=float)
        self.qd_ref = np.asarray(qd_ref, dtype=float)
        if self.d.feedforward:
            rigid = self.inverse_dynamics(self.q_ref, self.qd_ref, qdd_ref)
            fric = self.fc * np.tanh(self.qd_ref / 0.01) + self.fv * self.qd_ref
            self.tau_ff = rigid + fric + self.Jm * np.asarray(qdd_ref, dtype=float)
            self._defl = (rigid / self.K + np.where(np.abs(rigid) > 1e-6, np.sign(rigid) * self.gap, 0.0)
                          if self.d.deflection_compensation else 0.0)
        else:
            self.tau_ff = np.zeros_like(self.q_ref)
            self._defl = 0.0

    def step(self):
        p, c, cell = self.p, self._c, self.cell
        st = p.getJointStates(cell.robot, cell.joint_idx, **c)
        q = np.array([x[0] for x in st])
        qd = np.array([x[1] for x in st])
        # servo: position loop -> velocity loop, on the motor encoder
        th_ref = self.q_ref + self._defl
        v_cmd = self.qd_ref + self.d.kp * (th_ref - self.theta)
        ev = v_cmd - self.omega
        tau = self.kv * ev + self.integ + (self.tau_ff if self.d.feedforward else 0.0)
        sat = np.abs(tau) > self.tau_max
        tau = np.clip(tau, -self.tau_max, self.tau_max)
        self.integ += np.where(sat, 0.0, self.ki * ev * self.dt)       # anti-windup
        self.saturated = self.saturated or bool(sat.any())
        # gearbox
        twist = self.theta - q
        wind = twist - np.clip(twist, -self.gap, self.gap)             # zero while the teeth are inside the gap
        tau_link = self.K * wind + np.where(wind != 0.0, self.D * (self.omega - qd), 0.0)
        fric = self.fc * np.tanh(self.omega / 0.01) + self.fv * self.omega
        self.omega += self.dt * (tau - tau_link - fric) / self.Jm
        self.theta += self.dt * self.omega
        p.setJointMotorControlArray(cell.robot, cell.joint_idx, p.TORQUE_CONTROL,
                                    forces=tau_link.tolist(), **c)
        if self.external_force is not None:
            link, f = self.external_force
            pos = p.getLinkState(cell.robot, link, **c)[4]
            p.applyExternalForce(cell.robot, link, list(map(float, f)), pos, p.WORLD_FRAME, **c)
        p.stepSimulation(**c)
        self.tau_motor, self.tau_link = tau, tau_link
        np.maximum(self.peak_motor, np.abs(tau), out=self.peak_motor)


def bidirectional_test(p0, p1, speed=0.010, stations=7, hold=1.5, overrun=0.010, accel=0.05,
                       arm="abb_irb2600", drive: DriveModel | None = None, rate=250.0) -> dict:
    """Drive the tool along the line p0 -> p1 and back, stopping at evenly spaced stations, and
    compare where it stands when it arrives from either side, as a laser interferometer test of
    a real arm does. Returns the reversal error (m) and the deviations while moving.
    Positions are in the robot base frame, the torch points down."""
    from .trajectory import plan_robot_motion
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0)); u = (p1 - p0) / L

    def leg(s0, s1):
        d_ = abs(s1 - s0); ta = min(speed / accel, np.sqrt(d_ / accel)); v = accel * ta
        tc = (d_ - accel * ta * ta) / v; T = 2 * ta + tc
        t = np.arange(0, T + hold, 1 / rate)
        d = np.where(t < ta, 0.5 * accel * t ** 2,
                     np.where(t < ta + tc, 0.5 * accel * ta ** 2 + v * (t - ta), d_ - 0.5 * accel * np.clip(T - t, 0, None) ** 2))
        return s0 + np.sign(s1 - s0) * np.clip(d, 0, d_)

    st_ = np.linspace(0, L, stations)
    stops = [-overrun] + list(st_) + [L + overrun] + list(st_[::-1]) + [-overrun]
    s, marks, n = [np.array([-overrun])], [], 1
    for a, b in zip(stops[:-1], stops[1:]):
        si = leg(a, b)[1:]
        s.append(si); n += len(si); marks.append(n - 1 - int(0.2 * rate))      # read 0.2 s before the hold ends
    s = np.concatenate(s); t = np.arange(len(s)) / rate
    traj = Trajectory(t=t, pos=p0 + np.outer(s, u), arc=np.zeros(len(t), bool), layer=np.zeros(len(t), int))
    cell = BulletCell(arm)
    try:
        plan = plan_robot_motion(traj, cell.arm, retime=False)
        if not plan.info["all_reachable"]:
            raise ValueError("the test line is out of reach")
        out, stats = cell.execute(plan, dynamics="flexible", drive=drive, dwell_settle=1e9)
    finally:
        cell.close()
    e = out.pos - plan.pos
    along = e @ u
    normal = np.linalg.norm(e - np.outer(along, u), axis=1)
    fwd, bwd = along[marks[0:stations]], along[marks[stations + 1:2 * stations + 1]][::-1]
    moving = np.abs(np.gradient(s, t)) > 0.5 * speed
    return dict(speed=speed, length=L, stations=stations,
                reversal_error_max=float(np.abs(fwd - bwd).max()), reversal_error_mean=float(np.abs(fwd - bwd).mean()),
                position_error_at_stations_max=float(max(np.abs(fwd).max(), np.abs(bwd).max())),
                straightness_while_moving_max=float(normal[moving].max()),
                lag_while_moving_max=float(np.abs(along[moving]).max()), peak_torque=stats.peak_torque)


@dataclass
class Chunk:
    """One piece of deposited bead: a box in part coordinates."""
    centre: np.ndarray
    half: np.ndarray
    yaw: float
    t_done: float
    layer: int
    body: int = -1


@dataclass
class ExecutionStats:
    max_tcp_error: float = 0.0
    rms_tcp_error: float = 0.0
    max_tcp_error_arc_on: float = 0.0
    max_joint_error_deg: float = 0.0
    peak_torque: list = field(default_factory=list)
    torque_limit: list = field(default_factory=list)
    peak_torque_fraction: float = 0.0
    sim_steps: int = 0
    dynamics: str = "ideal"
    torque_saturated: bool = False
    collisions: list = field(default_factory=list)
    ignored_pairs: list = field(default_factory=list)

    def as_dict(self):
        d = dict(self.__dict__)
        d["n_collisions"] = len(self.collisions)
        d["collisions"] = self.collisions[:20]
        return d


class BulletCell:
    """A robot, a pedestal with the build plate, and the growing part.

    part_frame: 4x4 transform from part coordinates (plate top at z = 0) to
    the robot base frame.
    """

    def __init__(self, arm: UrdfArm | str = "abb_irb2600", part_frame=None, gui=False,
                 plate_size=(0.30, 0.20, 0.012), time_step=1.0 / 240.0):
        p = self.p = _pb()
        self.arm = get_arm(arm) if isinstance(arm, str) else arm
        if not isinstance(self.arm, UrdfArm):
            raise TypeError("BulletCell needs an arm defined by a URDF (for example 'abb_irb2600')")
        self.part_frame = np.eye(4) if part_frame is None else np.asarray(part_frame, dtype=float)
        self.dt = time_step
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        c = dict(physicsClientId=self.cid)
        self._c = c
        p.setGravity(0, 0, -9.81, **c)
        p.setTimeStep(time_step, **c)
        self.floor = p.createMultiBody(0, p.createCollisionShape(p.GEOM_PLANE, **c),
                                       p.createVisualShape(p.GEOM_BOX, halfExtents=[3, 3, 0.001],
                                                           rgbaColor=[0.82, 0.83, 0.85, 1], **c),
                                       basePosition=[0, 0, 0], **c)
        base = self.arm.base
        self.robot = p.loadURDF(self.arm.urdf_path, basePosition=base[:3, 3].tolist(),
                                baseOrientation=_quat_from_matrix(base[:3, :3]).tolist(),
                                useFixedBase=True,
                                flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_INERTIA_FROM_FILE, **c)
        self.link_names = {-1: "base_link"}
        self.joint_idx = []
        name_to_idx = {}
        for i in range(p.getNumJoints(self.robot, **c)):
            info = p.getJointInfo(self.robot, i, **c)
            name_to_idx[info[1].decode()] = i
            self.link_names[i] = info[12].decode()
        self.joint_idx = [name_to_idx[n] for n in self.arm.joint_names]
        self.tcp_link = next(i for i, n in self.link_names.items() if n == self.arm.tip_link)
        # pedestal and build plate
        o = self.part_frame[:3, 3]
        q = _quat_from_matrix(self.part_frame[:3, :3]).tolist()
        sx, sy, sz = plate_size
        centre = self.part_frame @ np.array([0.0, 0.0, -sz / 2, 1.0])
        self.plate = p.createMultiBody(
            0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[sx / 2, sy / 2, sz / 2], **c),
            p.createVisualShape(p.GEOM_BOX, halfExtents=[sx / 2, sy / 2, sz / 2],
                                rgbaColor=[0.55, 0.57, 0.6, 1], **c),
            basePosition=centre[:3].tolist(), baseOrientation=q, **c)
        hp = max((o[2] - sz) / 2, 0.005)
        self.pedestal = p.createMultiBody(
            0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[sx / 2 - 0.02, sy / 2 - 0.02, hp], **c),
            p.createVisualShape(p.GEOM_BOX, halfExtents=[sx / 2 - 0.02, sy / 2 - 0.02, hp],
                                rgbaColor=[0.3, 0.32, 0.36, 1], **c),
            basePosition=[centre[0], centre[1], hp], baseOrientation=q, **c)
        self.plate_size = plate_size
        self.body_names = {self.floor: "floor", self.plate: "build plate", self.pedestal: "pedestal"}
        self.chunks: list[Chunk] = []
        self.set_joints(self.arm.q_home)
        self.ignored_pairs = self._disable_resting_contacts()

    # -------------------------------------------------------------- basics
    def close(self):
        try:
            self.p.disconnect(self.cid)
        except Exception:
            pass

    def set_joints(self, q):
        for i, v in zip(self.joint_idx, q):
            self.p.resetJointState(self.robot, i, float(v), 0.0, **self._c)

    def joints(self):
        st = self.p.getJointStates(self.robot, self.joint_idx, **self._c)
        return np.array([s[0] for s in st]), np.array([s[3] for s in st])

    def tcp_world(self):
        ls = self.p.getLinkState(self.robot, self.tcp_link, computeForwardKinematics=1, **self._c)
        return np.array(ls[4])

    def to_part(self, pw):
        R, o = self.part_frame[:3, :3], self.part_frame[:3, 3]
        return (np.asarray(pw) - o) @ R

    def _pair(self, cp):
        a = self.link_names.get(cp[3], str(cp[3]))
        if cp[2] == self.robot:
            return (a, self.link_names.get(cp[4], str(cp[4])))
        return (a, self.body_names.get(cp[2], "deposit"))

    def _disable_resting_contacts(self):
        """Pairs that touch at the home pose (neighbouring links whose
        collision hulls overlap, the torch on the flange, the base on the
        floor) are not collisions. Switch them off and report them."""
        p, c = self.p, self._c
        ignored = set()
        # links joined by a joint, directly or through massless frames, never collide
        parent = {i: p.getJointInfo(self.robot, i, **c)[16] for i in range(p.getNumJoints(self.robot, **c))}
        for i, par in parent.items():
            p.setCollisionFilterPair(self.robot, self.robot, i, par, 0, **c)
            if par in parent:
                p.setCollisionFilterPair(self.robot, self.robot, i, parent[par], 0, **c)
        p.performCollisionDetection(**c)
        for cp in p.getContactPoints(bodyA=self.robot, **c):
            if cp[8] > 0.0:
                continue
            ignored.add(self._pair(cp))
            p.setCollisionFilterPair(self.robot, cp[2], cp[3], cp[4], 0, **c)
        return sorted(ignored)

    def collisions(self, margin=0.0):
        """Current penetrating contacts of the robot as (link, other, depth)."""
        p, c = self.p, self._c
        p.performCollisionDetection(**c)
        out = []
        for cp in p.getContactPoints(bodyA=self.robot, **c):
            if cp[8] <= -margin:
                out.append((*self._pair(cp), float(-cp[8])))
        return out

    # ------------------------------------------------------------- deposit
    def plan_deposit(self, traj: Trajectory, bead_width, layer_height, chunk_length=0.01):
        """Cut the arc-on path into boxes of at most chunk_length."""
        self.clear_deposit()
        self.chunks = []
        arc = traj.arc[:-1]
        i, N = 0, len(traj.t) - 1
        while i < N:
            if not arc[i]:
                i += 1
                continue
            a = traj.pos[i]
            j = i
            d0 = None
            while j < N and arc[j] and traj.layer[j] == traj.layer[i]:
                seg = traj.pos[j + 1] - traj.pos[j]
                n = np.linalg.norm(seg)
                if n > 1e-9:
                    if d0 is None:
                        d0 = seg / n
                    elif (seg / n) @ d0 < np.cos(np.deg2rad(4.0)):
                        break
                    if np.linalg.norm(traj.pos[j + 1] - a) > chunk_length + 1e-9 and j > i:
                        break
                j += 1
            b = traj.pos[j]
            L = np.linalg.norm(b - a)
            if L > 1e-9:
                mid = 0.5 * (a + b)
                self.chunks.append(Chunk(
                    centre=np.array([mid[0], mid[1], mid[2] - layer_height / 2]),
                    half=np.array([L / 2 + 0.15 * bead_width, bead_width / 2, layer_height / 2]),
                    yaw=float(np.arctan2(b[1] - a[1], b[0] - a[0])), t_done=float(traj.t[j]),
                    layer=int(traj.layer[i])))
            i = max(j, i + 1)
        return self.chunks

    def clear_deposit(self):
        for ch in self.chunks:
            if ch.body >= 0:
                self.p.removeBody(ch.body, **self._c)
                ch.body = -1

    def deposit_until(self, t):
        """Create the bodies of every chunk finished by time t."""
        p, c = self.p, self._c
        Rp = self.part_frame[:3, :3]
        for ch in self.chunks:
            if ch.body >= 0 or ch.t_done > t:
                continue
            cy, sy = np.cos(ch.yaw), np.sin(ch.yaw)
            R = Rp @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
            pos = self.part_frame @ np.r_[ch.centre, 1.0]
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=ch.half.tolist(), **c)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=ch.half.tolist(),
                                      rgbaColor=[0.75, 0.75, 0.78, 1], **c)
            ch.body = p.createMultiBody(0, col, vis, basePosition=pos[:3].tolist(),
                                        baseOrientation=_quat_from_matrix(R).tolist(), **c)

    def colour_deposit(self, values, vmin, vmax, cmap="inferno"):
        """Colour the existing chunks by one value each (NaN = leave grey)."""
        import matplotlib
        cm = matplotlib.colormaps[cmap]
        for ch, v in zip(self.chunks, values):
            if ch.body < 0 or not np.isfinite(v):
                continue
            rgba = list(cm(float(np.clip((v - vmin) / (vmax - vmin), 0, 1))))
            self.p.changeVisualShape(ch.body, -1, rgbaColor=rgba[:3] + [1.0], **self._c)

    # ------------------------------------------------------------ dynamics
    def execute(self, traj: Trajectory, bead_width=None, layer_height=None, kp=0.3, kd=1.0,
                dwell_settle=0.5, check_every=1, dynamics="ideal",
                drive: DriveModel | None = None) -> tuple[Trajectory, ExecutionStats]:
        """Run the joint trajectory through the motors and return the motion
        the arm actually performed, with tracking and collision statistics.

        dynamics="ideal": PyBullet's built-in position motors on rigid joints.
        dynamics="flexible": elastic gearboxes, motor friction and a cascaded
        servo on the motor encoder (see DriveModel).

        Long stand-stills (interpass dwells) are simulated for dwell_settle
        seconds and then skipped; the clock still advances by the full dwell.
        """
        if dynamics == "flexible":
            return self._execute_flexible(traj, bead_width, layer_height, dwell_settle, drive)
        if dynamics != "ideal":
            raise ValueError("dynamics must be 'ideal' or 'flexible'")
        if traj.q is None:
            raise ValueError("trajectory has no joint solution; run plan_robot_motion first")
        p, c = self.p, self._c
        p.setTimeStep(self.dt, **c)
        if bead_width is not None:
            self.plan_deposit(traj, bead_width, layer_height)
        N = len(traj.t)
        Q = traj.q
        eff = np.where(self.arm.effort > 0, self.arm.effort, 1e4)
        self.set_joints(Q[0])
        q_act = np.zeros_like(Q)
        tcp = np.zeros((N, 3))
        q_act[0] = Q[0]
        tcp[0] = self.to_part(self.tcp_world())
        peak = np.zeros(self.arm.n)
        stats = ExecutionStats(torque_limit=eff.tolist(), ignored_pairs=[list(x) for x in self.ignored_pairs])
        seen = set()
        steps = 0
        for i in range(N - 1):
            dti = traj.t[i + 1] - traj.t[i]
            if dti <= 0:
                q_act[i + 1], tcp[i + 1] = q_act[i], tcp[i]
                continue
            still = np.allclose(Q[i + 1], Q[i])
            sim_t = min(dti, dwell_settle) if still else dti
            n = max(1, int(round(sim_t / self.dt)))
            qd = (Q[i + 1] - Q[i]) / dti
            for k in range(1, n + 1):
                s = k / n if not still else 1.0
                p.setJointMotorControlArray(
                    self.robot, self.joint_idx, p.POSITION_CONTROL,
                    targetPositions=(Q[i] + s * (Q[i + 1] - Q[i])).tolist(),
                    targetVelocities=qd.tolist(), forces=eff.tolist(),
                    positionGains=[kp] * self.arm.n, velocityGains=[kd] * self.arm.n, **c)
                p.stepSimulation(**c)
            steps += n
            qa, tau = self.joints()
            q_act[i + 1] = qa
            tcp[i + 1] = self.to_part(self.tcp_world())
            np.maximum(peak, np.abs(tau), out=peak)
            if self.chunks:
                self.deposit_until(traj.t[i + 1])
            if (i + 1) % check_every == 0:
                for cp in p.getContactPoints(bodyA=self.robot, **c):
                    # a real contact either penetrates or carries load (the
                    # solver keeps a blocked arm at the surface, depth ~ 0)
                    if cp[8] < -1e-4 or cp[9] > 1.0:
                        pair = self._pair(cp)
                        if pair not in seen:
                            seen.add(pair)
                            stats.collisions.append(dict(t=float(traj.t[i + 1]), link=pair[0], other=pair[1],
                                                         depth=float(-cp[8]), force=float(cp[9]),
                                                         layer=int(traj.layer[i + 1])))
        err = np.linalg.norm(tcp - traj.pos, axis=1)
        arc = np.r_[traj.arc[:-1], False] | np.r_[False, traj.arc[:-1]]
        stats.max_tcp_error = float(err.max())
        stats.rms_tcp_error = float(np.sqrt((err ** 2).mean()))
        stats.max_tcp_error_arc_on = float(err[arc].max()) if arc.any() else 0.0
        stats.max_joint_error_deg = float(np.degrees(np.abs(q_act - Q).max()))
        stats.peak_torque = peak.tolist()
        stats.peak_torque_fraction = float((peak / eff).max())
        stats.sim_steps = steps
        out = Trajectory(t=traj.t.copy(), pos=tcp, arc=traj.arc.copy(), layer=traj.layer.copy(),
                         q=q_act, reachable=traj.reachable, info=dict(traj.info))
        out.info.update(executed_by="pybullet", max_tcp_error=stats.max_tcp_error,
                        max_tcp_error_arc_on=stats.max_tcp_error_arc_on)
        return out, stats

    def _execute_flexible(self, traj, bead_width, layer_height, dwell_settle, drive):
        if traj.q is None:
            raise ValueError("trajectory has no joint solution; run plan_robot_motion first")
        p, c = self.p, self._c
        if bead_width is not None:
            self.plan_deposit(traj, bead_width, layer_height)
        ctl = FlexibleJointController(self, drive)
        N = len(traj.t)
        Q = traj.q
        ctl.reset(Q[0])
        q_act = np.zeros_like(Q)
        tcp = np.zeros((N, 3))
        q_act[0] = Q[0]
        tcp[0] = self.to_part(self.tcp_world())
        stats = ExecutionStats(torque_limit=ctl.tau_max.tolist(), dynamics="flexible",
                               ignored_pairs=[list(x) for x in self.ignored_pairs])
        seen = set()
        steps = 0
        # joint velocity and acceleration of the reference, by finite differences
        tt = traj.t
        Qd = np.zeros_like(Q)
        dtv = np.diff(tt)
        ok = dtv > 0
        Qd[:-1][ok] = (np.diff(Q, axis=0)[ok]) / dtv[ok, None]
        for i in range(N - 1):
            dti = tt[i + 1] - tt[i]
            if dti <= 0:
                q_act[i + 1], tcp[i + 1] = q_act[i], tcp[i]
                continue
            still = np.allclose(Q[i + 1], Q[i])
            sim_t = min(dti, dwell_settle) if still else dti
            n = max(1, int(round(sim_t / ctl.dt)))
            qd = Qd[i]
            qdd = (Qd[i + 1] - Qd[i]) / dti if i + 1 < N - 1 else np.zeros(self.arm.n)
            qdd = np.clip(qdd, -20.0, 20.0)
            for k in range(1, n + 1):
                s = 1.0 if still else k / n
                if k == 1 or k % 4 == 0:
                    ctl.set_reference(Q[i] + s * (Q[i + 1] - Q[i]), qd, qdd)
                else:
                    ctl.q_ref = Q[i] + s * (Q[i + 1] - Q[i])
                ctl.step()
            steps += n
            q_act[i + 1] = self.joints()[0]
            tcp[i + 1] = self.to_part(self.tcp_world())
            if self.chunks:
                self.deposit_until(tt[i + 1])
            for cp in p.getContactPoints(bodyA=self.robot, **c):
                if cp[8] < -1e-4 or cp[9] > 1.0:
                    pair = self._pair(cp)
                    if pair not in seen:
                        seen.add(pair)
                        stats.collisions.append(dict(t=float(tt[i + 1]), link=pair[0], other=pair[1],
                                                     depth=float(-cp[8]), force=float(cp[9]),
                                                     layer=int(traj.layer[i + 1])))
        err = np.linalg.norm(tcp - traj.pos, axis=1)
        arc = np.r_[traj.arc[:-1], False] | np.r_[False, traj.arc[:-1]]
        stats.max_tcp_error = float(err.max())
        stats.rms_tcp_error = float(np.sqrt((err ** 2).mean()))
        stats.max_tcp_error_arc_on = float(err[arc].max()) if arc.any() else 0.0
        stats.max_joint_error_deg = float(np.degrees(np.abs(q_act - Q).max()))
        stats.peak_torque = ctl.peak_motor.tolist()
        stats.peak_torque_fraction = float((ctl.peak_motor / ctl.tau_max).max())
        stats.torque_saturated = ctl.saturated
        stats.sim_steps = steps
        p.setTimeStep(self.dt, **c)
        out = Trajectory(t=tt.copy(), pos=tcp, arc=traj.arc.copy(), layer=traj.layer.copy(),
                         q=q_act, reachable=traj.reachable, info=dict(traj.info))
        out.info.update(executed_by="pybullet (flexible joints)", max_tcp_error=stats.max_tcp_error,
                        max_tcp_error_arc_on=stats.max_tcp_error_arc_on)
        return out, stats

    # ----------------------------------------------------------- rendering
    def render(self, width=640, height=480, target=None, distance=3.1, yaw=50.0, pitch=-18.0, fov=42.0):
        """Off-screen RGB image (software renderer, works headless)."""
        p, c = self.p, self._c
        if target is None:
            o = self.part_frame[:3, 3]
            b = self.arm.base[:3, 3]
            target = [0.5 * (o[0] + b[0]), 0.5 * (o[1] + b[1]), b[2] + 0.72]
        view = p.computeViewMatrixFromYawPitchRoll(list(target), distance, yaw, pitch, 0, 2, **c)
        proj = p.computeProjectionMatrixFOV(fov, width / height, 0.02, 20.0, **c)
        img = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER,
                               shadow=0, **c)
        return np.reshape(np.asarray(img[2], dtype=np.uint8), (height, width, 4))[:, :, :3]

    def render_pair(self, width=560, height=440):
        """Overview of the cell next to a close-up of the part."""
        done = [ch for ch in self.chunks if ch.body >= 0] or self.chunks
        if done:
            lo = np.min([ch.centre - ch.half.max() for ch in done], axis=0)
            hi = np.max([ch.centre + ch.half.max() for ch in done], axis=0)
        else:
            lo, hi = np.array([-0.05, -0.05, 0.0]), np.array([0.05, 0.05, 0.02])
        mid = self.part_frame @ np.r_[0.5 * (lo + hi), 1.0]
        ext = float(np.linalg.norm(hi[:2] - lo[:2]))
        a = self.render(width, height)
        b = self.render(width, height, target=mid[:3].tolist(), distance=1.9 * ext + 0.22,
                        yaw=30.0, pitch=-24.0, fov=40.0)
        return np.concatenate([a, b], axis=1)
