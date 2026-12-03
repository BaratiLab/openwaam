"""Serial-arm kinematics: forward kinematics, Jacobian, damped least-squares IK.

Standard Denavit-Hartenberg convention:
    T_i = Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def translate(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def torch_tool(length=0.35, angle=np.deg2rad(22.0), offset_x=0.0):
    """Flange -> wire-tip transform for a goose-neck torch: the torch body
    leaves the flange along z, bends by `angle` about y, and the wire tip
    sits `length` further on. Tool z is the wire direction."""
    return translate(offset_x, 0, 0) @ rot_y(angle) @ translate(0, 0, length)


@dataclass
class SerialArm:
    """Serial arm defined by standard Denavit-Hartenberg parameters, with joint limits, a base and a tool transform."""
    name: str
    a: np.ndarray
    alpha: np.ndarray
    d: np.ndarray
    offset: np.ndarray
    q_min: np.ndarray
    q_max: np.ndarray
    qd_max: np.ndarray                      # rad/s
    base: np.ndarray = field(default_factory=lambda: np.eye(4))
    tool: np.ndarray = field(default_factory=lambda: np.eye(4))
    q_home: np.ndarray | None = None

    def __post_init__(self):
        for n in ("a", "alpha", "d", "offset", "q_min", "q_max", "qd_max"):
            setattr(self, n, np.asarray(getattr(self, n), dtype=float))
        if self.q_home is None:
            self.q_home = 0.5 * (self.q_min + self.q_max)
        self.q_home = np.asarray(self.q_home, dtype=float)

    @property
    def n(self):
        return len(self.q_min)

    # ----------------------------------------------------------- forward
    def frames(self, q):
        """World transforms of the base, every joint frame, and the tool tip
        (n + 2 matrices)."""
        T = self.base.copy()
        out = [T.copy()]
        for i in range(self.n):
            th = q[i] + self.offset[i]
            ct, st = np.cos(th), np.sin(th)
            ca, sa = np.cos(self.alpha[i]), np.sin(self.alpha[i])
            A = np.array([[ct, -st * ca, st * sa, self.a[i] * ct],
                          [st, ct * ca, -ct * sa, self.a[i] * st],
                          [0, sa, ca, self.d[i]],
                          [0, 0, 0, 1.0]])
            T = T @ A
            out.append(T.copy())
        out.append(T @ self.tool)
        return out

    def fk(self, q):
        return self.frames(q)[-1]

    def joint_axes(self, fr):
        """World origin and axis of every joint, from the output of frames()."""
        return [(fr[i][:3, 3], fr[i][:3, 2]) for i in range(self.n)]

    def jacobian(self, q):
        """6 x n geometric Jacobian of the tool tip in world coordinates."""
        fr = self.frames(q)
        p = fr[-1][:3, 3]
        J = np.zeros((6, self.n))
        for i, (o, z) in enumerate(self.joint_axes(fr)):
            J[:3, i] = np.cross(z, p - o)
            J[3:, i] = z
        return J

    def manipulability(self, q):
        J = self.jacobian(q)
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    # ----------------------------------------------------------- inverse
    def ik(self, p, axis=None, R=None, q0=None, tol=1e-5, max_iter=200, damping=1e-2,
           null_gain=0.05):
        """Solve for joint angles placing the tool tip at p.

        axis: desired direction of the tool z axis (5-DOF task: rotation
              about the wire is left free, which is what an arc torch needs).
        R:    full 3x3 orientation instead (6-DOF task).
        Returns (q, ok). The free null space is used to stay near mid-range.
        """
        q = np.array(self.q_home if q0 is None else q0, dtype=float)
        p = np.asarray(p, dtype=float)
        if axis is not None:
            axis = np.asarray(axis, dtype=float)
            axis = axis / np.linalg.norm(axis)
        q_mid = 0.5 * (self.q_min + self.q_max)
        q_rng = self.q_max - self.q_min
        ok = False
        for _ in range(max_iter):
            T = self.fk(q)
            J = self.jacobian(q)
            ep = p - T[:3, 3]
            if R is not None:
                Re = R @ T[:3, :3].T
                w = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
                e = np.r_[ep, w]
                Jt = J
            elif axis is not None:
                zc = T[:3, 2]
                w = np.cross(zc, axis)
                if np.dot(zc, axis) < 0:          # more than 90 degrees off
                    nw = np.linalg.norm(w)
                    w = w / nw if nw > 1e-9 else T[:3, 0]
                xb, yb = T[:3, 0], T[:3, 1]
                e = np.r_[ep, xb @ w, yb @ w]
                Jt = np.vstack([J[:3], xb @ J[3:], yb @ J[3:]])
            else:
                e = ep
                Jt = J[:3]
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 10 * tol:
                ok = True
                break
            JJt = Jt @ Jt.T + damping ** 2 * np.eye(Jt.shape[0])
            Jp = Jt.T @ np.linalg.inv(JJt)
            dq = Jp @ e
            dq += null_gain * (np.eye(self.n) - Jp @ Jt) @ ((q_mid - q) / q_rng)
            m = np.abs(dq).max()
            if m > 0.3:
                dq *= 0.3 / m
            q = np.clip(q + dq, self.q_min, self.q_max)
        return q, ok

    def ik_restarts(self, p, axis=None, R=None, q0=None, n_restarts=20, seed=0, **kw):
        q, ok = self.ik(p, axis=axis, R=R, q0=q0, **kw)
        if ok:
            return q, ok
        rng = np.random.default_rng(seed)
        for _ in range(n_restarts):
            qs = self.q_min + rng.random(self.n) * (self.q_max - self.q_min)
            q, ok = self.ik(p, axis=axis, R=R, q0=qs, **kw)
            if ok:
                return q, ok
        return q, False

    def joint_positions(self, q):
        """(n + 2, 3) points for drawing the arm as a stick figure."""
        return np.array([T[:3, 3] for T in self.frames(q)])


def _rpy(r, p, y):
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def _axis_rotation(axis, q):
    x, y, z = axis
    c, s = np.cos(q), np.sin(q)
    C = 1 - c
    T = np.eye(4)
    T[:3, :3] = [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                 [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                 [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]
    return T


class UrdfArm(SerialArm):
    """Serial arm read from a URDF file: the chain of revolute joints from
    the root link to `tip_link`. Fixed joints are folded into the chain, so
    the kinematics are exactly those a physics engine builds from the same
    file. Shares inverse kinematics and the rest of the interface with
    SerialArm."""

    def __init__(self, urdf_path, tip_link="tcp", name=None, q_home=None, base=None):
        import xml.etree.ElementTree as ET
        from pathlib import Path
        self.urdf_path = str(Path(urdf_path).resolve())
        root = ET.parse(self.urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain = []
        link = tip_link
        if link not in by_child:
            raise ValueError(f"link {tip_link!r} not found in {urdf_path}")
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()
        self.root_link = link
        self.tip_link = tip_link
        self.joint_names, self._pre, self._axis = [], [], []
        lo, hi, vel, eff = [], [], [], []
        pending = np.eye(4)
        for j in chain:
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            pending = pending @ translate(*xyz) @ _rpy(*rpy)
            if j.get("type") in ("revolute", "continuous"):
                ax = np.array([float(v) for v in j.find("axis").get("xyz").split()])
                lim = j.find("limit")
                self.joint_names.append(j.get("name"))
                self._pre.append(pending)
                self._axis.append(ax / np.linalg.norm(ax))
                lo.append(float(lim.get("lower", -2 * np.pi)))
                hi.append(float(lim.get("upper", 2 * np.pi)))
                vel.append(float(lim.get("velocity", 3.0)))
                eff.append(float(lim.get("effort", 0.0)))
                pending = np.eye(4)
            elif j.get("type") != "fixed":
                raise ValueError(f"unsupported joint type {j.get('type')!r} in the chain")
        self.name = name or root.get("name", "urdf arm")
        self.q_min, self.q_max = np.array(lo), np.array(hi)
        self.qd_max, self.effort = np.array(vel), np.array(eff)
        self.tool = pending                      # fixed transforms after the last joint
        # the mounting flange (a link named tool0, as in ROS-Industrial models) and what hangs on it:
        # robot languages want the tool as a frame and a load relative to the flange
        self.flange_tool = self.tool_mass = self.tool_cog = None
        names = [j.find("child").get("link") for j in chain]
        if "tool0" in names:
            k = names.index("tool0")
            T, m, mc = np.eye(4), 0.0, np.zeros(3)
            links = {l.get("name"): l for l in root.findall("link")}
            for j in chain[k + 1:]:
                o = j.find("origin")
                xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
                rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
                T = T @ translate(*xyz) @ _rpy(*rpy)
                inert = links[j.find("child").get("link")].find("inertial")
                if inert is not None and float(inert.find("mass").get("value")) > 0.01:
                    mi = float(inert.find("mass").get("value"))
                    io = inert.find("origin")
                    c = np.array([float(v) for v in (io.get("xyz", "0 0 0") if io is not None else "0 0 0").split()])
                    m += mi; mc += mi * (T[:3, :3] @ c + T[:3, 3])
            self.flange_tool = T
            if m > 0:
                self.tool_mass, self.tool_cog = m, mc / m
        self.base = np.eye(4) if base is None else np.asarray(base, dtype=float)
        self.q_home = 0.5 * (self.q_min + self.q_max) if q_home is None else np.asarray(q_home, dtype=float)
        self.a = self.alpha = self.d = self.offset = None

    def frames(self, q):
        """Base, the frame of every moving link, and the tool tip."""
        T = self.base.copy()
        out = [T.copy()]
        for i in range(self.n):
            T = T @ self._pre[i] @ _axis_rotation(self._axis[i], q[i])
            out.append(T.copy())
        out.append(T @ self.tool)
        return out

    def joint_axes(self, fr):
        return [(fr[i + 1][:3, 3], fr[i + 1][:3, :3] @ self._axis[i]) for i in range(self.n)]


def data_path(*parts):
    """Path of a file bundled in openwaam/robot/data."""
    from pathlib import Path
    return Path(__file__).parent.joinpath("data", *parts)


def _abb_irb2600():
    return UrdfArm(data_path("abb_irb2600", "irb2600_12_165_torch.urdf"), tip_link="tcp",
                   name="ABB IRB 2600-12/1.65", q_home=_deg(0, 15, 15, 0, 38, 0))


def _deg(*v):
    return np.deg2rad(np.array(v, dtype=float))


def _ur10e():
    # DH parameters as published by Universal Robots for the UR10e
    return SerialArm(
        name="UR10e",
        a=[0, -0.6127, -0.57155, 0, 0, 0],
        alpha=[np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0],
        d=[0.1807, 0, 0, 0.17415, 0.11985, 0.11655],
        offset=[0, 0, 0, 0, 0, 0],
        q_min=_deg(-360, -360, -360, -360, -360, -360),
        q_max=_deg(360, 360, 360, 360, 360, 360),
        qd_max=_deg(120, 120, 180, 180, 180, 180),
        q_home=_deg(0, -90, -90, -90, 90, 0),
    )


def _generic_6r():
    # Generic 1.65 m-class industrial arm with a spherical wrist. Link lengths
    # are in the range of common 12-20 kg welding robots; it is not a model of
    # any specific product. Replace with your robot's DH table.
    return SerialArm(
        name="generic 6R, 1.65 m reach",
        a=[0.150, 0.700, 0.115, 0, 0, 0],
        alpha=[-np.pi / 2, 0, -np.pi / 2, np.pi / 2, -np.pi / 2, 0],
        d=[0.445, 0, 0, 0.795, 0, 0.085],
        offset=[0, -np.pi / 2, 0, 0, 0, 0],
        q_min=_deg(-180, -95, -180, -400, -120, -400),
        q_max=_deg(180, 155, 75, 400, 120, 400),
        qd_max=_deg(175, 175, 175, 360, 360, 500),
        q_home=_deg(0, 20, 10, 0, 60, 0),
    )


ARMS = {"abb_irb2600": _abb_irb2600, "ur10e": _ur10e, "generic_6r": _generic_6r}


def get_arm(name: str, base=None, tool=None) -> SerialArm:
    """Create one of the built-in arms: ``abb_irb2600``, ``ur10e`` or ``generic_6r``."""
    try:
        arm = ARMS[name.lower()]()
    except KeyError:
        raise KeyError(f"unknown arm {name!r}; available: {sorted(ARMS)}") from None
    if base is not None:
        arm.base = np.asarray(base, dtype=float)
    if isinstance(arm, UrdfArm):
        if tool is not None:
            raise ValueError(f"{arm.name} takes its torch from the URDF; edit the URDF to change it")
    else:
        arm.tool = torch_tool() if tool is None else np.asarray(tool, dtype=float)
    return arm
