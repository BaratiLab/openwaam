"""Robot dynamics: the IRB 2600-12/1.65 model against ABB's published figures.

Published (ABB product specification 3HAC035959-001 and data sheet):
  weight 272 kg; reach 1.653 m to the centre of axis 5; axis ranges and maximum speeds;
  ISO 9283 at rated load (12 kg), 1.6 m/s, all axes moving: path accuracy AT 0.60 mm
  (0.55-0.68 over the family), path repeatability RT 0.14 mm, pose repeatability RP 0.04 mm,
  pose stabilisation time PSt 0.02 s to within 0.2 mm (0.00-0.09 s over the family);
  loads on the foundation, floor mounted: torque about the vertical +-1120 N m in operation and
  +-3050 N m in an emergency stop, tilting torque +-3360 / +-7690 N m, vertical force 2750 N.
What the model can be compared with: geometry and limits, the vertical force, the tilting torque
at rest, the drive torques it allows, and an ISO-style straight line at 1.6 m/s followed by a stop.
Repeatability cannot be compared: the model is deterministic and has no backlash.
"""
import json, sys
import numpy as np
from openwaam.robot.bullet import BulletCell, DriveModel, FlexibleJointController
from openwaam.robot.trajectory import Trajectory, plan_robot_motion

SPEC = dict(weight=272.0, reach=1.653, AT=0.60e-3, AT_range=(0.55e-3, 0.68e-3), RT=0.14e-3, RP=0.04e-3,
            PSt=0.02, PSt_range=(0.0, 0.09), band=0.2e-3, speed=1.6, load=12.0,
            ranges_deg=[(-180, 180), (-95, 155), (-180, 75), (-400, 400), (-120, 120), (-400, 400)],
            speeds_deg=[175, 175, 175, 360, 360, 500],
            Mz=(1120.0, 3050.0), Mxy=(3360.0, 7690.0), Fz=2750.0)
RATE = 500.0


def line(p0, p1, v, a, settle=0.6):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    ta = v / a
    if a * ta * ta > L:                      # never reaches v
        ta = np.sqrt(L / a); v = a * ta
    tc = (L - a * ta * ta) / v
    T = 2 * ta + tc
    t = np.arange(0.0, T + settle + 0.5 / RATE, 1.0 / RATE)
    s = np.where(t < ta, 0.5 * a * t ** 2, np.where(t < ta + tc, 0.5 * a * ta ** 2 + v * (t - ta),
                                                    L - 0.5 * a * np.clip(T - t, 0, None) ** 2))
    s = np.clip(s, 0, L)
    pos = p0 + np.outer(s / L, p1 - p0)
    n = len(t)
    return Trajectory(t=t, pos=pos, arc=np.zeros(n, bool), layer=np.zeros(n, int)), T, v


def set_payload(cell, mass):
    p = cell.p
    torch = next(i for i, n in cell.link_names.items() if n == "torch")
    m0 = p.getDynamicsInfo(cell.robot, torch, **cell._c)
    p.changeDynamics(cell.robot, torch, mass=mass, localInertiaDiagonal=[x * mass / m0[0] for x in m0[2]], **cell._c)


def run_line(v, a, load, drive=None):
    cell = BulletCell("abb_irb2600")
    try:
        set_payload(cell, load)
        p0, p1 = np.array([0.80, -0.40, 0.20]), np.array([1.15, 0.40, 0.60])       # inclined, 0.96 m; axes 1, 2, 3 and 5 move
        traj, T, vtop = line(p0, p1, v, a)
        plan = plan_robot_motion(traj, cell.arm, retime=False)
        assert plan.info["all_reachable"]
        out, st = cell.execute(plan, dynamics="flexible", drive=drive, dwell_settle=10.0)
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        e = out.pos - plan.pos
        along = e @ u
        normal = np.linalg.norm(e - np.outer(along, u), axis=1)
        t = plan.t
        moving = t <= T
        err = np.linalg.norm(e, axis=1)
        after = t > T
        outside = np.where(after & (err > SPEC["band"]))[0]
        pst = float(t[outside[-1]] - T + 1.0 / RATE) if len(outside) else 0.0
        return dict(speed=float(vtop), accel=a, load=load, duration=float(T),
                    path_deviation_max=float(normal[moving].max()), lag_max=float(np.abs(along[moving]).max()),
                    overshoot=float(err[after].max()), stabilisation_time=pst, final_error=float(err[-1]),
                    peak_torque=st.peak_torque, torque_limit=st.torque_limit, saturated=bool(st.torque_saturated),
                    max_joint_speed_fraction=float(plan.info["max_joint_speed_fraction"]))
    finally:
        cell.close()


def statics_and_limits():
    cell = BulletCell("abb_irb2600")
    p, c = cell.p, cell._c
    try:
        arm = cell.arm
        names = cell.link_names
        mass = {n: p.getDynamicsInfo(cell.robot, i, **c)[0] for i, n in names.items()}
        import re
        urdf = open(arm.urdf_path).read()
        base_mass = float(re.search(r'<link name="base_link">.*?<mass value="([0-9.]+)"', urdf, re.S).group(1))   # PyBullet zeroes a fixed base
        arm_mass = base_mass + sum(m for n, m in mass.items() if n not in ("torch", "tcp", "tool0", "base_link"))
        l5 = next(i for i, n in names.items() if n == "link_5")
        base_com = np.array(p.getBasePositionAndOrientation(cell.robot, **c)[0])
        base = base_com - np.array(p.getDynamicsInfo(cell.robot, -1, **c)[3])        # link frame: on axis 1
        best = (0, None)
        for q2 in np.radians(np.arange(-95, 156, 2.5)):
            for q3 in np.radians(np.arange(-155, 76, 2.5)):
                q = np.array([0, q2, q3, 0, 0, 0.0])
                if np.any(q < arm.q_min) or np.any(q > arm.q_max):
                    continue
                cell.set_joints(q)
                r = np.hypot(*(np.array(p.getLinkState(cell.robot, l5, **c)[4])[:2] - base[:2]))
                if r > best[0]:
                    best = (r, q)
        reach, q_out = best
        # tilting torque about the base at rest, arm stretched, rated load
        set_payload(cell, SPEC["load"])
        cell.set_joints(q_out)
        M = np.zeros(3); W = 0.0
        for i, n in names.items():
            m = base_mass if i == -1 else p.getDynamicsInfo(cell.robot, i, **c)[0]
            com = base_com if i == -1 else np.array(p.getLinkState(cell.robot, i, **c)[0])
            M += np.cross(com - base, [0, 0, -9.81 * m]); W += 9.81 * m
        ctl = FlexibleJointController(cell)
        g = ctl.inverse_dynamics(q_out, np.zeros(6), np.zeros(6))
        return dict(arm_mass=float(arm_mass), tool_mass=float(mass["torch"]), reach=float(reach),
                    ranges_deg=np.degrees(np.c_[arm.q_min, arm.q_max]).round(1).tolist(),
                    speeds_deg=np.degrees(arm.qd_max).round(1).tolist(), torque_limit=arm.effort.tolist(),
                    vertical_force_rated_load=float(W), tilting_torque_static=float(np.hypot(M[0], M[1])),
                    gravity_torque_stretched=np.abs(g).round(1).tolist())
    finally:
        cell.close()


if __name__ == "__main__":
    out = dict(spec=SPEC, model=statics_and_limits(), lines=[])
    for v, a, load in ((1.6, 5.0, 12.0), (1.6, 10.0, 12.0), (1.6, 15.0, 12.0), (1.6, 20.0, 12.0), (1.6, 10.0, 7.0), (0.25, 5.0, 12.0), (0.008, 0.5, 7.0)):
        r = run_line(v, a, load); out["lines"].append(r)
        print(f"v={r['speed']:.3f} a={a} load={load}: deviation {1e3*r['path_deviation_max']:.3f} mm, lag {1e3*r['lag_max']:.2f} mm, "
              f"overshoot {1e3*r['overshoot']:.3f} mm, PSt {r['stabilisation_time']:.3f} s, peak torque {np.round(r['peak_torque'])}, sat {r['saturated']}", flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "robot_iso.json", "w"), indent=1)
    m = out["model"]
    print(m)

    # figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = [r for r in out["lines"] if r["speed"] > 1.5 and r["load"] == 12.0]
    a = [r["accel"] for r in L]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    A = ax[0]
    A.axhspan(1e3 * SPEC["AT_range"][0], 1e3 * SPEC["AT_range"][1], color="#FFB627", alpha=0.35, label="ABB: path accuracy AT, 0.55-0.68 mm")
    A.semilogy(a, [1e3 * r["path_deviation_max"] for r in L], "o-", color="#14181F", label="model: largest deviation from the line")
    A.set_xlabel("acceleration along the line (m/s$^2$)"); A.set_ylabel("mm"); A.set_title("(a) straight line at 1.6 m/s, 12 kg"); A.legend(fontsize=7)
    A = ax[1]
    A.axhspan(SPEC["PSt_range"][0], SPEC["PSt_range"][1], color="#FFB627", alpha=0.35, label="ABB: stabilisation time, 0.00-0.09 s")
    A.axhline(SPEC["PSt"], color="#F2681F", lw=1.2, ls="--", label="ABB, this variant: 0.02 s")
    A.plot(a, [r["stabilisation_time"] for r in L], "o-", color="#14181F", label="model: time to stay within 0.2 mm")
    A.set_xlabel("acceleration along the line (m/s$^2$)"); A.set_ylabel("s"); A.set_title("(b) settling after the stop"); A.legend(fontsize=7)
    A = ax[2]
    x = np.arange(6); r10 = next(r for r in L if r["accel"] == 10.0)
    A.bar(x - 0.2, m["torque_limit"], 0.4, color="#5B6672", label="model: torque limit")
    A.bar(x + 0.2, r10["peak_torque"], 0.4, color="#F2681F", label="model: peak in the 10 m/s$^2$ line")
    A.plot([-0.45, 0.45], [SPEC["Mz"][0]] * 2, color="k", lw=2, label="ABB: base torque about axis 1, in operation")
    A.plot([-0.45, 0.45], [SPEC["Mz"][1]] * 2, color="k", lw=2, ls=":", label="ABB: the same, emergency stop")
    A.set_yscale("log"); A.set_xticks(x); A.set_xticklabels([f"axis {i+1}" for i in x]); A.set_ylabel("N m"); A.set_title("(c) drive torques"); A.legend(fontsize=6.5)
    for a_ in ax: a_.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(sys.argv[2] if len(sys.argv) > 2 else "robot_validation.png", dpi=170)
