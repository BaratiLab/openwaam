"""Program export: ABB RAPID, generic G-code, joint-space CSV.

The generated programs have been checked for syntax, for the names they declare and against
the planned path (examples/validation_programs), but they have NOT been run on a controller.
Check tool data, work-object frames, weld data and reach on your own cell before running anything.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .toolpath import Dwell, Segment, Toolpath


def _quat(R):
    """Unit quaternion [w, x, y, z] of a rotation matrix, w >= 0."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        k = int(np.argmax(np.diag(R)))
        a, b = (k + 1) % 3, (k + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[k, k] - R[a, a] - R[b, b])
        v = [0.0, 0.0, 0.0]
        v[k], v[a], v[b] = 0.25 * s, (R[a, k] + R[k, a]) / s, (R[b, k] + R[k, b]) / s
        q = [(R[b, a] - R[a, b]) / s] + v
    q = np.array(q) / np.linalg.norm(q)
    return -q if q[0] < 0 else q


def _q(q):
    return "[" + ",".join(f"{x:.6f}" for x in q) + "]"


def abb_configuration(q, arm=None):
    """ABB confdata [cf1, cf4, cf6, cfx] of a joint solution of a six-axis arm (angles in rad).

    cf1, cf4 and cf6 are the quarter turns of axes 1, 4 and 6 (0 is 0 to 90 degrees, -1 is -90 to 0).
    cfx is built from three signs: wrist centre behind axis 1 (+4), wrist centre behind the lower
    arm (+2), axis 5 negative (+1). "In front of the lower arm" is taken as the side the wrist is
    on with every axis at zero. The two wrist-centre tests need the arm; without it, in front is
    assumed. This follows ABB's description of confdata and has not been checked on a controller.
    """
    d = np.degrees(np.asarray(q, dtype=float))
    cf = [int(np.floor(d[k] / 90.0)) for k in (0, 3, 5)]
    cfx = 1 if d[4] < 0 else 0
    if arm is not None:
        fr = arm.frames(q)
        base, wrist = fr[1], fr[5][:3, 3]                 # axis-1 frame and the origin of axis 5
        heading = base[:3, :3] @ np.array([1.0, 0.0, 0.0])
        if (wrist - base[:3, 3]) @ heading < 0:
            cfx += 4
        def side(frames):
            shoulder, elbow, w = frames[2][:3, 3], frames[3][:3, 3], frames[5][:3, 3]
            return np.cross(elbow - shoulder, w - shoulder) @ (frames[2][:3, :3] @ arm._axis[1])
        # "in front of the lower arm" is the side the wrist is on with every axis at zero
        if side(fr) * side(arm.frames(np.zeros(arm.n))) < 0:
            cfx += 2
    return cf + [cfx]


SEAM0 = "[0,0,[0,0,0,0,0,0,0,0,0],0,0,0,0,0,[0,0,0,0,0,0,0,0,0],0,0,[0,0,0,0,0,0,0,0,0],0,0,[0,0,0,0,0,0,0,0,0],0]"
WELD0 = "[0,0,[0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0,0]]"


def to_rapid(tp: Toolpath, path, module="OpenWAAM", tool="tWeldGun", wobj="wobjPart",
             seam="seam1", weld="weld", zone="z1", process=None, traj=None, arm=None,
             part_frame=None, waits=None, approach=0.05):
    """ABB RAPID module using the Arc option (ArcLStart / ArcL / ArcLEnd).

    The module declares everything it uses: the tool, the work object, one seamdata and one
    welddata per combination of travel speed and arc power in the plan. In normal execution the
    Arc instructions take the welding speed from welddata, not from their speed argument, so
    the travel speed, voltage, wire feed and current are written into welddata by name.

    process    Process: voltage, current and wire feed for welddata.
    traj, arm  the planned joint trajectory and its arm: each target then carries the tool
               orientation the planner reached and the axis configuration of its joint
               solution, and the tool frame and load come from the arm. Without them the
               torch points straight down, the configuration is [0,0,0,0] and the tool is a
               placeholder to be replaced.
    part_frame 4x4 pose of the part in the robot base frame: becomes the work object.
    waits      {layer index: seconds} waited before that layer for the interpass temperature,
               as ThermalModel.summary()["interpass_wait"] gives it.
    approach   height above the highest point of the part of the first, joint-interpolated move.

    Positions are millimetres in the work object. Not run on a controller: the layout of
    seamdata and arcdata depends on the installed Arc configuration, and the units of
    wire feed on its unit setting. Check the declarations against your system.
    """
    waits = {int(k): float(v) for k, v in (waits or {}).items() if float(v) > 0}
    ext = "[9E9,9E9,9E9,9E9,9E9,9E9]"
    planned = traj is not None and arm is not None and traj.q is not None
    Tp = np.eye(4) if part_frame is None else np.asarray(part_frame, dtype=float)
    Tpi = np.linalg.inv(Tp)

    def pose(p):
        """(quaternion, confdata) at a point of the path."""
        if not planned:
            return np.array([0.0, 0.0, 1.0, 0.0]), [0, 0, 0, 0]
        i = int(np.argmin(np.linalg.norm(traj.pos - np.asarray(p), axis=1)))
        return _quat((Tpi @ arm.fk(traj.q[i]))[:3, :3]), abb_configuration(traj.q[i], arm)

    def tgt(p, at=None):
        q, cf = pose(p if at is None else at)
        return (f"[[{p[0]*1e3:.3f},{p[1]*1e3:.3f},{p[2]*1e3:.3f}],{_q(q)},"
                f"[{cf[0]},{cf[1]},{cf[2]},{cf[3]}],{ext}]")

    spd = lambda v: f"[{v*1e3:.2f},500,5000,1000]"
    segs = [it for it in tp.items if isinstance(it, Segment)]
    # one welddata per (travel speed, power)
    keys = []
    for s_ in segs:
        k = (round(s_.speed, 6), round(s_.power, 4))
        if s_.arc_on and k not in keys:
            keys.append(k)
    wname = {k: f"{weld}{n + 1}" for n, k in enumerate(keys)}

    L = [f"MODULE {module}",
         "  ! Generated by OpenWAAM. NOT run on a controller: check every declaration on your cell first.",
         f"  ! layers: {tp.n_layers}   weld length: {tp.weld_length:.3f} m   arc time: {tp.arc_time:.1f} s"]
    if planned and getattr(arm, "flange_tool", None) is not None:
        Tt = arm.flange_tool
        m = arm.tool_mass or 1.0
        c = arm.tool_cog if arm.tool_cog is not None else np.array([0.0, 0.0, 0.05])
        L += [f"  ! tool: wire tip and torch load of the {arm.name} model, relative to the mounting flange",
              f"  PERS tooldata {tool} := [TRUE,[[{Tt[0,3]*1e3:.3f},{Tt[1,3]*1e3:.3f},{Tt[2,3]*1e3:.3f}],{_q(_quat(Tt[:3,:3]))}],"
              f"[{m:.3f},[{c[0]*1e3:.3f},{c[1]*1e3:.3f},{c[2]*1e3:.3f}],[1,0,0,0],0,0,0]];"]
    else:
        L += ["  ! tool: PLACEHOLDER (the flange). Replace by the calibrated torch before any motion.",
              f"  PERS tooldata {tool} := [TRUE,[[0.000,0.000,0.000],[1,0,0,0]],[1.000,[0.000,0.000,1.000],[1,0,0,0],0,0,0]];"]
    Tw = Tp if arm is None else np.linalg.inv(arm.base) @ Tp
    L += ["  ! work object: the part frame in the robot base frame" + ("" if part_frame is not None else " (PLACEHOLDER: identity)"),
          f"  PERS wobjdata {wobj} := [FALSE,TRUE,\"\",[[{Tw[0,3]*1e3:.3f},{Tw[1,3]*1e3:.3f},{Tw[2,3]*1e3:.3f}],{_q(_quat(Tw[:3,:3]))}],[[0,0,0],[1,0,0,0]]];",
          "  ! seam and weld data: declared empty in the default layout and filled by name in main().",
          "  ! The layout of seamdata and arcdata depends on the installed Arc configuration.",
          f"  PERS seamdata {seam} := {SEAM0};"]
    L += [f"  PERS welddata {w} := {WELD0};" for w in wname.values()]
    L += ["  PROC main()"]
    for (v, pw), w in wname.items():
        L.append(f"    ! {w}: travel {v*1e3:.2f} mm/s, {100*pw:.0f} % of the nominal arc power")
        L.append(f"    {w}.weld_speed := {v*1e3:.2f};")
        if process is not None:
            L += [f"    {w}.main_arc.voltage := {process.voltage:.1f};",
                  f"    {w}.main_arc.wirefeed := {process.wire_feed_speed*1e3:.1f};   ! mm/s; {process.wire_feed_speed*60:.2f} m/min if the system is set to those units",
                  f"    {w}.main_arc.current := {pw*process.current:.0f};"]
            if abs(pw - 1.0) > 1e-9:
                L.append("    ! the plan changes the arc power at an unchanged wire feed: the power source must be able to do that")
        else:
            L.append(f"    ! no process given: voltage, wire feed and current of {w} are still to be set")
    L += ["    ! reach the start in the planned arm posture, then let linear moves keep the nearest configuration",
          "    ConfJ \\On;",
          "    ConfL \\Off;"]
    if segs:
        top = max(max(s_.p0[2], s_.p1[2]) for s_ in segs) + approach
        p_first = segs[0].p1 if not segs[0].arc_on else segs[0].p0
        above = np.array([p_first[0], p_first[1], top])
        L.append(f"    MoveJ {tgt(above, at=p_first)}, v100, fine, {tool}\\WObj:={wobj};")
    items = tp.items
    welding = False
    waited = set()
    for i, it in enumerate(items):
        if isinstance(it, Dwell):
            L.append(f"    WaitTime {it.duration:.2f};")
            continue
        nxt = next((x for x in items[i + 1:] if isinstance(x, (Segment, Dwell))), None)
        cont = isinstance(nxt, Segment) and nxt.arc_on
        if it.arc_on:
            w = wname[(round(it.speed, 6), round(it.power, 4))]
            if not welding:
                if it.layer in waits and it.layer not in waited:
                    L.append(f"    ! wait computed by the thermal model for the interpass temperature")
                    L.append(f"    WaitTime {waits[it.layer]:.2f};")
                    waited.add(it.layer)
                L.append(f"    ! layer {it.layer + 1}")
                L.append(f"    ArcLStart {tgt(it.p0)}, v100, {seam}, {w}, fine, {tool}\\WObj:={wobj};")
                welding = True
            if cont:
                L.append(f"    ArcL {tgt(it.p1)}, {spd(it.speed)}, {seam}, {w}, {zone}, {tool}\\WObj:={wobj};")
            else:
                L.append(f"    ArcLEnd {tgt(it.p1)}, {spd(it.speed)}, {seam}, {w}, fine, {tool}\\WObj:={wobj};")
                welding = False
        else:
            L.append(f"    MoveL {tgt(it.p1)}, {spd(it.speed)}, fine, {tool}\\WObj:={wobj};")
    L += ["    ConfL \\On;", "  ENDPROC", "ENDMODULE", ""]
    Path(path).write_text("\n".join(L))
    return Path(path)


def to_gcode(tp: Toolpath, path, arc_on="M3", arc_off="M5", dwell="P_seconds", waits=None,
             safe_height=0.02):
    """Generic G-code for gantry/CNC-style WAAM cells (mm, mm/min).

    dwell        how the controller reads a pause: "P_seconds" (LinuxCNC, GRBL),
                 "P_milliseconds" (Marlin, many others) or "S_seconds".
    waits        {layer index: seconds} waited before that layer for the interpass temperature.
    safe_height  the program starts by lifting to this height above the highest point of the part.
    The arc-on word carries the planned arc power in per cent as an S value (M3 S80); the cell
    has to map it. Not run on a controller.
    """
    if dwell not in ("P_seconds", "P_milliseconds", "S_seconds"):
        raise ValueError("dwell must be 'P_seconds', 'P_milliseconds' or 'S_seconds'")
    waits = {int(k): float(v) for k, v in (waits or {}).items() if float(v) > 0}
    pause = lambda t: {"P_seconds": f"G4 P{t:.2f}", "P_milliseconds": f"G4 P{t*1e3:.0f}", "S_seconds": f"G4 S{t:.2f}"}[dwell]
    f = lambda v: f"F{v*6e4:.0f}"
    xyz = lambda p: f"X{p[0]*1e3:.3f} Y{p[1]*1e3:.3f} Z{p[2]*1e3:.3f}"
    out = ["; Generated by OpenWAAM. NOT run on a controller.",
           f"; pauses are written as {dwell.replace('_', ' in ')}; the S word of {arc_on} is the arc power in per cent",
           "G21 ; mm", "G90 ; absolute"]
    segs = [it for it in tp.items if isinstance(it, Segment)]
    if segs:
        top = max(max(s_.p0[2], s_.p1[2]) for s_ in segs) + safe_height
        out.append(f"G0 Z{top*1e3:.3f} {f(segs[0].speed)}")
    on = False
    power = None
    layer = -1
    for it in tp.items:
        if isinstance(it, Dwell):
            if on:
                out.append(f"{arc_off} ; arc off")
                on = False
            out.append(f"{pause(it.duration)} ; interpass dwell")
            continue
        if it.layer != layer and it.arc_on:
            layer = it.layer
            if layer in waits:
                if on:
                    out.append(f"{arc_off} ; arc off")
                    on = False
                out.append(f"{pause(waits[layer])} ; wait computed for the interpass temperature")
            out.append(f"; layer {layer + 1}")
        if it.arc_on and (not on or it.power != power):
            power = it.power
            out.append(f"{arc_on} S{100*power:.0f} ; arc on")
            on = True
        if not it.arc_on and on:
            out.append(f"{arc_off} ; arc off")
            on = False
        out.append(f"{'G1' if it.arc_on else 'G0'} {xyz(it.p1)} {f(it.speed)}")
    if on:
        out.append(f"{arc_off} ; arc off")
    out.append("M30")
    Path(path).write_text("\n".join(out) + "\n")
    return Path(path)


def to_joint_csv(traj, path, every=1):
    """Time, TCP position, arc flag and joint angles (degrees)."""
    if traj.q is None:
        raise ValueError("trajectory has no joint solution; run plan_robot_motion first")
    n = traj.q.shape[1]
    hdr = "t_s,x_m,y_m,z_m,arc_on,layer," + ",".join(f"q{i+1}_deg" for i in range(n)) + ",reachable"
    data = np.c_[traj.t, traj.pos, traj.arc.astype(int), traj.layer, np.degrees(traj.q),
                 traj.reachable.astype(int)][::every]
    np.savetxt(path, data, delimiter=",", header=hdr, comments="", fmt="%.6f")
    return Path(path)
