"""Check the exported robot programs without a controller.

No ABB controller or RobotStudio is available here, so nothing below proves that a program
runs. What is checked:
  1. RAPID syntax of every line against the argument order in ABB's manuals
     (MoveL; ArcLStart / ArcL / ArcLEnd of the Arc option; WaitTime), the block structure,
     unit quaternions, and the order of arc instructions.
  2. Whether every name the program uses is declared in it or predefined in RAPID.
  3. A round trip: the program is read back and compared with the planned toolpath
     (positions, arc on/off, speeds, dwells).
  4. G-code, read with an independent parser (pygcode) and compared the same way.
  5. Against the robot: the arm for which the program was written, and the axis
     configuration the targets claim against the one the planner's joint solution has.
"""
import json, re, sys
from pathlib import Path
import numpy as np
from openwaam.pipeline import load_case
from openwaam.robot.toolpath import Dwell, Segment

NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
VEC = lambda n: r"\[" + ",".join([f"({NUM})"] * n) + r"\]"
ROBT = r"\[" + VEC(3) + "," + VEC(4) + "," + VEC(4) + "," + VEC(6) + r"\]"
SPEED = rf"(?:(?P<vname>[A-Za-z_]\w*)|\[(?P<v>{NUM}),({NUM}),({NUM}),({NUM})\])"
ID = r"[A-Za-z_]\w*"
PAT = {
    "MoveL": re.compile(rf"^(?P<mv>MoveL|MoveJ) {ROBT}, {SPEED}, (?P<zone>{ID}), (?P<tool>{ID})\\WObj:=(?P<wobj>{ID});$"),
    "Arc": re.compile(rf"^(?P<ins>ArcLStart|ArcLEnd|ArcL) {ROBT}, {SPEED}, (?P<seam>{ID}), (?P<weld>{ID}), (?P<zone>{ID}), (?P<tool>{ID})\\WObj:=(?P<wobj>{ID});$"),
    "WaitTime": re.compile(rf"^WaitTime (?P<t>{NUM});$"),
    "Assign": re.compile(rf"^(?P<var>{ID})\.(?P<comp>[\w.]+) := (?P<val>{NUM});$"),
    "Conf": re.compile(r"^Conf[JL] \\(On|Off);$"),
}
PREDEFINED = {"fine", "tool0", "wobj0"} | {f"z{n}" for n in (0, 1, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200)} | \
             {f"v{n}" for n in (5, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7000)}
SPEEDS = {f"v{n}": n * 1e-3 for n in (5, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 600, 800, 1000)}


def read_rapid(path):
    """Return (moves, problems). A move is dict(kind, p, arc, speed, wait)."""
    L = [l.strip() for l in Path(path).read_text().splitlines()]
    L = [re.sub(r";\s*!.*$", ";", l) for l in L if l and not l.startswith("!")]      # a comment may follow a statement
    problems, moves, used, declared, assigned, conf_lines = [], [], set(), set(), {}, []
    if not re.match(rf"^MODULE {ID}$", L[0]): problems.append("first line is not MODULE <name>")
    if L[-1] != "ENDMODULE": problems.append("last line is not ENDMODULE")
    body = L[1:-1]
    for l in body:
        m = re.match(rf"^(?:LOCAL |TASK )?(?:PERS|CONST|VAR) {ID} ({ID})", l)
        if m: declared.add(m.group(1))
    body = [l for l in body if not re.match(r"^(?:LOCAL |TASK )?(?:PERS|CONST|VAR) ", l)]
    if not body or not re.match(rf"^PROC {ID}\(\)$", body[0]): problems.append("no PROC <name>()")
    if not body or body[-1] != "ENDPROC": problems.append("PROC is not closed by ENDPROC")
    arc = False
    for n, l in enumerate(body[1:-1], 1):
        m = PAT["WaitTime"].match(l)
        if m:
            moves.append(dict(kind="wait", wait=float(m.group("t")))); continue
        m = PAT["Assign"].match(l)
        if m:
            used.add(m.group("var")); assigned.setdefault(m.group("var"), {})[m.group("comp")] = float(m.group("val")); continue
        if PAT["Conf"].match(l):
            conf_lines.append(l); continue
        m = PAT["MoveL"].match(l) or PAT["Arc"].match(l)
        if not m:
            problems.append(f"line not valid for this subset of RAPID: {l[:60]}"); continue
        g = m.groups()
        g = g[1:]                                             # the instruction name is the first group
        p = np.array(g[0:3], float) * 1e-3; q = np.array(g[3:7], float)
        if abs(np.linalg.norm(q) - 1) > 1e-6: problems.append(f"quaternion not of unit length: {q}")
        if any(float(x) != int(float(x)) for x in g[7:11]): problems.append("configuration data are not integers")
        d = m.groupdict()
        v = SPEEDS.get(d["vname"]) if d["vname"] else float(d["v"]) * 1e-3
        if d["vname"]: used.add(d["vname"])
        used |= {d["zone"], d["tool"], d["wobj"]} | ({d["seam"], d["weld"]} if "seam" in d else set())
        ins = d.get("ins") or d.get("mv")
        if ins in ("MoveL", "MoveJ"):
            if arc: problems.append(f"{ins} while the arc is on")
            moves.append(dict(kind="move", p=p, arc=False, speed=v, conf=g[7:11], quat=q, joint=ins == "MoveJ"))
        elif ins == "ArcLStart":
            if arc: problems.append("ArcLStart while the arc is already on")
            arc = True; moves.append(dict(kind="move", p=p, arc=False, speed=v, conf=g[7:11], quat=q, start=True))
        else:
            if not arc: problems.append(f"{ins} without ArcLStart")
            moves.append(dict(kind="move", p=p, arc=True, speed=v, conf=g[7:11], quat=q, weld=d["weld"]))
            if ins == "ArcLEnd": arc = False
    if arc: problems.append("program ends with the arc on")
    undeclared = sorted(used - declared - PREDEFINED)
    first = next((m for m in moves if m["kind"] == "move"), None)
    if first is not None and not first.get("joint"): problems.append("the first motion is not a joint move to a known posture")
    for m in moves:
        if m.get("weld") and "weld_speed" not in assigned.get(m["weld"], {}):
            problems.append(f"welddata {m['weld']} has no weld_speed: the controller would not weld at the planned speed"); break
    for m in moves:                                           # the welding speed the controller would use
        if m.get("weld"): m["speed"] = assigned.get(m["weld"], {}).get("weld_speed", 0.0) * 1e-3
    read_rapid.assigned = assigned
    return moves, problems, undeclared, sorted(declared)


def read_gcode(path):
    from pygcode import Line
    from pygcode import gcodes as G
    pos = np.zeros(3); arc = False; feed = None; moves, problems, absolute, mm, ended = [], [], False, False, False
    for raw in Path(path).read_text().splitlines():
        try:
            line = Line(raw)
        except Exception as e:                                    # the independent parser rejects the line
            problems.append(f"pygcode rejects: {raw[:50]} ({e})"); continue
        if line.block is None: continue
        if line.block.modal_params: problems.append(f"parameters without a command: {raw[:50]}")
        for gc in sorted(line.block.gcodes):
            if isinstance(gc, G.GCodeFeedRate): feed = float(gc.word.value) / 6e4
        for gc in sorted(line.block.gcodes):
            if isinstance(gc, G.GCodeUseMillimeters): mm = True
            elif isinstance(gc, G.GCodeAbsoluteDistanceMode): absolute = True
            elif isinstance(gc, G.GCodeStartSpindleCW): arc = True
            elif isinstance(gc, G.GCodeStopSpindle): arc = False
            elif isinstance(gc, G.GCodeDwell): moves.append(dict(kind="wait", wait=float(gc.params["P"].value)))
            elif isinstance(gc, (G.GCodeRapidMove, G.GCodeLinearMove)):
                if not (mm and absolute): problems.append("move before G21 and G90")
                cut = isinstance(gc, G.GCodeLinearMove)
                if cut != arc: problems.append(f"{'G1 with the arc off' if cut else 'G0 with the arc on'}: {raw[:40]}")
                pos = np.array([gc.params[a].value if a in gc.params else pos[i] * 1e3 for i, a in enumerate("XYZ")], float) * 1e-3
                moves.append(dict(kind="move", p=pos.copy(), arc=arc, speed=feed))
            elif isinstance(gc, G.GCodeEndProgram) or type(gc).__name__ == "GCodeEndProgramPalletShuttle": ended = True
            elif not isinstance(gc, (G.GCodeFeedRate, G.GCodeSpindleSpeed)): problems.append(f"unexpected word {gc}")
    if arc: problems.append("program ends with the arc on")
    if not ended: problems.append("no program end")
    return moves, problems


def compare(tp, moves, weld_speed_from_program=True):
    """Largest differences between a toolpath and a program read back."""
    want = []
    for it in tp.items:
        if isinstance(it, Dwell): want.append(dict(kind="wait", wait=it.duration))
        elif isinstance(it, Segment): want.append(dict(kind="move", p=it.p1, arc=it.arc_on, speed=it.speed))
    got = [m for m in moves if not m.get("start") and not m.get("joint")]   # ArcLStart repeats a point; the joint move is the approach
    if got and got[0]["kind"] == "move" and want and abs(got[0]["p"][2] - want[0]["p"][2]) > 1e-6 and len(got) == len(want) + 1:
        got = got[1:]                                         # G-code: the initial lift
    out = dict(items_planned=len(want), items_in_program=len(got))
    if len(want) != len(got): return dict(out, same_sequence=False)
    out["same_sequence"] = all(a["kind"] == b["kind"] for a, b in zip(want, got))
    mv = [(a, b) for a, b in zip(want, got) if a["kind"] == "move" == b["kind"]]
    out["position_error_max_um"] = float(max(np.linalg.norm(a["p"] - b["p"]) for a, b in mv) * 1e6)
    out["arc_flags_equal"] = all(a["arc"] == b["arc"] for a, b in mv)
    out["weld_speed_error_max_pct"] = float(max(abs(b["speed"] / a["speed"] - 1) for a, b in mv if a["arc"]) * 100)
    wt = [(a, b) for a, b in zip(want, got) if a["kind"] == "wait"]
    out["wait_error_max_s"] = float(max((abs(a["wait"] - b["wait"]) for a, b in wt), default=0.0))
    out["waits"] = len(wt); out["total_wait_s"] = float(sum(a["wait"] for a, _ in wt))
    out["weld_length_m"] = float(sum(np.linalg.norm(b["p"] - p0) for (a, b), p0 in zip(mv, [mv[0][1]["p"]] + [x[1]["p"] for x in mv[:-1]]) if b["arc"]))
    out["power_levels_planned"] = sorted({round(it.power, 3) for it in tp.items if isinstance(it, Segment) and it.arc_on})
    return out


def abb_conf(q_deg):
    """ABB configuration numbers cf1, cf4, cf6: the quadrant of axes 1, 4 and 6."""
    return [int(np.floor(q_deg[i] / 90.0)) for i in (0, 3, 5)]


if __name__ == "__main__":
    from openwaam import Process
    from openwaam.robot import BeadModel, Toolpath
    from openwaam.robot.export import to_gcode, to_rapid
    out = dict(api={}, cases={})
    tmp = Path(sys.argv[2] if len(sys.argv) > 2 else "."); tmp.mkdir(exist_ok=True, parents=True)
    bead = BeadModel.from_process(Process())
    tps = dict(wall=Toolpath.wall(0.12, 6, bead.layer_height_wall(), 0.008, bead, interpass_dwell=20.0),
               cylinder=Toolpath.cylinder(0.03, 5, bead.layer_height_wall(), 0.008, bead, interpass_dwell=15.0),
               block=Toolpath.block(0.04, 0.03, 3, 0.008, bead, interpass_dwell=10.0))
    for name, tp in tps.items():
        r, g = to_rapid(tp, tmp / f"{name}.mod", process=Process()), to_gcode(tp, tmp / f"{name}.gcode")
        mr, pr, undecl, decl = read_rapid(r); mg, pg = read_gcode(g)
        out["api"][name] = dict(rapid=dict(problems=pr, undeclared=undecl, declared=decl, **compare(tp, mr)),
                                gcode=dict(problems=pg, **compare(tp, mg)))
    for d in sorted(Path(sys.argv[3] if len(sys.argv) > 3 else ".").glob("out_*")):
        rep = json.load(open(d / "report.json")); name = d.name[4:]
        csv = np.loadtxt(d / "joint_trajectory.csv", delimiter=",", skiprows=1)
        conf = np.array([abb_conf(q) for q in csv[:, 6:12]])
        if not (d / "program.mod").exists():
            mg, pg = read_gcode(d / "program.gcode")
            out["cases"][name] = dict(arm=rep.get("robot", {}).get("arm"), rapid_written=False, gcode_problems=pg, gcode_moves=len(mg))
            continue
        mr, pr, undecl, decl = read_rapid(d / "program.mod"); mg, pg = read_gcode(d / "program.gcode")
        P = np.array([m["p"] for m in mr if m["kind"] == "move" and not m.get("joint")])
        per_target = []
        for m in mr:
            if m["kind"] == "move" and not m.get("joint"):
                i = int(np.argmin(np.linalg.norm(csv[:, 1:4] - m["p"], axis=1)))
                per_target.append([int(float(x)) for x in m["conf"][:3]] == abb_conf(csv[i, 6:12]))
        dist = max(float(np.min(np.linalg.norm(csv[:, 1:4] - p, axis=1))) for p in P)   # every target lies on the planned path
        out["cases"][name] = dict(arm=rep.get("robot", {}).get("arm", rep.get("trajectory", {}).get("arm")),
                                  rapid_lines=len(mr), rapid_problems=pr, undeclared=undecl, gcode_problems=pg,
                                  targets_off_the_executed_path_max_um=dist * 1e6,
                                  rapid_and_gcode_agree=bool(all(np.allclose(a["p"], b["p"], atol=1e-9) and a["arc"] == b["arc"] for a, b in
                                                                 zip([m for m in mr if m["kind"] == "move" and not m.get("start") and not m.get("joint")],
                                                                     [m for m in mg if m["kind"] == "move"][1:]))),
                                  conf_in_program=sorted({tuple(m["conf"]) for m in mr if m["kind"] == "move"}),
                                  targets_with_the_configuration_of_the_joint_solution=f"{sum(per_target)} of {len(per_target)}",
                                  welddata=read_rapid.assigned,
                                  wrist_centre_singularity_min_q5_deg=float(np.abs(csv[:, 10]).min()),
                                  all_reachable=bool(csv[:, -1].min() > 0.5))
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "programs.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
