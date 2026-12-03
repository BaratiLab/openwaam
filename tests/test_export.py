"""Exported robot programs: what a controller needs to find in them."""
import re

import numpy as np
import pytest

from openwaam import Process
from openwaam.robot import BeadModel, Toolpath, get_arm, plan_robot_motion, plan_tcp_trajectory
from openwaam.robot.export import to_gcode, to_rapid
from openwaam.robot.kinematics import translate

FRAME = translate(1.0, 0.0, 0.3)
PREDEFINED = {"fine", "z1", "v100", "v1000"}


def _wall(dwell=0.0, layers=3):
    p = Process()
    b = BeadModel.from_process(p)
    return p, Toolpath.wall(0.10, layers, b.layer_height_wall(), p.travel_speed, b, interpass_dwell=dwell)


def _planned(tp):
    arm = get_arm("abb_irb2600")
    return arm, plan_robot_motion(plan_tcp_trajectory(tp, ds=5e-3), arm, part_frame=FRAME)


def _targets(text):
    pat = r"\[\[([-\d.]+),([-\d.]+),([-\d.]+)\],\[([-\d.eE]+),([-\d.eE]+),([-\d.eE]+),([-\d.eE]+)\],\[(-?\d+),(-?\d+),(-?\d+),(-?\d+)\]"
    return [tuple(map(float, m)) for m in re.findall(pat, text)]


def test_rapid_declares_its_names(tmp_path):
    p, tp = _wall()
    text = to_rapid(tp, tmp_path / "p.mod", process=p).read_text()
    declared = set(re.findall(r"PERS \w+ (\w+)\s*:=", text))
    used = set()
    for line in re.findall(r"^\s*(?:MoveJ|MoveL|ArcLStart|ArcLEnd|ArcL) .*;$", text, re.M):
        tail = line[line.rindex("]]") + 2:].rstrip(";")
        used |= {a.strip().split(":=")[-1] for a in re.split(r"[,\\]", tail) if a.strip() and not a.strip().startswith("[")}
    used = {u for u in used if re.fullmatch(r"[A-Za-z_]\w*", u) and u != "WObj"}
    assert used and used - declared - PREDEFINED == set()


def test_rapid_weld_speed_in_welddata(tmp_path):
    # in normal execution the Arc instructions take the welding speed from welddata, not from the speed argument
    p, tp = _wall()
    text = to_rapid(tp, tmp_path / "p.mod", process=p).read_text()
    assert re.search(rf"weld1\.weld_speed := {p.travel_speed * 1e3:.2f};", text)
    assert re.search(rf"weld1\.main_arc\.voltage := {p.voltage:.1f};", text)
    assert re.search(rf"weld1\.main_arc\.current := {p.current:.0f};", text)


def test_rapid_power_per_segment(tmp_path):
    p, tp = _wall()
    welds = [s for s in tp.segments if s.arc_on]
    welds[-1].power = 0.8
    text = to_rapid(tp, tmp_path / "p.mod", process=p).read_text()
    assert "PERS welddata weld2" in text
    assert re.search(rf"weld2\.main_arc\.current := {0.8 * p.current:.0f};", text)
    assert re.search(r"ArcLEnd .*weld2", text)


def test_rapid_conf_from_joints(tmp_path):
    p, tp = _wall()
    arm, plan = _planned(tp)
    text = to_rapid(tp, tmp_path / "p.mod", process=p, traj=plan, arm=arm, part_frame=FRAME).read_text()
    T = _targets(text)
    assert T
    Fi = np.linalg.inv(FRAME)
    for x, y, z, q1, q2, q3, q4, cf1, cf4, cf6, cfx in T:
        i = int(np.argmin(np.linalg.norm(plan.pos - np.array([x, y, z]) * 1e-3, axis=1)))
        qd = np.degrees(plan.q[i])
        assert [cf1, cf4, cf6] == [np.floor(qd[k] / 90.0) for k in (0, 3, 5)]
        R = (Fi @ arm.fk(plan.q[i]))[:3, :3]                    # the orientation the planner reached
        w = np.array([q1, q2, q3, q4])
        assert abs(np.linalg.norm(w) - 1) < 1e-5
        Rq = np.array([[1 - 2 * (w[2]**2 + w[3]**2), 2 * (w[1]*w[2] - w[0]*w[3]), 2 * (w[1]*w[3] + w[0]*w[2])],
                       [2 * (w[1]*w[2] + w[0]*w[3]), 1 - 2 * (w[1]**2 + w[3]**2), 2 * (w[2]*w[3] - w[0]*w[1])],
                       [2 * (w[1]*w[3] - w[0]*w[2]), 2 * (w[2]*w[3] + w[0]*w[1]), 1 - 2 * (w[1]**2 + w[2]**2)]])
        assert np.allclose(Rq, R, atol=2e-4)


def test_rapid_tool_and_wobj(tmp_path):
    p, tp = _wall()
    arm, plan = _planned(tp)
    text = to_rapid(tp, tmp_path / "p.mod", process=p, traj=plan, arm=arm, part_frame=FRAME).read_text()
    assert "PERS tooldata tWeldGun := [TRUE,[[131.112,0.000,324.514]," in text      # wire tip in the flange frame, mm
    assert "[7.000,[40.000,0.000,120.000]," in text                                 # torch mass and centre of gravity
    assert "PERS wobjdata wobjPart := [FALSE,TRUE,\"\",[[1000.000,0.000,300.000]," in text


def test_rapid_safe_start(tmp_path):
    p, tp = _wall()
    arm, plan = _planned(tp)
    text = to_rapid(tp, tmp_path / "p.mod", process=p, traj=plan, arm=arm, part_frame=FRAME).read_text()
    body = [l.strip() for l in text.split("PROC main()")[1].splitlines() if l.strip() and not l.strip().startswith("!")]
    motion = [l for l in body if l.split()[0] in ("MoveJ", "MoveL", "ArcLStart", "ArcL", "ArcLEnd")]
    assert motion[0].startswith("MoveJ")
    z0 = _targets(motion[0])[0][2]
    assert z0 >= max(s.p1[2] for s in tp.segments) * 1e3 + 49.0
    assert body.index("ConfJ \\On;") < body.index(motion[0]) and "ConfL \\Off;" in body


def test_rapid_interpass_waits(tmp_path):
    p, tp = _wall(dwell=5.0)
    text = to_rapid(tp, tmp_path / "p.mod", process=p, waits={1: 42.5, 2: 80.0}).read_text()
    assert "WaitTime 42.50;" in text and "WaitTime 80.00;" in text and text.count("WaitTime 5.00;") == 2
    assert text.index("WaitTime 42.50;") < text.index("! layer 2") < text.index("WaitTime 80.00;") < text.index("! layer 3")


def test_gcode_dialect_power_start(tmp_path):
    p, tp = _wall(dwell=5.0)
    [s for s in tp.segments if s.arc_on][-1].power = 0.8
    g = to_gcode(tp, tmp_path / "a.gcode").read_text().splitlines()
    moves = [l for l in g if l.startswith(("G0", "G1"))]
    assert re.fullmatch(r"G0 Z[\d.]+ F\d+", moves[0])                       # lift first, then travel
    assert float(moves[0].split("Z")[1].split()[0]) >= max(s.p1[2] for s in tp.segments) * 1e3 + 19.0
    assert any(l.startswith("G4 P5.00") for l in g)
    assert any(l.startswith("M3 S100") for l in g) and any(l.startswith("M3 S80") for l in g)
    ms = to_gcode(tp, tmp_path / "b.gcode", dwell="P_milliseconds", waits={1: 12.0}).read_text()
    assert "G4 P5000" in ms and "G4 P12000" in ms
    assert "G4 S5.00" in to_gcode(tp, tmp_path / "c.gcode", dwell="S_seconds").read_text()


def test_rapid_only_for_abb_arms(tmp_path):
    from openwaam.cli import CASE_DIR
    from openwaam.pipeline import load_case, run_case
    run_case(load_case(CASE_DIR / "cylinder_ur10e.yaml"), tmp_path / "ur", stages=("plan",), verbose=False)
    assert (tmp_path / "ur" / "program.gcode").exists() and not (tmp_path / "ur" / "program.mod").exists()
    case = load_case(CASE_DIR / "wall_irb2600_pybullet.yaml")
    case["robot"]["engine"] = "kinematic"
    run_case(case, tmp_path / "abb", stages=("plan",), verbose=False)
    text = (tmp_path / "abb" / "program.mod").read_text()
    assert "PERS tooldata" in text and "MoveJ" in text


def test_workflow_rapid_with_waits(tmp_path):
    from openwaam.solids import VoxelSolid
    from openwaam.workflow import run_part
    solid = VoxelSolid(np.ones((24, 6, 6), dtype=bool), 1.5e-3, "bar")
    plan, model, rep = run_part(solid, material="ER70S-6", outdir=str(tmp_path), voxel=3e-3,
                                interpass_temperature=373.15, verbose=False)
    text = (tmp_path / "part.mod").read_text()
    assert "PERS tooldata" in text and "MoveJ" in text and ".weld_speed :=" in text
    waited = [v for v in model.waits.values() if v > 0]
    assert waited and "wait computed by the thermal model" in text
    assert f"WaitTime {waited[0]:.2f};" in text
