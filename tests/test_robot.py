import numpy as np
import pytest

from openwaam import Process
from openwaam.robot import (BeadModel, Toolpath, get_arm, plan_robot_motion, plan_tcp_trajectory,
                            to_gcode, to_joint_csv, to_rapid)
from openwaam.robot.kinematics import translate
from openwaam.robot.slicer import load_stl, save_stl, slice_mesh


def test_bead_conserves_mass():
    p = Process()
    b = BeadModel.from_process(p, aspect_ratio=3.0)
    assert b.area == pytest.approx(p.bead_area)
    assert b.aspect_ratio == pytest.approx(3.0)
    assert b.step_over == pytest.approx(0.738 * b.width)


@pytest.mark.parametrize("name", ["generic_6r", "ur10e"])
def test_jacobian_matches_finite_differences(name):
    arm = get_arm(name)
    q = arm.q_home + 0.2
    J = arm.jacobian(q)
    eps = 1e-6
    for i in range(arm.n):
        dq = np.zeros(arm.n)
        dq[i] = eps
        Tp, Tm = arm.fk(q + dq), arm.fk(q - dq)
        assert np.allclose(J[:3, i], (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps), atol=1e-6)
        w = (Tp[:3, :3] @ Tm[:3, :3].T - np.eye(3)) / (2 * eps)
        assert np.allclose(J[3:, i], [w[2, 1], w[0, 2], w[1, 0]], atol=1e-5)


@pytest.mark.parametrize("name", ["generic_6r", "ur10e"])
def test_ik_reaches_position_and_torch_axis(name):
    arm = get_arm(name)
    rng = np.random.default_rng(1)
    for _ in range(5):
        p = np.array([0.8, 0.0, 0.3]) + rng.uniform(-0.15, 0.15, 3)
        q, ok = arm.ik_restarts(p, axis=(0, 0, -1))
        assert ok
        T = arm.fk(q)
        assert np.linalg.norm(T[:3, 3] - p) < 1e-4
        assert T[:3, 2] @ np.array([0, 0, -1.0]) > 1 - 1e-6
        assert np.all(q >= arm.q_min - 1e-12) and np.all(q <= arm.q_max + 1e-12)


def test_trajectory_timing_and_dwell():
    tp = Toolpath.wall(0.1, 3, 2e-3, 8e-3, interpass_dwell=10.0)
    tr = plan_tcp_trajectory(tp, ds=2e-3)
    assert tr.arc_time() == pytest.approx(tp.arc_time, rel=0.01)
    assert tr.duration > tp.arc_time + 20.0
    starts = tr.layer_start_times()
    assert sorted(starts) == [0, 1, 2]
    assert starts[1] - starts[0] > 10.0
    assert np.all(np.diff(tr.t) >= 0)


def test_robot_plan_and_retiming():
    tp = Toolpath.cylinder(0.04, 2, 2e-3, 8e-3, n_seg=36)
    tr = plan_tcp_trajectory(tp, ds=3e-3)
    arm = get_arm("generic_6r")
    out = plan_robot_motion(tr, arm, part_frame=translate(0.9, 0.0, 0.25))
    assert out.info["all_reachable"]
    assert out.info["retimed_intervals"] == 0
    # a very slow robot cannot keep the commanded speed: time is stretched, never compressed
    arm.qd_max = arm.qd_max * 1e-3
    slow = plan_robot_motion(tr, arm, part_frame=translate(0.9, 0.0, 0.25))
    assert slow.info["retimed_intervals"] > 0
    assert slow.duration > out.duration
    assert slow.info["max_joint_speed_fraction"] <= 1.0 + 1e-9


def test_unreachable_part_is_reported():
    tp = Toolpath.wall(0.05, 1, 2e-3, 8e-3)
    tr = plan_tcp_trajectory(tp, ds=5e-3)
    out = plan_robot_motion(tr, get_arm("generic_6r"), part_frame=translate(5.0, 0.0, 0.3))
    assert not out.info["all_reachable"]


def test_block_raster_and_exports(tmp_path):
    p = Process()
    b = BeadModel.from_process(p)
    tp = Toolpath.block(0.06, 0.04, 2, p.travel_speed, b)
    assert tp.n_layers == 2
    lo, hi = tp.bounds()
    assert hi[0] - lo[0] <= 0.06 and hi[1] - lo[1] <= 0.04
    rapid = to_rapid(tp, tmp_path / "p.mod").read_text()
    assert rapid.count("ArcLStart") == rapid.count("ArcLEnd") == 2
    g = to_gcode(tp, tmp_path / "p.gcode").read_text()
    assert g.count("M3 S100 ;") == g.count("M5 ;") == 2
    tr = plan_robot_motion(plan_tcp_trajectory(tp, ds=5e-3), get_arm("ur10e"),
                           part_frame=translate(0.7, 0.0, 0.1))
    csv = np.loadtxt(to_joint_csv(tr, tmp_path / "j.csv"), delimiter=",", skiprows=1)
    assert csv.shape == (len(tr.t), 13)


def test_stl_slicing_of_a_tube(tmp_path):
    n, r, H = 48, 0.03, 0.02
    th = np.linspace(0, 2 * np.pi, n + 1)
    tris = []
    for a, b in zip(th[:-1], th[1:]):
        p0, p1 = [r * np.cos(a), r * np.sin(a), 0], [r * np.cos(b), r * np.sin(b), 0]
        p2, p3 = [p0[0], p0[1], H], [p1[0], p1[1], H]
        tris += [[p0, p1, p3], [p0, p3, p2]]
    save_stl(tmp_path / "tube.stl", np.array(tris))
    loaded = load_stl(tmp_path / "tube.stl")
    assert loaded.shape == (2 * n, 3, 3)
    loops = slice_mesh(loaded, 0.01)
    assert len(loops) == 1
    loop = loops[0]
    assert np.allclose(loop[0], loop[-1])
    length = np.linalg.norm(np.diff(loop, axis=0), axis=1).sum()
    assert length == pytest.approx(2 * np.pi * r, rel=0.01)
    tp = Toolpath.from_stl(tmp_path / "tube.stl", 2e-3, 8e-3)
    assert tp.n_layers == 10
    assert tp.weld_length == pytest.approx(10 * 2 * np.pi * r, rel=0.01)


def test_irb2600_limits_match_the_abb_specification():
    # ABB product specification 3HAC035959-001: axis 3 works from +75 to -180 degrees, and the
    # torque about axis 1 on the foundation is 1120 N m in operation
    from openwaam.robot.kinematics import get_arm
    arm = get_arm("abb_irb2600")
    assert np.degrees(arm.q_min[2]) == pytest.approx(-180.0, abs=0.01)
    assert np.degrees(arm.q_max[2]) == pytest.approx(75.0, abs=0.01)
    assert arm.effort[0] == pytest.approx(1120.0)
