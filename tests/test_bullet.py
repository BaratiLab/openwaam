"""URDF kinematics and the PyBullet cell (skipped when pybullet is not installed)."""
import numpy as np
import pytest

from openwaam import Process, get_material
from openwaam.robot import Toolpath, UrdfArm, get_arm, plan_robot_motion, plan_tcp_trajectory
from openwaam.robot.kinematics import translate

FRAME = translate(1.0, -0.03, 0.35)


def test_irb2600_matches_catalogue_geometry():
    arm = get_arm("abb_irb2600")
    assert isinstance(arm, UrdfArm) and arm.n == 6
    # wrist centre at the zero pose: 150 + 795 mm forward, 445 + 700 + 115 mm up
    wrist = arm.frames(np.zeros(6))[5][:3, 3]
    assert np.allclose(wrist, [0.945, 0.0, 1.26], atol=1e-9)
    T = arm.fk(arm.q_home)
    assert T[:3, 2] @ np.array([0, 0, -1.0]) > 0.999        # torch points down at home
    assert np.all(arm.qd_max > 0) and np.all(arm.effort > 0)


def test_urdf_jacobian_and_ik():
    arm = get_arm("abb_irb2600")
    q = arm.q_home + 0.15
    J = arm.jacobian(q)
    eps = 1e-6
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        assert np.allclose(J[:3, i], (arm.fk(q + dq)[:3, 3] - arm.fk(q - dq)[:3, 3]) / (2 * eps), atol=1e-6)
    p = np.array([1.05, 0.1, 0.4])
    qs, ok = arm.ik_restarts(p, axis=(0, 0, -1))
    assert ok and np.linalg.norm(arm.fk(qs)[:3, 3] - p) < 1e-4


def test_bullet_agrees_with_planner_and_tracks_the_path():
    pytest.importorskip("pybullet")
    from openwaam.robot.bullet import BulletCell
    arm = get_arm("abb_irb2600")
    cell = BulletCell(arm, part_frame=FRAME)
    try:
        for q in (arm.q_home, arm.q_home + 0.3, np.zeros(6)):
            cell.set_joints(q)
            assert np.allclose(cell.tcp_world(), arm.fk(q)[:3, 3], atol=1e-6)
        tp = Toolpath.wall(0.06, 2, 1.6e-3, 8e-3, interpass_dwell=5.0)
        plan = plan_robot_motion(plan_tcp_trajectory(tp, ds=2e-3), arm, part_frame=FRAME)
        done, st = cell.execute(plan, bead_width=7e-3, layer_height=1.6e-3)
        assert st.max_tcp_error_arc_on < 0.5e-3          # sub-millimetre while welding
        assert st.peak_torque_fraction < 1.0
        assert st.collisions == []
        assert len(cell.chunks) >= 12 and all(ch.body >= 0 for ch in cell.chunks)
        assert done.duration == pytest.approx(plan.duration)
        img = cell.render_pair(200, 160)
        assert img.shape == (160, 400, 3) and img.std() > 5
    finally:
        cell.close()


def test_bullet_reports_a_crash_into_the_part():
    """Drive the torch through an existing bead: the cell must flag it."""
    pytest.importorskip("pybullet")
    from openwaam.robot.bullet import BulletCell
    arm = get_arm("abb_irb2600")
    cell = BulletCell(arm, part_frame=FRAME)
    try:
        tp = Toolpath(travel_speed=0.02, clearance=0.02)
        tp.weld([[0, 0, 0.03], [0.06, 0, 0.03]])           # a tall first bead
        tp.weld([[0.03, -0.05, 0.004], [0.03, 0.05, 0.004]], layer=1)   # then cut across it, low
        plan = plan_robot_motion(plan_tcp_trajectory(tp, ds=2e-3), arm, part_frame=FRAME)
        _, st = cell.execute(plan, bead_width=8e-3, layer_height=0.03)
        assert any(c["other"] == "deposit" for c in st.collisions)
    finally:
        cell.close()


def test_cosimulation_end_to_end(tmp_path):
    pytest.importorskip("pybullet")
    from openwaam.cosim import run_cosimulation
    from openwaam.partscale import ThermalConfig
    proc = Process()
    tp = Toolpath.wall(0.03, 2, 1.6e-3, proc.travel_speed, interpass_dwell=2.0)
    out = run_cosimulation(get_material("ER70S-6"), proc, tp, 7e-3, part_frame=FRAME,
                           thermal_cfg=ThermalConfig(voxel=1.5e-3, substrate_thickness=6e-3,
                                                     substrate_margin=8e-3, final_cooling=2.0),
                           outdir=tmp_path, n_frames=4, verbose=False)
    assert out["thermal"].summary()["peak_temperature"] > 1800
    assert out["executed"].info["executed_by"] == "pybullet"
    assert (tmp_path / "robot_cell.gif").exists() and (tmp_path / "robot_cell.png").exists()


# ---- backlash in the gearboxes
P0_BL, P1_BL = np.array([0.95, -0.03, 0.45]), np.array([0.95, 0.03, 0.45])    # along base Y: mostly axis 1, which gravity does not load


def _reversal(drive):
    from openwaam.robot.bullet import bidirectional_test
    return bidirectional_test(P0_BL, P1_BL, speed=0.010, stations=3, hold=1.0, drive=drive)


def test_no_lost_motion_no_reversal_error():
    pytest.importorskip("pybullet")
    from openwaam.robot.bullet import DriveModel
    r = _reversal(DriveModel(backlash=(0.0,) * 6, link_friction=(0.0,) * 6))
    assert r["reversal_error_max"] < 15e-6


def test_backlash_shows_at_the_tool():
    pytest.importorskip("pybullet")
    from openwaam.robot.bullet import DriveModel
    gap = 2.0e-4                                                              # rad
    r = _reversal(DriveModel(backlash=(gap, 0, 0, 0, 0, 0), link_friction=(3.0, 0, 0, 0, 0, 0)))
    assert r["reversal_error_max"] == pytest.approx(gap * 0.95 + 2 * 3.0 / 6.0e5 * 0.95, rel=0.25)   # gap plus friction wind-up, at 0.95 m


def test_default_backlash_matches_measured():
    # ABB IRB 1600 at 10 mm/s: bidirectional repeatability of roughly 40 to 130 micrometres (Slamani et al. 2012)
    pytest.importorskip("pybullet")
    r = _reversal(None)
    assert 40e-6 < r["reversal_error_max"] < 130e-6


def test_arm_with_backlash_holds():
    pytest.importorskip("pybullet")
    from openwaam.robot.bullet import BulletCell, FlexibleJointController
    cell = BulletCell("abb_irb2600")
    try:
        ctl = FlexibleJointController(cell)
        ctl.reset(cell.arm.q_home)
        p0 = cell.tcp_world()
        for _ in range(2000):
            ctl.step()
        assert np.linalg.norm(cell.tcp_world() - p0) < 60e-6
    finally:
        cell.close()
