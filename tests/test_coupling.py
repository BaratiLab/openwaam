"""Physical robot dynamics and the two-way robot <-> melt-pool coupling."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from openwaam import Process, get_material
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim
from openwaam.robot import get_arm, weave_trajectory
from openwaam.robot.kinematics import data_path, translate

FRAME = translate(1.0, 0.0, 0.35)
STEEL = get_material("ER70S-6")


def test_link_masses_add_up_to_the_catalogue_weight():
    root = ET.parse(data_path("abb_irb2600", "irb2600_12_165_torch.urdf")).getroot()
    arm = sum(float(l.find("inertial/mass").get("value")) for l in root.findall("link")
              if l.get("name").startswith(("base_link", "link_")))
    assert arm == pytest.approx(272.0, rel=1e-3)
    for l in root.findall("link"):
        i = l.find("inertial/inertia")
        I = np.array([[float(i.get("ixx")), float(i.get("ixy")), float(i.get("ixz"))],
                      [float(i.get("ixy")), float(i.get("iyy")), float(i.get("iyz"))],
                      [float(i.get("ixz")), float(i.get("iyz")), float(i.get("izz"))]])
        assert np.all(np.linalg.eigvalsh(I) > 0)          # physically valid tensors


def test_weave_trajectory():
    tr = weave_trajectory([0, 0, 0.002], [0.016, 0, 0.002], 0.008, amplitude=0.002, frequency=3.0)
    assert tr.duration == pytest.approx(2.0)
    assert np.abs(tr.pos[:, 1]).max() == pytest.approx(0.002, rel=0.02)
    assert abs(tr.pos[0, 1]) < 1e-9 and abs(tr.pos[-1, 1]) < 1e-9
    assert np.allclose(np.diff(tr.pos[:, 0]) / np.diff(tr.t), 0.008)


def test_meltpool_follows_external_torch_and_current():
    sim = MeltPoolSim(STEEL, Process(current=150, voltage=20), MeltPoolConfig(lx=8e-3, ly=4e-3, lz=6e-3, h=0.5e-3))
    p0, q0, f0 = sim._p_arc, sim._q0, sim.arc_force
    sim.set_arc(120.0)
    assert sim._lor == pytest.approx((120 / 150) ** 2 * 4e-7 * np.pi * 150 ** 2 / (4 * np.pi ** 2))
    assert sim._p_arc < p0 and sim._q0 < q0 and sim.arc_force < f0
    assert sim.P_surface + sim.P_droplets == pytest.approx(0.8 * 20 * 120)
    sim.torch_override = (3e-3, 1e-3)
    assert sim.torch_position() == (3e-3, 1e-3)
    assert sim.surface_height(3e-3, 1e-3) == pytest.approx(sim.cfg.substrate_thickness)


def _cell():
    pytest.importorskip("pybullet")
    from openwaam.robot.bullet import BulletCell
    return BulletCell(get_arm("abb_irb2600"), part_frame=FRAME)


def test_flexible_joints_hold_and_deflect_under_gravity():
    from openwaam.robot.bullet import DriveModel, FlexibleJointController
    cell = _cell()
    try:
        arm = cell.arm
        ctl = FlexibleJointController(cell)
        ctl.reset(arm.q_home)
        ctl.set_reference(arm.q_home, np.zeros(6), np.zeros(6))
        tip0 = arm.fk(arm.q_home)[:3, 3]
        for _ in range(1000):
            ctl.step()
        assert np.linalg.norm(cell.tcp_world() - tip0) < 1e-5          # holds position
        q = cell.joints()[0]
        g = ctl.inverse_dynamics(q, np.zeros(6), np.zeros(6))
        # gear wind-up = torque / stiffness, beyond the half gap on the flank that gravity loads
        loaded = np.abs(g) > 1.0
        assert np.allclose((ctl.theta - q)[loaded], (g / ctl.K + np.sign(g) * ctl.gap)[loaded], atol=2e-5)
        assert np.all(np.abs((ctl.theta - q)[~loaded]) <= ctl.gap[~loaded] + 2e-5)
        assert abs(g[1]) > 100                                         # shoulder really carries the arm
        # without deflection compensation the encoder cannot see the sag at the tool
        ctl2 = FlexibleJointController(cell, DriveModel(deflection_compensation=False))
        ctl2.reset(arm.q_home)
        ctl2.set_reference(arm.q_home, np.zeros(6), np.zeros(6))
        for _ in range(3000):
            ctl2.step()
        sag = tip0[2] - cell.tcp_world()[2]
        assert 1e-4 < sag < 3e-3
    finally:
        cell.close()


def test_flexible_execution_tracks_a_weave():
    from openwaam.robot import plan_robot_motion
    cell = _cell()
    try:
        tr = weave_trajectory([0, 0, 0.002], [0.008, 0, 0.002], 0.008, amplitude=0.002, frequency=3.0)
        plan = plan_robot_motion(tr, cell.arm, part_frame=FRAME)
        done, st = cell.execute(plan, dynamics="flexible")
        assert st.dynamics == "flexible" and not st.torque_saturated
        assert st.max_tcp_error_arc_on < 1e-3
        assert np.ptp(done.pos[:, 1]) > 0.8 * np.ptp(plan.pos[:, 1])   # the weave survives the dynamics
    finally:
        cell.close()


def test_two_way_cosimulation_closes_the_height_loop():
    pytest.importorskip("pybullet")
    from openwaam.cosim import CouplingConfig, RobotMeltPoolCoSim
    cfg = MeltPoolConfig(h=0.6e-3, lx=12e-3, ly=7.2e-3, lz=8.4e-3, substrate_thickness=3.6e-3,
                         torch_x0=3.6e-3, torch_y0=3.6e-3, symmetry_y=False)
    cs = RobotMeltPoolCoSim(STEEL, Process(), cfg, length=0.004, part_frame=FRAME,
                            coupling=CouplingConfig(height_gain=6.0))
    try:
        r = cs.run(t_end=0.4, verbose=False)
    finally:
        cs.close()
    s = r.summary
    # the tool tip starts above the bare plate: CTWD too long, so the arc current is low ...
    assert r.ctwd[0] > 0.016 and r.current[0] < Process().current
    # ... the controller lowers the arm, the pool rises, and the gap closes
    assert r.dz[-1] < -2e-4
    assert abs(r.ctwd[-1] - 0.015) < abs(r.ctwd[0] - 0.015)
    assert r.surface[-1] > 2e-4                               # metal was deposited under the wire
    assert np.abs(r.tcp[:, 2] - (cs.z_ref + r.dz)).max() < 5e-4   # the arm executed the correction
    assert s["tip_error_max"] < 1e-3 and 0 < s["arc_reaction_force"] < 0.1


def test_uncoupled_reference_keeps_current_constant():
    from openwaam.cosim import CouplingConfig, RobotMeltPoolCoSim
    cfg = MeltPoolConfig(h=0.6e-3, lx=12e-3, ly=3.6e-3, lz=8.4e-3, substrate_thickness=3.6e-3, torch_x0=3.6e-3)
    cs = RobotMeltPoolCoSim(STEEL, Process(), cfg, length=0.004,
                            coupling=CouplingConfig(robot_dynamics="none", self_regulation=False,
                                                    height_control=False))
    r = cs.run(t_end=0.1, verbose=False)
    assert np.all(r.current == Process().current) and np.all(r.dz == 0.0)
    assert np.allclose(r.tcp, r.cmd)
