"""Distortion as a function of the package: bead directions from the thermal model, named settings."""
import numpy as np
import pytest

from openwaam import Process, get_material
from openwaam.partscale import DISTORTION_SETTINGS, InherentStrainModel, ThermalConfig, ThermalModel, estimate_distortion
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory


def _thermal(along="x"):
    p = Process(travel_speed=0.01)
    bead = BeadModel(width=0.006, height=0.002)
    tp = Toolpath.wall(0.06, 2, 0.002, p.travel_speed, bead, interpass_dwell=2.0)
    if along == "y":                                         # the same wall turned a quarter
        for s in tp.segments:
            s.p0 = np.array([-s.p0[1], s.p0[0], s.p0[2]]); s.p1 = np.array([-s.p1[1], s.p1[0], s.p1[2]])
    tr = plan_tcp_trajectory(tp, ds=2e-3)
    cfg = ThermalConfig(voxel=2e-3, substrate_thickness=4e-3, substrate_margin=8e-3, final_cooling=5.0)
    m = ThermalModel(get_material("ER70S-6"), p, tr, 0.006, 0.002, cfg)
    m.run(verbose=False)
    return m


def test_settings_are_named_and_say_where_they_were_calibrated():
    assert DISTORTION_SETTINGS["wall"]["fractions"] == (1.0, 0.0, 0.0)
    assert DISTORTION_SETTINGS["block"]["fractions"] == (0.35, 1.5, 0.0)
    assert all("calibrated_on" in s and "fails_on" in s for s in DISTORTION_SETTINGS.values())


def test_thermal_model_records_the_direction_of_every_bead():
    m = _thermal("y")
    d = m.bead_direction()
    born = m.t_act[:, :, m.nsub:] < 1e29
    assert d.shape == m.t_act.shape + (3,)
    v = d[:, :, m.nsub:][born]
    assert np.allclose(np.abs(v[:, 1]), 1.0, atol=1e-6) and np.allclose(v[:, 0], 0.0, atol=1e-6)


def test_from_thermal_with_a_setting_builds_a_strain_field_along_the_beads():
    fem = InherentStrainModel.from_thermal(_thermal("y"), coarsen=(1, 1, 1), setting="wall")
    dep = fem.active & (fem.group >= 0)
    assert fem.yield_cap and fem.eps_field is not None
    e = fem.eps_field[dep]
    assert np.all(e[:, 1] < -1e-3) and np.allclose(e[:, 0], 0.0, atol=1e-9)      # shrinks along y only
    assert fem.eps_sub is not None and np.abs(fem.eps_sub).max() > 0             # the plate under the bead yields too


def test_wall_along_y_bows_like_the_same_wall_along_x():
    rx = InherentStrainModel.from_thermal(_thermal("x"), coarsen=(1, 1, 1), setting="wall").run()
    ry = InherentStrainModel.from_thermal(_thermal("y"), coarsen=(1, 1, 1), setting="wall").run()
    bx, by = rx.summary()["substrate_bow"], ry.summary()["substrate_bow"]
    assert bx > 1e-6 and by == pytest.approx(bx, rel=0.1)


def test_estimate_distortion_reports_its_setting_and_its_limits():
    out = estimate_distortion(_thermal("x"), setting="block", coarsen=(1, 1, 1))
    assert out["setting"] == "block" and out["max_displacement"] > 0
    assert "order of magnitude" in out["confidence"]
    assert out["result"].u.shape[-1] == 3
    with pytest.raises(ValueError):
        estimate_distortion(_thermal("x"), setting="no such setting")


def test_metal_laid_before_what_holds_it_waits_until_it_is_attached():
    """A coarse element can be born a step before the element that joins it to the part (a blade tip ahead of
    its root). On its own it is a free body; it has to wait, and still shrink once it is attached."""
    from openwaam import get_material
    from openwaam.partscale import InherentStrainModel
    act = np.zeros((5, 1, 4), bool); grp = -np.ones(act.shape, int)
    act[:, :, 0] = True                                   # plate
    act[2, 0, 1:] = True; grp[2, 0, 1] = 1; grp[2, 0, 2] = 0; grp[2, 0, 3] = 2     # the middle of the post is laid first
    fem = InherentStrainModel(get_material("ER70S-6"), act, grp, (2e-3, 2e-3, 2e-3), inherent_strain=(-1e-3, -1e-3, 0.0))
    r = fem.run(clamp="bottom")
    assert np.isfinite(r.u).all() and np.abs(r.u).max() > 0
    top = np.abs(r.u[2:4, :, 3:, 0]).max()                # the post's upper part has shrunk sideways
    assert top > 1e-7


def test_only_elements_joined_to_the_clamp_by_faces_are_solved():
    from openwaam import get_material
    from openwaam.partscale import InherentStrainModel
    act = np.zeros((4, 1, 4), bool); act[:, :, 0] = True
    act[1, 0, 2] = True                                   # floats above the plate
    act[3, 0, 1] = True                                   # sits on the plate
    fem = InherentStrainModel(get_material("ER70S-6"), act, np.zeros(act.shape, int), (2e-3,) * 3)
    fixed_nodes = np.zeros(fem.nn, bool); fixed_nodes[:, :, 0] = True
    att = fem._attached(act, fixed_nodes)
    assert not att[1, 0, 2] and att[3, 0, 1] and att[:, :, 0].all()
