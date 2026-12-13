"""Robustness of the part route (0.15): resolved heat source, source depth, deposit superheat, plate fusion at the
interface, distortion fallbacks and warnings instead of stops. The model defaults (ThermalConfig) are unchanged."""
import numpy as np
import pytest

from openwaam import Process, get_material
from openwaam.defects import DefectMapCriteria, defect_map
from openwaam.partscale import ThermalConfig, ThermalModel, estimate_distortion_checked, plausible_distortion
from openwaam.robot import Toolpath, plan_tcp_trajectory
from openwaam.workflow import deposit_superheat_for

STEEL = get_material("ER70S-6")
CMT = Process(current=110, voltage=11.4, efficiency=0.8, wire_feed_speed=2.5 / 60, wire_diameter=1.2e-3, travel_speed=0.01667)


def _line(z=1.4e-3):
    tp = Toolpath(travel_speed=CMT.travel_speed)
    tp.weld([[0, 0, z], [0.03, 0, z]])
    return plan_tcp_trajectory(tp, ds=1e-3, accel=100)


def _model(**cfg):
    c = ThermalConfig(voxel=1.5e-3, substrate_thickness=6e-3, substrate_margin=6e-3, final_cooling=0, **cfg)
    return ThermalModel(STEEL, CMT, _line(), 2.0e-3, 1.4e-3, c)


def test_model_defaults_are_unchanged_and_warn_about_a_narrow_source():
    m = _model()
    assert m.goldak["a"] == pytest.approx(0.6 * 2.0e-3) and m.goldak["cf"] == pytest.approx(0.6 * 2.0e-3)
    assert m.cfg.source_depth == 0.0 and m.cfg.deposit_superheat == 100.0
    assert any("under-resolved" in w for w in m.warnings)


def test_min_source_cells_widens_only_a_derived_source():
    m = _model(min_source_cells=1.75)
    assert m.goldak["a"] == pytest.approx(1.75 * 1.5e-3) and m.goldak["cf"] == pytest.approx(1.75 * 1.5e-3)
    assert not any("under-resolved" in w for w in m.warnings)
    m = _model(min_source_cells=1.75, goldak_a=1.0e-3)            # an explicit value is the user's: kept, with a warning
    assert m.goldak["a"] == pytest.approx(1.0e-3) and any("under-resolved" in w for w in m.warnings)


def test_source_depth_moves_the_source_down():
    m0, m1 = _model(), _model(source_depth=1.4e-3)
    t = 0.5
    assert m0._torch_state(t)[0][2] - m1._torch_state(t)[0][2] == pytest.approx(1.4e-3)


def test_deposit_superheat_is_500_K_unless_the_deposit_would_take_most_of_the_arc():
    assert deposit_superheat_for(CMT, STEEL) == 500.0
    cold = Process(current=60, voltage=10, efficiency=0.8, wire_feed_speed=8 / 60, wire_diameter=1.2e-3, travel_speed=0.01)
    sh = deposit_superheat_for(cold, STEEL)
    assert sh == 100.0 or 100.0 <= sh < 500.0


def test_a_resolved_source_lowers_the_peak():
    hot = _model(deposit=False)
    hot.run(verbose=False)
    ok = _model(deposit=False, min_source_cells=1.75)
    ok.run(verbose=False)
    assert ok.summary()["peak_temperature"] < hot.summary()["peak_temperature"]


def _fields(n=(8, 8, 4), d=1e-3, plate=1450.0, first=2000.0):
    born = np.ones(n, bool)
    k = np.arange(n[2])[None, None, :] * np.ones(n)
    pk = np.full(n, 2000.0)
    pk[:, :, 0] = first
    return dict(born=born, layer=k.astype(int), t_act=k * 100.0, peak_temperature=pk, time_liquid=np.full(n, 3.0),
                time_above_critical=np.zeros(n), reheat_peak=np.full(n, 1900.0), solidification_time=np.full(n, 1.0),
                cooling_rate=np.full(n, 150.0), landing_temperature=np.full(n, 500.0), plate_reheat_peak=np.full(n[:2], plate),
                x=(np.arange(n[0]) + 0.5) * d, y=(np.arange(n[1]) + 0.5) * d, z=(np.arange(n[2]) + 0.5) * d,
                d=np.array([d, d, d]), T_critical=1373.0, T_solidus=1750.0, T_liquidus=1800.0, T_boil=3100.0)


def test_plate_fusion_is_judged_at_the_interface_by_default():
    f = _fields(plate=1500.0, first=2100.0)                     # plate cell centre below the solidus, face above it
    assert defect_map(f).summary()["lack_of_fusion"]["fraction"] == 0.0
    centre = defect_map(f, map_criteria=DefectMapCriteria(plate_fusion_at="centre"))
    assert centre.summary()["lack_of_fusion"]["voxels"] == 64
    cold = _fields(plate=700.0, first=1900.0)                   # a plate that stays cold is still flagged
    assert defect_map(cold).summary()["lack_of_fusion"]["voxels"] == 64


class _Thermal:
    T = np.zeros((100, 100, 40))
    d = np.array([1e-3, 1e-3, 1e-3])


def test_implausible_distortion_is_recognised():
    assert plausible_distortion(dict(max_displacement=1e-3, substrate_bow=5e-4), _Thermal) is None
    assert plausible_distortion(dict(max_displacement=3.8e9, substrate_bow=1e-3), _Thermal)
    assert plausible_distortion(dict(max_displacement=float("nan"), substrate_bow=1e-3), _Thermal)


def test_distortion_falls_back_to_another_setting(monkeypatch):
    import openwaam.partscale.mechanics as mech

    def fake(thermal, setting="isotropic", clamp="bottom", **kw):
        if setting == "isotropic":
            return dict(max_displacement=3.8e9, substrate_bow=1e-3, setting=setting)
        if setting == "block":
            raise RuntimeError("did not converge")
        return dict(max_displacement=2e-4, substrate_bow=1e-4, setting=setting)
    monkeypatch.setattr(mech, "estimate_distortion", fake)
    dist, warns = estimate_distortion_checked(_Thermal, setting="isotropic")
    assert dist["setting"] == "wall" and dist["requested_setting"] == "isotropic" and len(warns) == 3
    monkeypatch.setattr(mech, "estimate_distortion", lambda *a, **k: dict(max_displacement=float("inf"), substrate_bow=0.0))
    dist, warns = estimate_distortion_checked(_Thermal)
    assert dist is None and "not evaluated" in warns[-1]


def test_a_voxel_wider_than_the_track_spacing_is_reported():
    c = ThermalConfig(voxel=3e-3, substrate_thickness=6e-3, substrate_margin=6e-3, final_cooling=0)
    m = ThermalModel(STEEL, CMT, _line(), 2.0e-3, 1.4e-3, c)
    assert any("wider than the track spacing" in w for w in m.warnings)
    assert not any("wider than the track spacing" in w for w in _model().warnings)
