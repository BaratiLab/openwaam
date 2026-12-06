"""Melt-pool checks in the build record: evidence from a resolved pool run, limits that are off until set."""
import numpy as np
import pytest

from openwaam.certify import AcceptanceCriteria, certify_part, pool_evidence, simulate_pool
from openwaam.materials import get_material
from openwaam.meltpool import MeltPoolConfig
from openwaam.process import Process
from openwaam.solids import VoxelSolid

POOL_IDS = {"pool_penetration", "pool_dilution", "pool_bead_width", "pool_bead_height", "pool_width_to_wall",
            "pool_boiling_margin", "pool_steadiness"}


def _pool(location="hub", penetration=1.2, dilution=0.3, bead_w=8.0, bead_h=2.0, pool_w=9.0, peak_C=2300.0, boil_C=2800.0,
          drift=0.02, touches=False, plan_w=8.0, plan_h=2.0, wall=None):
    """A pool evidence block as pool_evidence writes it, with chosen numbers."""
    return dict(location=location, material="ER70S-6", grid_mm=0.25, time_s=1.0, initial_temperature_C=150.0,
                pool_mm=dict(length=12.0, width=pool_w, depth=penetration),
                bead_mm=dict(height=bead_h, width=bead_w, penetration=penetration), dilution=dilution,
                peak_temperature_C=peak_C, boiling_temperature_C=boil_C, boiling_margin_C=boil_C - peak_C,
                planned_bead_width_mm=plan_w, planned_layer_height_mm=plan_h,
                bead_width_error=abs(bead_w - plan_w) / plan_w, bead_height_error=abs(bead_h - plan_h) / plan_h,
                wall_thickness_mm=wall, pool_width_to_wall=None if wall is None else pool_w / wall,
                pool_length_drift=drift, touches_domain=touches, note="")


def _bar():
    return VoxelSolid(np.ones((24, 6, 6), dtype=bool), 1.5e-3, "bar")


def _record(tmp_path, pools, **limits):
    return certify_part(_bar(), material="ER70S-6", outdir=str(tmp_path), voxel=3e-3, verbose=False, distortion=None,
                        criteria=AcceptanceCriteria(**limits), pools=pools)


def _by_id(rec):
    return {c["id"]: c for c in rec["checks"]}


def test_pool_limits_are_off_until_the_user_sets_them():
    c = AcceptanceCriteria()
    for name in ("min_pool_penetration_mm", "max_dilution", "max_bead_width_error", "max_bead_height_error",
                 "max_pool_width_to_wall", "min_boiling_margin_C", "max_pool_length_drift"):
        assert getattr(c, name) is None, name


def test_a_resolved_pool_run_gives_the_evidence_block():
    mat = get_material("ER70S-6")
    cfg = MeltPoolConfig(lx=14e-3, ly=5e-3, lz=9e-3, h=0.5e-3, substrate_thickness=4e-3, torch_x0=4e-3)
    ev = simulate_pool(mat, Process(), 0.25, location="first layer", config=cfg, layer_height=2e-3, bead_width=6e-3, wall_thickness=8e-3)
    assert ev["location"] == "first layer" and ev["grid_mm"] == pytest.approx(0.5) and ev["time_s"] == pytest.approx(0.25, abs=0.01)
    assert ev["pool_mm"]["width"] > 0 and ev["bead_mm"]["height"] > 0
    assert 0.0 <= ev["dilution"] < 1.0
    assert ev["boiling_margin_C"] == pytest.approx(mat.T_boil - 273.15 - ev["peak_temperature_C"])
    assert ev["bead_width_error"] == pytest.approx(abs(ev["bead_mm"]["width"] - 6.0) / 6.0)
    assert ev["pool_width_to_wall"] == pytest.approx(ev["pool_mm"]["width"] / 8.0)
    assert ev["pool_length_drift"] is not None and ev["pool_length_drift"] >= 0
    assert ev["touches_domain"] in (True, False)


def test_without_a_history_the_steadiness_is_not_claimed():
    from openwaam.meltpool import MeltPoolSim
    sim = MeltPoolSim(get_material("ER70S-6"), Process(), MeltPoolConfig(lx=8e-3, ly=4e-3, lz=6e-3, h=0.5e-3))
    ev = pool_evidence(sim, location="start")
    assert ev["pool_length_drift"] is None and ev["bead_width_error"] is None and ev["pool_width_to_wall"] is None


def test_record_without_a_pool_run_leaves_the_pool_checks_unevaluated(tmp_path):
    rec = _record(tmp_path, None, min_pool_penetration_mm=0.5)
    checks = _by_id(rec)
    assert POOL_IDS <= set(checks)
    assert all(checks[i]["result"] == "not evaluated" for i in POOL_IDS)
    assert rec["evidence"]["melt_pool"] is None and rec["verdict"] == "meets the stated limits"


def test_the_worst_location_decides_each_pool_check(tmp_path):
    pools = [_pool("hub", penetration=1.2, dilution=0.30, peak_C=2300.0), _pool("blade", penetration=0.3, dilution=0.10, peak_C=2750.0, wall=6.0)]
    rec = _record(tmp_path, pools, min_pool_penetration_mm=0.5, max_dilution=0.4, min_boiling_margin_C=100.0,
                  max_pool_width_to_wall=1.2, max_bead_width_error=0.2, max_bead_height_error=0.2, max_pool_length_drift=0.05)
    c = _by_id(rec)
    assert c["pool_penetration"]["result"] == "fail" and c["pool_penetration"]["value"] == pytest.approx(0.3)
    assert "blade" in c["pool_penetration"]["basis"]
    assert c["pool_dilution"]["result"] == "pass" and c["pool_dilution"]["value"] == pytest.approx(0.30)
    assert c["pool_boiling_margin"]["result"] == "fail" and c["pool_boiling_margin"]["value"] == pytest.approx(50.0)
    assert c["pool_width_to_wall"]["result"] == "fail" and c["pool_width_to_wall"]["value"] == pytest.approx(1.5)
    assert c["pool_bead_width"]["result"] == "pass" and c["pool_steadiness"]["result"] == "pass"
    assert rec["verdict"] == "does not meet the stated limits" and "pool_penetration" in rec["failed_checks"]
    assert [p["location"] for p in rec["evidence"]["melt_pool"]] == ["hub", "blade"]
    html = (tmp_path / "report.html").read_text()
    assert "Melt pool" in html and "blade" in html


def test_a_pool_that_reaches_the_side_of_its_domain_is_not_judged(tmp_path):
    rec = _record(tmp_path, [_pool("hub", penetration=0.1, touches=True)], min_pool_penetration_mm=0.5, min_boiling_margin_C=100.0)
    c = _by_id(rec)
    assert c["pool_penetration"]["result"] == "not evaluated" and c["pool_penetration"]["value"] is None
    assert "domain" in c["pool_penetration"]["basis"]
    assert rec["verdict"] == "meets the stated limits"
