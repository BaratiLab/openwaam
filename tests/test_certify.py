"""Digital build record: evidence, acceptance checks, a seal, and a comparison with the as-built log."""
import json

import numpy as np
import pytest

from openwaam.certify import AcceptanceCriteria, certify_part, compare_with_log, verify_record
from openwaam.solids import VoxelSolid


@pytest.fixture(scope="module")
def record_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("cert")
    solid = VoxelSolid(np.ones((24, 6, 6), dtype=bool), 1.5e-3, "bar")
    certify_part(solid, material="ER70S-6", outdir=str(out), voxel=3e-3, interpass_temperature=423.15,
                 part_id="BAR-001", distortion="isotropic", verbose=False)
    return out


def test_record_holds_identity_evidence_checks_and_a_verdict(record_dir):
    rec = json.loads((record_dir / "record.json").read_text())
    assert rec["kind"] == "simulation-based build record" and "not a certificate" in rec["statement"]
    assert rec["part"]["id"] == "BAR-001" and len(rec["part"]["geometry_sha256"]) == 64
    assert rec["software"]["name"] == "openwaam" and rec["software"]["version"]
    assert rec["process"]["current_A"] > 0 and "current_for_this_wire_feed_A" in rec["process"]
    assert len(rec["layers"]) == rec["plan"]["layers"] and {"index", "start_s", "wait_s"} <= set(rec["layers"][0])
    assert {"lack_of_fusion", "porosity"} <= set(rec["evidence"]["defect_map"]["summary"])
    ids = {c["id"] for c in rec["checks"]}
    assert {"lack_of_fusion_fraction", "largest_lack_of_fusion_region", "porosity_fraction", "interpass_temperature",
            "robot_reach", "distortion"} <= ids
    assert all(c["result"] in ("pass", "fail", "not evaluated") and c["confidence"] for c in rec["checks"])
    assert rec["verdict"] in ("meets the stated limits", "does not meet the stated limits")
    assert any("temperature" in k for k in rec["model_status"])


def test_record_comes_with_a_report_a_map_and_the_programs(record_dir):
    for f in ("report.html", "defect_map.png", "defect_regions.csv", "defect_map.vtk", "part.stl", "part.gcode", "part.mod"):
        assert (record_dir / f).exists(), f
    html = (record_dir / "report.html").read_text()
    assert "Not a certificate of conformity" in html and "BAR-001" in html and "data:image/png;base64" in html


def test_seal_detects_a_changed_file_and_a_changed_record(record_dir, tmp_path):
    assert verify_record(record_dir / "record.json")["ok"]
    import shutil
    d = tmp_path / "copy"; shutil.copytree(record_dir, d)
    (d / "part.gcode").write_text((d / "part.gcode").read_text() + "G0 X0\n")
    v = verify_record(d / "record.json")
    assert not v["ok"] and any("part.gcode" in p for p in v["problems"])
    d2 = tmp_path / "copy2"; shutil.copytree(record_dir, d2)
    rec = json.loads((d2 / "record.json").read_text()); rec["verdict"] = "meets the stated limits"; rec["checks"][0]["value"] = 0.0
    (d2 / "record.json").write_text(json.dumps(rec, indent=1))
    v2 = verify_record(d2 / "record.json")
    assert not v2["ok"] and any("seal" in p for p in v2["problems"])


def test_a_stricter_limit_turns_the_verdict(tmp_path):
    solid = VoxelSolid(np.ones((24, 6, 6), dtype=bool), 1.5e-3, "bar")
    rec = certify_part(solid, material="ER70S-6", outdir=str(tmp_path), voxel=3e-3, verbose=False, distortion=None,
                       criteria=AcceptanceCriteria(max_build_time_s=1.0))
    c = next(c for c in rec["checks"] if c["id"] == "build_time")
    assert c["result"] == "fail" and rec["verdict"] == "does not meet the stated limits"
    assert next(c for c in rec["checks"] if c["id"] == "distortion")["result"] == "not evaluated"


def test_as_built_log_is_compared_with_the_plan_and_sealed(record_dir, tmp_path):
    rec = json.loads((record_dir / "record.json").read_text())
    I, n = rec["process"]["current_A"], len(rec["layers"])
    rows = ["layer,current_A,voltage_V,travel_speed_mm_s,interpass_temperature_C"]
    for k in range(n):
        cur = I * (1.20 if k == 1 else 1.01)                                    # layer 2 ran 20 % hot
        rows.append(f"{k + 1},{cur:.1f},{rec['process']['voltage_V']:.1f},{rec['process']['travel_speed_mm_s']:.2f},{120 if k else 25}")
    log = tmp_path / "log.csv"; log.write_text("\n".join(rows) + "\n")
    out = compare_with_log(record_dir / "record.json", log, out=tmp_path / "record_as_built.json")
    ab = out["as_built"]
    assert ab["layers_logged"] == n and ab["verdict"] == "deviates from the plan"
    dev = [d for d in ab["deviations"] if d["quantity"] == "current_A"]
    assert len(dev) == 1 and dev[0]["layer"] == 2
    v = verify_record(tmp_path / "record_as_built.json", base=record_dir)
    assert v["ok"], v["problems"]


def test_defect_limits_are_off_until_the_user_sets_them():
    """The flagged fractions change with the grid and are not calibrated, so no default verdict rests on them."""
    c = AcceptanceCriteria()
    assert c.max_lack_of_fusion_fraction is None and c.max_porosity_fraction is None
    assert c.max_lack_of_fusion_region_mm3 is None and c.max_porosity_region_mm3 is None


def test_the_record_carries_the_cost_of_the_build(record_dir):
    rec = json.loads((record_dir / "record.json").read_text())
    c = rec["evidence"]["cost"]
    assert c["total"] > 0 and c["currency"] == "GBP" and "assumptions" in c["note"]
    assert abs(sum(c["shares"].values()) - 1.0) < 1e-9
