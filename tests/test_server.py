"""The public web server: an uploaded STL or photo becomes a plan, a robot program and a simulated build."""
import io
import json
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pybullet")

from openwaam.solids import VoxelSolid


@pytest.fixture(scope="module")
def stl_bytes(tmp_path_factory):
    p = tmp_path_factory.mktemp("stl") / "block.stl"
    VoxelSolid.extrude(np.ones((30, 20), bool), 2e-3, 0.008, name="block").save_stl(p)      # 60 x 40 x 8 mm, written in metres
    return p.read_bytes()


@pytest.fixture(scope="module")
def png_bytes():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (300, 220), "white")
    d = ImageDraw.Draw(im); d.rectangle([40, 40, 260, 180], fill=(60, 60, 70)); d.ellipse([120, 80, 180, 140], fill="white")
    b = io.BytesIO(); im.save(b, "PNG")
    return b.getvalue()


# ---------------------------------------------------------------- the request, checked before any work is done
def test_spec_defaults_are_valid():
    from openwaam.server.jobs import JobSpec
    s = JobSpec.from_form({"material": "ER70S-6"})
    assert s.material == "ER70S-6" and s.arm == "abb_irb2600" and s.level == "plan"


@pytest.mark.parametrize("field,value", [("material", "unobtainium"), ("arm", "t-800"), ("current", "5000"), ("travel_speed", "0"),
                                         ("size_mm", "9000"), ("level", "everything"), ("current", "abc"), ("units", "furlong")])
def test_spec_rejects_what_the_server_will_not_run(field, value):
    from openwaam.server.jobs import JobSpec, SpecError
    with pytest.raises(SpecError) as e:
        JobSpec.from_form({"material": "ER70S-6", field: value})
    assert field in str(e.value)


# ---------------------------------------------------------------- one job, run directly
def test_plan_job_from_stl_writes_programs_result_and_scene(tmp_path, stl_bytes):
    from openwaam.server.jobs import JobSpec, run_job
    (tmp_path / "input.stl").write_bytes(stl_bytes)
    spec = JobSpec.from_form({"material": "316L", "units": "m", "level": "plan"})
    res = run_job(spec, tmp_path, "input.stl")
    assert res["plan"]["layers"] >= 3 and res["plan"]["weld_length_m"] > 1.0
    assert res["robot"]["all_reachable"] is True
    assert abs(res["part"]["size_mm"][0] - 60) < 6 and abs(res["part"]["size_mm"][2] - 8) < 2
    for name in ("part.gcode", "part.mod", "part.stl", "result.json", "scene.json"):
        assert (tmp_path / name).stat().st_size > 0, name
    assert set(res["files"]) >= {"part.gcode", "part.mod", "part.stl"}
    scene = json.loads((tmp_path / "scene.json").read_text())
    assert len(scene["path"]["t"]) == len(scene["path"]["xyz"]) == len(scene["path"]["arc"]) > 50
    assert len(scene["robot"]["t"]) == len(scene["robot"]["joints"]) >= 10 and len(scene["robot"]["joints"][0]) >= 6
    assert scene["path"]["t"][-1] == pytest.approx(res["robot"]["duration_s"], rel=0.02)
    assert "thermal" not in res


def test_stl_in_millimetres_is_scaled(tmp_path, stl_bytes):
    from openwaam.robot.slicer import load_stl, save_stl
    from openwaam.server.jobs import JobSpec, load_part
    (tmp_path / "m.stl").write_bytes(stl_bytes)
    save_stl(tmp_path / "mm.stl", load_stl(tmp_path / "m.stl") * 1000.0)
    part = load_part(JobSpec.from_form({"material": "316L", "units": "mm"}), tmp_path / "mm.stl")
    assert abs(max(part.size) - 0.060) < 0.006


def test_part_larger_than_the_limit_is_refused(tmp_path, stl_bytes):
    from openwaam.server.jobs import JobSpec, SpecError, load_part
    (tmp_path / "m.stl").write_bytes(stl_bytes)
    with pytest.raises(SpecError) as e:
        load_part(JobSpec.from_form({"material": "316L", "units": "m"}), tmp_path / "m.stl", max_size_m=0.05)
    assert "larger" in str(e.value)


def test_part_from_a_photo_is_extruded_to_the_given_size(tmp_path, png_bytes):
    pytest.importorskip("skimage")
    from openwaam.server.jobs import JobSpec, load_part
    (tmp_path / "input.png").write_bytes(png_bytes)
    part = load_part(JobSpec.from_form({"material": "316L", "image_kind": "extrude", "size_mm": "120", "height_mm": "10"}), tmp_path / "input.png")
    assert abs(max(part.size) - 0.120) < 0.012 and abs(part.height - 0.010) < 0.003


# ---------------------------------------------------------------- the web interface
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient
    from openwaam.server.app import Limits, create_app
    app = create_app(tmp_path_factory.mktemp("jobs"), Limits(max_upload_mb=1.0, jobs_per_hour=50))
    with TestClient(app) as c:
        yield c


def _wait(client, job, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/jobs/{job}").json()
        if s["state"] in ("done", "failed"):
            return s
        time.sleep(0.5)
    raise AssertionError("job did not finish: %s" % s)


def test_page_and_options(client):
    r = client.get("/")
    assert r.status_code == 200 and "OpenWAAM" in r.text and "text/html" in r.headers["content-type"]
    o = client.get("/api/options").json()
    assert "Ti-6Al-4V" in [m["id"] for m in o["materials"]] and "abb_irb2600" in [a["id"] for a in o["arms"]]
    assert o["limits"]["max_upload_mb"] == 1.0


def test_upload_plan_download(client, stl_bytes):
    r = client.post("/api/jobs", data={"material": "ER70S-6", "units": "m", "level": "plan"}, files={"file": ("my part.STL", stl_bytes, "model/stl")})
    assert r.status_code == 202, r.text
    job = r.json()["id"]
    s = _wait(client, job)
    assert s["state"] == "done", s
    assert s["result"]["plan"]["layers"] >= 3
    g = client.get(f"/api/jobs/{job}/files/part.gcode")
    assert g.status_code == 200 and "G1" in g.text
    assert client.get(f"/api/jobs/{job}/files/scene.json").json()["path"]["xyz"]
    assert client.get(f"/api/jobs/{job}/files/../../etc/passwd").status_code in (400, 404)
    assert client.get(f"/api/jobs/{job}/files/input.stl").status_code == 404          # uploads are not served back


def test_upload_is_checked_before_it_is_queued(client, stl_bytes):
    post = lambda data, name, content: client.post("/api/jobs", data=data, files={"file": (name, content, "application/octet-stream")})
    assert post({"material": "ER70S-6"}, "part.exe", b"MZ" * 10).status_code == 400
    assert post({"material": "ER70S-6"}, "part.stl", b"x" * (2 * 1024 * 1024)).status_code == 413
    assert post({"material": "nope"}, "part.stl", stl_bytes).status_code == 422
    assert post({"material": "ER70S-6"}, "part.stl", b"this is not a mesh").status_code == 400
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_a_failing_job_reports_a_reason_not_a_traceback(client, stl_bytes):
    r = client.post("/api/jobs", data={"material": "ER70S-6", "units": "mm"}, files={"file": ("p.stl", stl_bytes, "model/stl")})
    s = _wait(client, r.json()["id"])                       # a 60 mm part read as 0.06 mm: nothing to build
    assert s["state"] == "failed" and "too small" in s["error"] and "Traceback" not in s["error"]


def test_too_many_jobs_from_one_address(tmp_path, stl_bytes):
    from fastapi.testclient import TestClient
    from openwaam.server.app import Limits, create_app
    with TestClient(create_app(tmp_path, Limits(jobs_per_hour=1))) as c:
        post = lambda: c.post("/api/jobs", data={"material": "ER70S-6", "units": "m"}, files={"file": ("p.stl", stl_bytes, "model/stl")})
        assert post().status_code == 202
        assert post().status_code == 429


def test_build_job_adds_the_thermal_simulation_and_stretches_the_clock_by_the_waits(tmp_path, stl_bytes):
    from openwaam.server.jobs import JobSpec, run_job
    (tmp_path / "input.stl").write_bytes(stl_bytes)
    res = run_job(JobSpec.from_form({"material": "ER70S-6", "units": "m", "level": "build", "interpass_C": "150"}), tmp_path, "input.stl")
    th = res["thermal"]
    assert th["build_time_s"] >= res["plan"]["arc_time_s"] and th["interpass_wait_s"] > 0
    assert res["cost"]["total"] > 0 and "defect_map.png" in res["files"] and "history_maps.png" in res["files"]
    scene = json.loads((tmp_path / "scene.json").read_text())
    assert sum(scene["waits"]) == pytest.approx(th["interpass_wait_s"], rel=0.02)
    assert scene["path"]["t"][-1] == pytest.approx(res["robot"]["duration_s"] + th["interpass_wait_s"], rel=0.02)


# ---------------------------------------------------------------- the full record: melt pool, defect modes, sealed report
def test_spec_takes_the_full_level_and_optional_limits():
    from openwaam.server.jobs import JobSpec, SpecError
    s = JobSpec.from_form({"material": "316L", "level": "full", "max_build_time_h": "3", "max_distortion_mm": "2"})
    c = s.criteria()
    assert s.level == "full" and c.max_build_time_s == 3 * 3600 and c.max_distortion_mm == 2 and c.min_boiling_margin_C is None
    with pytest.raises(SpecError):
        JobSpec.from_form({"material": "316L", "max_distortion_mm": "-1"})


@pytest.fixture(scope="module")
def full_job(tmp_path_factory, stl_bytes):
    from openwaam.server.jobs import JobSpec, run_job
    d = tmp_path_factory.mktemp("full")
    (d / "input.stl").write_bytes(stl_bytes)
    spec = JobSpec.from_form({"material": "ER70S-6", "units": "m", "level": "full", "max_build_time_h": "0.01", "min_boiling_margin_C": "100"})
    res = run_job(spec, d, "input.stl", pool_options=dict(h=1.0e-3, t_end=0.25, frames=6))      # a coarse, short pool so that the test is quick
    return d, res


def test_full_job_writes_a_sealed_record_with_pool_and_distortion_checks(full_job):
    from openwaam.certify import verify_record
    d, res = full_job
    rec = res["record"]
    ids = {c["id"] for c in rec["checks"]}
    assert {"build_time", "distortion", "pool_boiling_margin", "lack_of_fusion_fraction"} <= ids
    by = {c["id"]: c for c in rec["checks"]}
    assert by["build_time"]["result"] == "fail" and by["pool_boiling_margin"]["result"] in ("pass", "fail")      # limits were given
    assert by["distortion"]["result"] == "not evaluated" and by["distortion"]["value"] is not None             # recorded, no limit
    assert rec["verdict"] == "does not meet the stated limits" and "build_time" in rec["failed"]
    assert {"report.html", "record.json"} <= set(res["files"])
    assert verify_record(str(d / "record.json"))["ok"] is True
    assert res["distortion"]["max_displacement_mm"] > 0


def test_full_job_writes_melt_pool_frames_for_the_page(full_job):
    import base64
    d, res = full_job
    pool = json.loads((d / "pool.json").read_text())
    nx, ny, nz = pool["shape"]
    assert len(pool["frames"]) >= 4 and pool["t"][-1] == pytest.approx(0.25, abs=0.06)
    f = pool["frames"][-1]
    assert len(base64.b64decode(f["side"])) == nx * nz and len(base64.b64decode(f["top"])) == nx * ny
    assert pool["T_range_C"][1] > pool["liquidus_C"] > pool["T_range_C"][0]
    assert len(pool["series"]["peak_C"]) == len(pool["frames"]) and max(pool["series"]["peak_C"]) > pool["liquidus_C"]
    assert res["pool"]["bead_width_mm"] > 0


def test_build_and_full_jobs_write_defect_modes_for_the_page(full_job):
    d, res = full_job
    df = json.loads((d / "defects.json").read_text())
    assert df["voxel_mm"] > 0 and len(df["shell"]) > 20 and all(len(v) == 3 for v in df["shell"][:5])
    assert set(df["modes"]) == {"lack_of_fusion", "porosity", "both"}
    n = sum(len(v) for v in df["modes"].values())
    assert n == df["counts"]["lack_of_fusion"] + df["counts"]["porosity"] + df["counts"]["both"]
    assert isinstance(df["regions"], list) and (not df["regions"] or {"type", "volume_mm3", "cause"} <= set(df["regions"][0]))


def test_report_is_served_sandboxed(client, tmp_path_factory):
    # a finished job folder placed where the server looks
    import os, shutil
    job = "ab" * 16
    d = os.path.join(client.app.state.workdir, job); os.makedirs(d)
    open(os.path.join(d, "report.html"), "w").write("<h1>record</h1>")
    json.dump({"state": "done"}, open(os.path.join(d, "status.json"), "w")); json.dump({}, open(os.path.join(d, "result.json"), "w"))
    r = client.get(f"/api/jobs/{job}/files/report.html")
    assert r.status_code == 200 and "sandbox" in r.headers.get("content-security-policy", "") and r.headers.get("x-content-type-options") == "nosniff"
