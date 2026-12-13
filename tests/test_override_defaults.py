"""tools/override_defaults.py: each kind of override must change what the package computes, not only a stored value.

Every check runs in its own Python process, because overrides change the process they run in.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools"


def run(code, env=None):
    src = "import sys; sys.path.insert(0, %r)\nimport override_defaults as od\n" % str(TOOLS) + textwrap.dedent(code)
    r = subprocess.run([sys.executable, "-c", src], cwd=REPO, capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_named_knobs_resolve():
    out = run("print(od._check_knob_addresses())")
    assert out.strip() == "[]"


def test_bead_shape_and_spacing():
    out = run("""
        from openwaam import Process
        from openwaam.robot import BeadModel
        p = Process(current=110, voltage=11.4, wire_feed_speed=2.5/60, travel_speed=16.67e-3)
        b0 = BeadModel.from_process(p)
        od.apply({"bead.aspect_ratio": 1.263, "bead.step_over_factor": 0.83})
        b = BeadModel.from_process(p)
        print(round(1e3*b0.width, 2), round(1e3*b.width, 2), round(1e3*b.height, 2), round(b.step_over/b.width, 3), round(b.area/p.bead_area, 6))
    """).split()
    assert out[0] == "3.81" and out[1] == "2.29" and out[2] == "1.81" and out[3] == "0.83" and out[4] == "1.0"


def test_plan_hook_spacing_and_layer():
    out = run("""
        import numpy as np
        from openwaam import Process
        from openwaam.solids import VoxelSolid
        import openwaam.workflow as wf
        od.apply({"bead.aspect_ratio": 1.263, "plan.step_over_mm": 2.0, "plan.part_position_m": [1.0, 0.1, 0.3]})
        occ = np.ones((20, 20, 6), bool)
        part = VoxelSolid(occ, 1e-3, name="block")
        p = Process(current=110, voltage=11.4, wire_feed_speed=2.5/60, travel_speed=16.67e-3)
        plan = wf.plan_build(part, p, arm=None)
        print(round(1e3*plan.step_over, 3), round(1e3*plan.layer_height, 3), round(1e3*p.bead_area/2.0e-3, 3), plan.part_frame[:3, 3].tolist())
    """)
    so, lh, expect = out.split()[:3]
    assert so == "2.0" and lh == expect
    assert "[1.0, 0.1, 0.3]" in out


def test_material_field_reaches_all_copies():
    out = run("""
        od.apply({"openwaam.materials:MATERIALS[ER70S-6].rho": 7850,
                  "materials.add": {"S355": {"base": "ER70S-6", "name": "S355 plate", "yield_stress": 355e6}}})
        import openwaam, openwaam.server.jobs as jobs
        from openwaam.server.jobs import JobSpec
        print(openwaam.get_material("ER70S-6").rho, jobs.get_material("ER70S-6").rho, openwaam.get_material("S355").yield_stress,
              JobSpec.from_form({"material": "S355"}).material)
    """).split()
    assert out == ["7850.0", "7850.0", "355000000.0", "S355"]


def test_field_default_and_force():
    out = run("""
        od.apply({"process.arc_efficiency": 0.85, "thermal.monitor_dt_s": 0.5, "openwaam.partscale.thermal:ThermalConfig.h_base": 50})
        from openwaam import Process
        from openwaam.partscale import ThermalConfig
        print(Process().efficiency, Process(efficiency=0.7).efficiency, ThermalConfig(monitor_dt=2.0).monitor_dt,
              ThermalConfig().h_base, ThermalConfig(h_base=10).h_base)
    """).split()
    assert out == ["0.85", "0.7", "0.5", "50.0", "10"]


def test_forced_function_parameter_reaches_import_copies():
    out = run("""
        od.apply({"distortion.setting": "block", "server.pool_h_m": 3e-4})
        import openwaam.partscale as ps, openwaam.partscale.mechanics as me, openwaam.server.jobs as jobs
        print(ps.estimate_distortion is me.estimate_distortion, ps.estimate_distortion._od_forced, jobs._melt_pool._od_forced)
        print(od.get("distortion.setting"))
    """)
    assert "True {'setting': 'block'} {'h': 0.0003}" in out and out.strip().endswith("block")


def test_module_constant_and_dict_item():
    out = run("""
        od.apply({"server.max_size_m": 0.8, "process.melting_a": 3.0e-4})
        import openwaam.server.jobs as jobs
        from openwaam import Process
        import openwaam.process as pr
        print(jobs.MAX_SIZE_M, pr.MELTING_REFERENCE["a"], Process().melting_constants()[0])
    """).split()
    assert out == ["0.8", "0.0003", "0.0003"]


def test_hooks_server_voxels_criteria_record():
    out = run("""
        od.apply({"server.thermal_voxel_mm": 1.5, "defects.criteria_by_material": {"70s": {"T_critical": 1400.0}},
                  "record.electrode_extension_mm": 15})
        import openwaam.server.jobs as jobs, openwaam.defects as d, openwaam.certify as c
        from openwaam import Process
        class P:  # stands in for a part
            def volume(self): return {"total": 1e-3}
        print(jobs._thermal_voxel(P()), d.criteria_for("ER70S-6 mild steel").T_critical, d.criteria_for("IN718").T_critical)
        p = Process(current=110, voltage=11.4, wire_feed_speed=2.5/60)
        outside = p.equilibrium_current(0.012)
        tok = od._IN_RECORD.set(True); inside = p.equilibrium_current(0.012); od._IN_RECORD.reset(tok)
        print(abs(inside - p.equilibrium_current(0.015)) < 1e-9, abs(outside - inside) > 1e-6)
    """).split()
    assert out == ["0.0015", "1400.0", "1433.0", "True", "True"]


def test_server_job_process_gets_overrides(tmp_path):
    (tmp_path / "job.json").write_text("{}")
    env = dict(os.environ, PYTHONPATH=str(TOOLS / "override_hook"), OPENWAAM_OVERRIDE_TOOLS=str(TOOLS),
               OPENWAAM_OVERRIDES_SET=json.dumps({"bead.aspect_ratio": 2.0}))
    r = subprocess.run([sys.executable, "-c", "import sys; from openwaam.robot import BeadModel; "
                        "print(BeadModel.from_process.__func__.__defaults__)", str(tmp_path)],
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "(2.0,)" in r.stdout
    rec = json.loads((tmp_path / "overrides_applied.json").read_text())
    assert rec["overrides"][0]["key"] == "bead.aspect_ratio"


def test_bad_override_stops_job_process():
    env = dict(os.environ, PYTHONPATH=str(TOOLS / "override_hook"), OPENWAAM_OVERRIDE_TOOLS=str(TOOLS),
               OPENWAAM_OVERRIDES_SET=json.dumps({"no.such.knob": 1}))
    r = subprocess.run([sys.executable, "-c", "print('ran')"], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 3 and "ran" not in r.stdout


def test_audit_lists_everything(tmp_path):
    out = run(f"rows, _ = od.audit({str(tmp_path / 'k.md')!r}); print(len(rows))")
    assert int(out) > 600
    text = (tmp_path / "k.md").read_text()
    assert "openwaam.process:Process.efficiency" in text and "(numba)" in text


def test_installed_profile_api_and_named_force():
    out = run("""
        from openwaam import Process, overrides
        overrides.apply_profiles("tools/profiles/best_dellarre.yaml", settings=["process.arc_power_W=955"])
        p = Process(efficiency=.1)
        print(p.efficiency, p.transfer_mode, p.power)
    """)
    assert out.strip() == "0.85 cmt 811.75"
