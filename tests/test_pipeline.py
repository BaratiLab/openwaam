import json

from openwaam.pipeline import run_case


def test_small_case_runs_end_to_end(tmp_path):
    case = dict(
        name="smoke", material="ER70S-6",
        process=dict(current=150, voltage=20, wire_feed_speed=0.08, travel_speed=0.008),
        part=dict(type="wall", length=0.03, layers=2, interpass_dwell=2.0),
        robot=dict(arm="generic_6r", part_position=[1.0, 0.0, 0.3], ds=0.003),
        thermal=dict(voxel=1.5e-3, substrate_thickness=6e-3, substrate_margin=8e-3, final_cooling=2.0),
        distortion=dict(coarsen=[2, 2, 1]),
    )
    rep = run_case(case, tmp_path, verbose=False)
    assert rep["robot"]["all_reachable"]
    assert rep["thermal"]["peak_temperature"] > 1800
    assert rep["distortion"]["max_displacement"] > 0
    assert not (tmp_path / "program.mod").exists()      # RAPID is written for ABB arms only
    for f in ("report.json", "program.gcode", "joint_trajectory.csv", "robot_plan.png",
              "thermal_final.png", "thermal_history.png", "thermal_final.vtk", "distortion.png"):
        assert (tmp_path / f).exists(), f
    json.loads((tmp_path / "report.json").read_text())
