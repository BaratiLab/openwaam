"""End-to-end case runner: process -> bead -> toolpath -> robot -> thermal -> distortion.

A case is a plain dictionary (usually loaded from YAML, see examples/).
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .materials import get_material
from .process import Process
from .robot import (BeadModel, Toolpath, get_arm, plan_robot_motion, plan_tcp_trajectory,
                    to_gcode, to_joint_csv, to_rapid, torch_tool)
from .robot.kinematics import translate, rot_z


def load_case(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def _cfg(cls, d):
    names = {f.name for f in dataclasses.fields(cls)}
    bad = set(d) - names
    if bad:
        raise KeyError(f"unknown {cls.__name__} option(s): {sorted(bad)}")
    return cls(**d)


def build_toolpath(part: dict, bead: BeadModel, process: Process) -> Toolpath:
    p = dict(part)
    kind = p.pop("type")
    dwell = p.pop("interpass_dwell", 0.0)
    v = process.travel_speed
    if kind == "wall":
        lh = p.pop("layer_height", None) or bead.layer_height_wall()
        return Toolpath.wall(p.pop("length"), p.pop("layers"), lh, v, bead, interpass_dwell=dwell, **p)
    if kind == "cylinder":
        lh = p.pop("layer_height", None) or bead.layer_height_wall()
        return Toolpath.cylinder(p.pop("radius"), p.pop("layers"), lh, v, bead, interpass_dwell=dwell, **p)
    if kind == "block":
        return Toolpath.block(p.pop("lx"), p.pop("ly"), p.pop("layers"), v, bead, interpass_dwell=dwell, **p)
    if kind == "stl":
        lh = p.pop("layer_height", None) or bead.layer_height_wall()
        return Toolpath.from_stl(p.pop("file"), lh, v, bead, interpass_dwell=dwell, **p)
    raise ValueError(f"unknown part type {kind!r} (wall, cylinder, block, stl)")


def run_meltpool(case: dict, outdir: Path, verbose=True):
    from .meltpool import MeltPoolConfig, MeltPoolSim
    from .viz import plot_meltpool
    mat = get_material(case.get("material", "ER70S-6"))
    proc = Process(**case.get("process", {}))
    mp = dict(case.get("meltpool", {}))
    mp.pop("enabled", None)
    t_end = mp.pop("time", 1.2)
    frames = mp.pop("frames", 4)
    sim = MeltPoolSim(mat, proc, _cfg(MeltPoolConfig, mp))
    if verbose:
        print(f"[meltpool] grid {sim.nx} x {sim.ny} x {sim.nz}, h = {sim.cfg.h*1e3:.2f} mm, "
              f"surface power {sim.P_surface:.0f} W + droplet enthalpy {sim.P_droplets:.0f} W")
    t0 = time.time()
    n = [0]

    frame_files = []

    def snap(s):
        n[0] += 1
        frame_files.append(plot_meltpool(s, outdir / f"meltpool_{n[0]:02d}.png"))

    sim.run(t_end, callback=snap if frames else None, callback_dt=t_end / max(frames, 1),
            verbose=verbose, log_every=2000)
    plot_meltpool(sim, outdir / "meltpool_final.png")
    if len(frame_files) > 2:
        from PIL import Image
        imgs = [Image.open(f).convert("P", palette=Image.Palette.ADAPTIVE) for f in frame_files]
        imgs[0].save(outdir / "meltpool.gif", save_all=True, append_images=imgs[1:], duration=250, loop=0)
    sim.to_vtk(outdir / "meltpool_final.vtk")
    res = dict(bead=sim.bead_metrics(), pool=sim.pool_dimensions(), diagnostics=sim.diagnostics(),
               volume_fed=sim.volume_fed, volume_recycled=sim.volume_recycled,
               wall_time=time.time() - t0, steps=sim.nstep)
    return sim, res


def run_cosim(case: dict, outdir="out", verbose=True) -> dict:
    """Robot and melt-pool solver advanced together, coupled both ways
    (case keys: material, process, meltpool, cosim)."""
    from .cosim import CouplingConfig, RobotMeltPoolCoSim
    from .meltpool import MeltPoolConfig
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    mat = get_material(case.get("material", "ER70S-6"))
    proc = Process(**case.get("process", {}))
    mp = dict(case.get("meltpool", {}))
    mp.pop("enabled", None)
    t_end = mp.pop("time", None)
    frames = mp.pop("frames", 12)
    cc = dict(case.get("cosim", {}))
    length = cc.pop("length", 0.012)
    amp = cc.pop("weave_amplitude", 0.0)
    freq = cc.pop("weave_frequency", 0.0)
    arm = cc.pop("arm", "abb_irb2600")
    pos = cc.pop("part_position", (1.0, 0.0, 0.35))
    cs = RobotMeltPoolCoSim(mat, proc, _cfg(MeltPoolConfig, mp), length=length, weave_amplitude=amp,
                            weave_frequency=freq, arm=arm, part_frame=translate(*pos),
                            coupling=_cfg(CouplingConfig, cc))
    t0 = time.time()
    try:
        res = cs.run(t_end=t_end, frames=frames, outdir=outdir, verbose=verbose)
        cs.save(res, outdir)
    finally:
        cs.close()
    report = dict(name=case.get("name", "cosim"), material=mat.name, summary=res.summary,
                  wall_time=time.time() - t0)
    (outdir / "report.json").write_text(json.dumps(_jsonable(report), indent=2))
    return report


def run_case(case: dict, outdir="out", stages=("meltpool", "plan", "thermal", "distortion"),
             verbose=True) -> dict:
    """Run the requested stages and write figures, VTK files, robot programs
    and report.json into outdir. Returns the report dictionary."""
    from . import viz
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    mat = get_material(case.get("material", "ER70S-6"))
    proc = Process(**case.get("process", {}))
    report = dict(name=case.get("name", "case"), material=mat.name,
                  process=dict(dataclasses.asdict(proc), power=proc.power,
                               heat_input_J_per_mm=proc.heat_input / 1e3,
                               bead_area_mm2=proc.bead_area * 1e6))

    # ---- bead geometry (optionally calibrated by the melt-pool model)
    bcfg = dict(case.get("bead", {}))
    source = bcfg.pop("source", "process")
    mp_on = "meltpool" in stages and case.get("meltpool", {}).get("enabled", source == "meltpool")
    if mp_on:
        _, mp = run_meltpool(case, outdir, verbose)
        report["meltpool"] = mp
    if source == "meltpool":
        if "meltpool" not in report:
            raise ValueError("bead.source is 'meltpool' but the melt-pool stage did not run")
        bead = BeadModel.from_meltpool(report["meltpool"]["bead"])
    elif "width" in bcfg and "height" in bcfg:
        bead = BeadModel(bcfg["width"], bcfg["height"])
    else:
        bead = BeadModel.from_process(proc, bcfg.get("aspect_ratio", 3.5))
    report["bead"] = dict(width=bead.width, height=bead.height, area=bead.area, source=source,
                          step_over=bead.step_over)
    if verbose:
        print(f"[bead] {bead.width*1e3:.2f} mm wide x {bead.height*1e3:.2f} mm high ({source})")
    if not {"plan", "thermal", "distortion"} & set(stages) or "part" not in case:
        (outdir / "report.json").write_text(json.dumps(_jsonable(report), indent=2))
        return report

    # ---- toolpath and robot
    tp = build_toolpath(case["part"], bead, proc)
    report["toolpath"] = tp.summary()
    rcfg = dict(case.get("robot", {}))
    traj = plan_tcp_trajectory(tp, ds=rcfg.get("ds", 2e-3), accel=rcfg.get("accel", 0.5))
    arm = cell = recorder = None
    cell_frames = []
    if rcfg.get("arm"):
        tool = None
        if "torch_length" in rcfg or "torch_angle_deg" in rcfg:
            tool = torch_tool(rcfg.get("torch_length", 0.35), np.deg2rad(rcfg.get("torch_angle_deg", 22.0)))
        arm = get_arm(rcfg["arm"], tool=tool)
        frame = translate(*rcfg.get("part_position", (1.0, 0.0, 0.3))) @ rot_z(
            np.deg2rad(rcfg.get("part_rotation_deg", 0.0)))
        t0 = time.time()
        traj = plan_robot_motion(traj, arm, part_frame=frame)
        report["robot"] = dict(traj.info, ik_wall_time=time.time() - t0)
        planned = traj
        if verbose:
            i = traj.info
            print(f"[robot] {arm.name}: reachable={i['all_reachable']}, "
                  f"peak joint speed {100*i['max_joint_speed_fraction']:.0f}% of limit, "
                  f"min joint margin {i['min_joint_limit_margin_deg']:.0f} deg, "
                  f"duration {i['duration']:.0f} s")
        if rcfg.get("engine", "kinematic") == "pybullet":
            # execute the plan against the arm's dynamics; everything downstream
            # uses the motion that results
            from .cosim import CellRecorder, frame_times
            from .robot.bullet import BulletCell
            t0 = time.time()
            cell = BulletCell(arm, part_frame=frame, plate_size=tuple(rcfg.get("plate_size", (0.30, 0.20, 0.012))))
            traj, stats = cell.execute(planned, bead.width, tp.layer_height,
                                       dynamics=rcfg.get("dynamics", "ideal"))
            report["pybullet"] = dict(stats.as_dict(), wall_time=time.time() - t0)
            recorder = CellRecorder(cell, traj)
            cell_frames = frame_times(traj, rcfg.get("frames", 40), case.get("thermal", {}).get("final_cooling", 60.0))
            if verbose:
                print(f"[pybullet] tracking error while welding {stats.max_tcp_error_arc_on*1e3:.3f} mm, "
                      f"peak torque {100*stats.peak_torque_fraction:.0f}% of limit, "
                      f"{len(stats.collisions)} collision(s)")
        to_joint_csv(traj, outdir / "joint_trajectory.csv")
        viz.plot_robot_plan(traj, arm, outdir / "robot_plan.png", part_frame=frame)
    else:
        viz.plot_robot_plan(traj, None, outdir / "robot_plan.png")
    def export_programs(waits=None):
        # RAPID is ABB's language: it is written only when the case plans an ABB arm
        if arm is not None and arm.name.upper().startswith("ABB"):
            to_rapid(tp, outdir / "program.mod", process=proc, traj=planned, arm=arm, part_frame=frame, waits=waits)
        to_gcode(tp, outdir / "program.gcode", waits=waits, **case.get("gcode", {}))

    export_programs()
    report["trajectory"] = dict(duration=traj.duration, arc_time=traj.arc_time(), samples=len(traj.t))

    # ---- part-scale thermal
    thermal = None
    if "thermal" in stages or "distortion" in stages:
        from .partscale import ThermalConfig, ThermalModel
        tcfg = dict(case.get("thermal", {}))
        if "probes" not in tcfg:
            lo, hi = tp.bounds()
            mid = 0.5 * (lo + hi)
            tcfg["probes"] = {
                "first layer, mid-length": (mid[0], mid[1], lo[2] - 0.5 * tp.layer_height),
                "plate, 10 mm beside the bead": (mid[0], lo[1] - 10e-3 - 0.5 * bead.width, -1e-3),
            }
        tc = _cfg(ThermalConfig, tcfg)
        thermal = ThermalModel(mat, proc, traj, bead.width, tp.layer_height, tc)
        if verbose:
            print(f"[thermal] grid {thermal.nx} x {thermal.ny} x {thermal.nz}, dt = {thermal.dt*1e3:.1f} ms, "
                  f"{(traj.duration + tc.final_cooling)/thermal.dt:.0f} steps")
        t0 = time.time()
        mid_t = float(traj.t[np.nonzero(traj.arc[:-1])[0][int(0.56 * traj.arc[:-1].sum())]])

        def snap(m, ts):
            if ts == mid_t:
                viz.plot_thermal_field(m, outdir / "thermal_midbuild.png")
            if recorder is not None and ts in cell_frames:
                recorder.capture(ts, m)

        thermal.run(verbose=verbose, snapshot_times=sorted(set([mid_t] + list(cell_frames))), snapshot_cb=snap)
        viz.plot_thermal_field(thermal, outdir / "thermal_final.png")
        viz.plot_thermal_history(thermal, outdir / "thermal_history.png")
        thermal.to_vtk(outdir / "thermal_final.vtk")
        report["thermal"] = dict(thermal.summary(), wall_time=time.time() - t0)
        if any(v > 0 for v in thermal.waits.values()):
            export_programs(waits=thermal.waits)      # the programs now hold the waits the thermal model computed

    # ---- distortion
    if "distortion" in stages and thermal is not None:
        from .partscale import InherentStrainModel
        dcfg = dict(case.get("distortion", {}))
        t0 = time.time()
        # setting: wall | block | isotropic (see DISTORTION_SETTINGS); without it, the uniform elastic default
        fem = InherentStrainModel.from_thermal(
            thermal, coarsen=tuple(dcfg.get("coarsen", (3, 3, 1))),
            layers_per_step=dcfg.get("layers_per_step", 1),
            inherent_strain=dcfg.get("inherent_strain"), setting=dcfg.get("setting"),
            fractions=tuple(dcfg["fractions"]) if "fractions" in dcfg else None)
        res = fem.run(clamp=dcfg.get("clamp", "bottom"))
        viz.plot_distortion(res, outdir / "distortion.png")
        res.to_vtk(outdir / "distortion.vtk")
        report["distortion"] = dict(res.summary(), inherent_strain=fem.eps0[:3].tolist(), setting=dcfg.get("setting"),
                                    wall_time=time.time() - t0)
        if verbose:
            s = report["distortion"]
            print(f"[distortion] {s['elements']} elements, max displacement {s['max_displacement']*1e3:.2f} mm, "
                  f"plate bow {s['substrate_bow']*1e3:.2f} mm")

    if recorder is not None:
        if not recorder.frames:                 # plan-only run: no thermal field to paint
            for ts in cell_frames:
                if ts <= traj.t[-1]:
                    recorder.capture(ts)
        recorder.save(outdir)
        cell.close()

    (outdir / "report.json").write_text(json.dumps(_jsonable(report), indent=2))
    return report
