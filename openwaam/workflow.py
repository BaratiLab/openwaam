"""From a part to a robot plan and a thermal history in two calls."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .materials import Material, get_material
from .partscale import ThermalConfig, ThermalModel
from .process import Process
from .robot import BeadModel, Toolpath, get_arm, plan_robot_motion, plan_tcp_trajectory
from .robot.kinematics import translate


@dataclass
class BuildPlan:
    part: object
    process: Process
    bead: BeadModel
    layer_height: float
    step_over: float
    toolpath: Toolpath
    trajectory: object
    feature_power: dict = field(default_factory=dict)
    part_frame: np.ndarray | None = None

    def summary(self):
        s = self.toolpath.summary()
        s.update(wire_volume=self.toolpath.deposited_volume(self.process.bead_area),
                 feature_power=dict(self.feature_power), robot=dict(self.trajectory.info))
        return s


def plan_build(part, process: Process, arm: str | None = "abb_irb2600", part_frame=None,
               feature_power: dict | None = None, ds: float = 2e-3) -> BuildPlan:
    """Slice `part` for the bead that `process` lays and plan the motion.

    part:          anything with ``height`` and ``layers(layer_height, step_over)``
                   (for example ``openwaam.parts.Impeller``).
    feature_power: arc power multiplier per feature name, e.g. {"blade": 0.85}.
                   Needs ``part.feature(layer, polyline)``.
    arm:           robot name, or None to skip inverse kinematics (the TCP timing is the same).
    """
    bead = BeadModel.from_process(process)
    lh, so = bead.layer_height_multibead, bead.step_over
    if hasattr(part, "fit_to_bead"):
        part = part.fit_to_bead(lh, so)
    fp = dict(feature_power or {})
    power = (lambda k, loop: fp.get(part.feature(k, loop), 1.0)) if fp else None
    tp = Toolpath.from_contours(part.layers(lh, so), lh, process.travel_speed, bead, bead_width=so, power=power)
    traj = plan_tcp_trajectory(tp, ds=ds)
    frame = translate(1.05, 0.0, 0.40) if part_frame is None else np.asarray(part_frame, dtype=float)
    if arm is not None:
        traj = plan_robot_motion(traj, get_arm(arm), part_frame=frame)
    return BuildPlan(part, process, bead, lh, so, tp, traj, fp, frame)


def thermal_history(plan: BuildPlan, material: Material | str, voxel: float = 3e-3,
                    interpass_temperature: float | None = None, pool_conductivity_factor: float = 3.0,
                    substrate_thickness: float = 12e-3, substrate_margin: float = 30e-3,
                    final_cooling: float = 600.0, probes: dict | None = None, verbose: bool = False,
                    **cfg) -> ThermalModel:
    """Run the part-scale thermal model over the whole build and return it.
    Read ``model.summary()``, ``model.fields()`` and ``model.probe_T`` afterwards."""
    mat = get_material(material) if isinstance(material, str) else material
    c = ThermalConfig(voxel=voxel, substrate_thickness=substrate_thickness, substrate_margin=substrate_margin,
                      final_cooling=final_cooling, interpass_temperature=interpass_temperature,
                      pool_conductivity_factor=pool_conductivity_factor, monitor_dt=2.0, probes=probes or {}, **cfg)
    m = ThermalModel(mat, plan.process, plan.trajectory, plan.step_over, plan.layer_height, c)
    return m.run(verbose=verbose)


def from_image(image, diameter, material="IN718", process: Process | None = None, outdir="from_image", index=0,
               voxel=4e-3, interpass_temperature=473.15, arm="abb_irb2600", feature_power=None, verbose=True, **overrides):
    """Photo of an impeller -> model, robot program, thermal-history maps and defect indicators.

    Writes estimate.json, part.stl, part.mod (RAPID), part.gcode, history_maps.png,
    defect_maps.png and report.json into `outdir`. Returns (estimate, plan, model, report).
    """
    import json, os
    from .defects import assess, criteria_for, history_maps, plot_maps
    from .robot.export import to_gcode, to_rapid
    from .vision import impeller_from_image
    os.makedirs(outdir, exist_ok=True)
    proc = process or Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06,
                              wire_diameter=0.0012, travel_speed=0.006)
    est = impeller_from_image(image, diameter, index=index, **overrides)
    plan = plan_build(est.part, proc, arm=arm, feature_power=feature_power)
    warnings = plan.part.printability(plan.bead.width)
    json.dump(dict(est.as_dict(), warnings=warnings), open(os.path.join(outdir, "estimate.json"), "w"), indent=1, default=float)
    plan.part.save_stl(os.path.join(outdir, "part.stl"))
    to_rapid(plan.toolpath, os.path.join(outdir, "part.mod"), module="Part")
    to_gcode(plan.toolpath, os.path.join(outdir, "part.gcode"))
    if verbose:
        print(f"{est.blade_count} blades seen (confidence {est.confidence:.2f}), {plan.toolpath.n_layers} layers, "
              f"{plan.toolpath.weld_length:.1f} m of bead; running the thermal history ...", flush=True)
        for w in warnings:
            print("warning:", w)
    mat = get_material(material) if isinstance(material, str) else material
    crit = criteria_for(mat.name)
    model = thermal_history(plan, mat, voxel=voxel, interpass_temperature=interpass_temperature, T_critical=crit.T_critical)
    f = model.fields()
    rep = assess(f, crit)
    plot_maps(f, history_maps(f), os.path.join(outdir, "history_maps.png"), title=f"Thermal history, {mat.name}")
    plot_maps(f, rep.risk, os.path.join(outdir, "defect_maps.png"), title=f"Defect indicators (0 to 1), {mat.name}",
              cmaps={k: "magma" for k in rep.risk}, limits={k: (0, 1) for k in rep.risk})
    s = model.summary()
    json.dump(dict(material=mat.name, plan=plan.summary(), warnings=warnings, build_time=model.t - model.cfg.final_cooling,
                   interpass_wait=model.t_shift, energy_kwh=s["energy_in"] / 3.6e6, defect_score=rep.score,
                   defect_fraction=rep.fraction, criteria=rep.criteria.__dict__),
              open(os.path.join(outdir, "report.json"), "w"), indent=1, default=float)
    return est, plan, model, rep
