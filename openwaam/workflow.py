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


def deposit_superheat_for(process: Process, material: Material, target: float = 500.0, max_share: float = 0.65,
                          floor: float = 100.0) -> float:
    """Superheat (K above the liquidus) of newly deposited metal on the part route.

    Droplets of an arc process arrive well above the liquidus (2300-2700 K in steel GMAW; the melt-pool model uses
    600 K), and that heat remelts the metal below. ``target`` is used unless the deposited metal would then carry more
    than ``max_share`` of the net arc power (cold, high-feed processes), in which case it is lowered, but not below
    ``floor`` (the ThermalConfig default)."""
    from .partscale.thermal import _H_of_T
    m = material.thermal_array()[:6]
    rate = process.bead_area * process.travel_speed                       # m3/s of deposit
    if rate <= 0 or process.power <= 0:
        return target
    def carried(sh):
        return rate * (_H_of_T(material.T_liquidus + sh, *m) - _H_of_T(300.0, *m))
    if carried(target) <= max_share * process.power:
        return target
    lo, hi = floor, target
    if carried(lo) > max_share * process.power:
        return floor
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if carried(mid) <= max_share * process.power else (lo, mid)
    return lo


def thermal_history(plan: BuildPlan, material: Material | str, voxel: float = 3e-3,
                    interpass_temperature: float | None = None, pool_conductivity_factor: float = 3.0,
                    substrate_thickness: float = 12e-3, substrate_margin: float = 30e-3,
                    final_cooling: float = 600.0, probes: dict | None = None, verbose: bool = False,
                    min_source_cells: float | None = 1.75, source_depth_layers: float | None = 1.0,
                    deposit_superheat: float | None = None, **cfg) -> ThermalModel:
    """Run the part-scale thermal model over the whole build and return it.
    Read ``model.summary()``, ``model.fields()``, ``model.probe_T`` and ``model.warnings`` afterwards.

    This is the route of ``run_part``, the web server and ``certify``: any part, any voxel. It therefore switches on
    the model's robustness options (pass None to leave one at the ThermalConfig default):
    min_source_cells     the heat source is at least this many voxels wide, whatever the bead (1.75)
    source_depth_layers  source centred this many layer heights below the torch tip, on the surface the arc acts on (1)
    deposit_superheat    K above the liquidus for new metal; None picks it with ``deposit_superheat_for`` (500 K
                         unless the deposit would carry more than 65 % of the arc power)
    On a 6-layer steel disc (1-1.5 mm voxels, 2.4 mm CMT bead) the defaults of the model gave a 3844 C peak, 22.6 %
    porosity and 16.8 % lack of fusion; these settings gave 2067 C, 0 % and 1.1 %."""
    mat = get_material(material) if isinstance(material, str) else material
    if min_source_cells is not None:
        cfg.setdefault("min_source_cells", min_source_cells)
    if source_depth_layers is not None:
        cfg.setdefault("source_depth", source_depth_layers * plan.layer_height)
    cfg.setdefault("deposit_superheat", deposit_superheat if deposit_superheat is not None else deposit_superheat_for(plan.process, mat))
    c = ThermalConfig(voxel=voxel, substrate_thickness=substrate_thickness, substrate_margin=substrate_margin,
                      final_cooling=final_cooling, interpass_temperature=interpass_temperature,
                      pool_conductivity_factor=pool_conductivity_factor, monitor_dt=2.0, probes=probes or {}, **cfg)
    m = ThermalModel(mat, plan.process, plan.trajectory, plan.step_over, plan.layer_height, c)
    return m.run(verbose=verbose)


def run_part(part, material="IN718", process: Process | None = None, outdir="out/part", voxel=4e-3,
             interpass_temperature=473.15, arm="abb_irb2600", feature_power=None, thermal=True, verbose=True, extra=None):
    """Everything after the geometry: plan, robot program, thermal history, maps, defect indicators.

    Writes part.stl, part.mod (RAPID, for an ABB arm), part.gcode, report.json and, with
    thermal=True, history_maps.png and defect_maps.png. Returns (plan, model, report).
    """
    import json, os
    from .defects import assess, criteria_for, history_maps, plot_maps
    from .robot.export import to_gcode, to_rapid
    os.makedirs(outdir, exist_ok=True)
    proc = process or Process(current=140, voltage=18, efficiency=0.75, wire_feed_speed=0.06,
                              wire_diameter=0.0012, travel_speed=0.006)
    plan = plan_build(part, proc, arm=arm, feature_power=feature_power)
    warnings = plan.part.printability(plan.bead.width)
    plan.part.save_stl(os.path.join(outdir, "part.stl"))
    arm_obj = get_arm(arm) if arm else None

    def export_programs(waits=None):
        # RAPID is ABB's language: written only for an ABB arm, from the planned joint solution
        if arm_obj is not None and arm_obj.name.upper().startswith("ABB"):
            to_rapid(plan.toolpath, os.path.join(outdir, "part.mod"), module="Part", process=proc,
                     traj=plan.trajectory, arm=arm_obj, part_frame=plan.part_frame, waits=waits)
        to_gcode(plan.toolpath, os.path.join(outdir, "part.gcode"), waits=waits)

    export_programs()
    mat = get_material(material) if isinstance(material, str) else material
    rep_d = dict(material=mat.name, plan=plan.summary(), warnings=warnings, **(extra or {}))
    if verbose:
        print(f"{plan.toolpath.n_layers} layers, {plan.toolpath.weld_length:.1f} m of bead", flush=True)
        for w in warnings:
            print("warning:", w)
    model = rep = None
    if thermal:
        crit = criteria_for(mat.name)
        model = thermal_history(plan, mat, voxel=voxel, interpass_temperature=interpass_temperature, T_critical=crit.T_critical)
        f = model.fields()
        rep = assess(f, crit)
        plot_maps(f, history_maps(f), os.path.join(outdir, "history_maps.png"), title=f"Thermal history, {mat.name}")
        plot_maps(f, rep.risk, os.path.join(outdir, "defect_maps.png"), title=f"Defect indicators (0 to 1), {mat.name}",
                  cmaps={k: "magma" for k in rep.risk}, limits={k: (0, 1) for k in rep.risk})
        s = model.summary()
        if any(v > 0 for v in model.waits.values()):
            export_programs(waits=model.waits)        # with the waits computed for the interpass temperature
        from .defects import defect_map
        dm = defect_map(f, crit)
        dm.plot(os.path.join(outdir, "defect_map.png"), title=f"Possible lack of fusion and porosity, {mat.name}")
        dm.regions_csv(os.path.join(outdir, "defect_regions.csv"))
        rep_d.update(defect_map=dm.summary())
        from .cost import cost_of_build
        try:
            rep_d.update(cost=cost_of_build(plan, model, mat))
        except KeyError:                                     # no wire price for this alloy
            pass
        rep_d["warnings"] = list(rep_d.get("warnings", [])) + [w for w in model.warnings if w not in rep_d.get("warnings", [])]
        if verbose:
            for w in model.warnings:
                print("warning:", w)
        rep_d.update(build_time=model.t - model.cfg.final_cooling, interpass_wait=model.t_shift,
                     energy_kwh=s["energy_in"] / 3.6e6, defect_score=rep.score, defect_fraction=rep.fraction,
                     criteria=rep.criteria.__dict__)
    json.dump(rep_d, open(os.path.join(outdir, "report.json"), "w"), indent=1, default=float)
    return plan, model, rep


def from_image(image, diameter, material="IN718", process: Process | None = None, outdir="from_image", index=0,
               voxel=4e-3, interpass_temperature=473.15, arm="abb_irb2600", feature_power=None, verbose=True, **overrides):
    """Photo of an impeller -> model, robot program, thermal-history maps and defect indicators
    (template route: the blade count comes from the photo). Returns (estimate, plan, model, report)."""
    import json, os
    from .vision import impeller_from_image
    os.makedirs(outdir, exist_ok=True)
    est = impeller_from_image(image, diameter, index=index, **overrides)
    json.dump(est.as_dict(), open(os.path.join(outdir, "estimate.json"), "w"), indent=1, default=float)
    if verbose:
        print(f"{est.blade_count} blades seen (confidence {est.confidence:.2f})", flush=True)
    plan, model, rep = run_part(est.part, material, process, outdir, voxel, interpass_temperature, arm, feature_power,
                                verbose=verbose, extra=dict(estimate=est.as_dict()))
    return est, plan, model, rep


def from_images(images, size, kind="auto", height=None, bore=0.0, wall=None, material="IN718", process: Process | None = None,
                outdir="from_images", part_voxel=1.5e-3, reorient=True, thermal=True, verbose=True,
                backend="trellis2-space", backend_options=None, **kw):
    """Photo(s) of any part -> solid, robot program, thermal-history maps and defect indicators.

    kind 'extrude', 'revolve', 'auto' or a dict of views use silhouettes
    (``vision.part_from_images``). kind='learned' sends one photo through an
    image-to-3-D model (``reconstruct.image_to_solid``, `backend` and
    `backend_options` choose and configure it). kind='mesh' takes a mesh file
    instead of an image. With reorient=True the build
    direction with the least overhang is chosen. Returns (solid, plan, model, report)."""
    from .vision import part_from_images
    if kind == "learned":
        from .reconstruct import image_to_solid
        solid = image_to_solid(images, size, backend=backend, h=part_voxel, up="+z", **(backend_options or {}))
    elif kind == "mesh":
        from .reconstruct import mesh_to_solid
        solid = mesh_to_solid(images, size, h=part_voxel, up="+z")
    else:
        solid = part_from_images(images, size, kind=kind, height=height, bore=bore, wall=wall, voxel=part_voxel)
    up = "+z"
    if reorient:
        solid, up, _ = solid.best_orientation()
    if verbose:
        print(f"{solid.source}; {' x '.join(f'{1e3 * v:.0f}' for v in solid.size)} mm, built {up} up", flush=True)
    plan, model, rep = run_part(solid, material, process, outdir, thermal=thermal, verbose=verbose,
                                extra=dict(source=solid.source, build_direction=up, analysis=solid.analysis()), **kw)
    return solid, plan, model, rep
