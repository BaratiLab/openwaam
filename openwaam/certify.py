"""Digital build record: what was planned, what the models say about it, and whether it meets stated limits.

``certify_part`` plans a part, simulates its thermal history, maps possible lack of fusion and
porosity, estimates distortion, checks the results against acceptance limits, and writes

    record.json         the record: identity, process, per-layer plan, evidence, checks, verdict, file hashes, seal
    report.html         the same for people, in one self-contained page
    defect_map.png/.vtk/defect_regions.csv, history_maps.png, the robot programs, part.stl

``verify_record`` recomputes the hashes and the seal. ``compare_with_log`` sets the logged values of
the real build (current, voltage, travel speed, interpass temperature per layer) against the plan.

What this is not. It is not a certificate of conformity and cannot replace one: the record states
what a simulation predicts and how far each model has been validated, and most of the defect
thresholds are uncalibrated. Qualification standards for arc DED (for example AWS D20.1 and
DNV-ST-B203) rest on witnessed builds, test pieces and inspection. The record is evidence to put
beside those. The seal is a SHA-256 digest: it shows that the record and its files have not
changed since it was written; it does not show who wrote it.
"""
from __future__ import annotations

import base64
import csv
import datetime as _dt
import hashlib
import html
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SCHEMA = "openwaam-build-record/1"
STATEMENT = ("Simulation-based build record. It is not a certificate of conformity: it states what the models predict "
             "for the planned build and how far each model has been validated. Use it as evidence beside witnessed "
             "builds, test pieces and inspection, not in place of them.")

# How far each model can be trusted: the short form of docs/validation.md
MODEL_STATUS = {
    "temperature history": "validated on one steel benchmark: plate peak temperatures within 14 K, run blind",
    "defect indicators": "uncalibrated screening thresholds, never compared with sectioned or scanned builds; the flagged share depends on the grid size, so read the map for where, not how much",
    "distortion": "order of magnitude only: one calibrated setting for single-bead walls, one for multi-bead blocks, neither transfers",
    "melt pool": "one bead on flat metal at a chosen starting temperature, not coupled to the part's shape; penetration is under-predicted because the plasma jet is not modelled",
    "bead shape": "three steel beads: width 8 to 18 % too large, height 5 to 15 % too low",
    "arc (current and wire feed)": "melting relation reproduces measured wire feeds within 8 % for 1.2 mm steel wire",
    "robot reach and speed": "kinematics agree with the manufacturer's data; dynamics consistent with its specification, not measured",
    "robot programs": "checked as text for syntax, declarations and path; not run on a controller",
}


@dataclass
class AcceptanceCriteria:
    """Limits the simulated build is checked against. None switches a check off ("not evaluated")."""
    # The four defect limits are off by default. The flagged fractions are not calibrated and change with the
    # grid (on a 40 mm steel block the porosity share falls from 16 % to 0.6 % between 3 and 1.5 mm voxels, and
    # about a quarter of the block is marked as possible lack of fusion at every grid size). Set them only after
    # comparing the map with sectioned or scanned builds of your own.
    max_lack_of_fusion_fraction: float | None = None       # share of the part's volume marked as possible lack of fusion
    max_lack_of_fusion_region_mm3: float | None = None     # largest connected region
    max_porosity_fraction: float | None = None
    max_porosity_region_mm3: float | None = None
    max_interpass_temperature_C: float | None = None       # default: the limit the build was simulated with
    max_distortion_mm: float | None = 5.0                  # largest displacement after release
    max_joint_speed_fraction: float | None = 1.0           # of each joint's speed limit
    require_reachable: bool = True
    max_arc_mismatch: float | None = 0.15                  # |current - current the wire feed draws| / that current
    max_build_time_s: float | None = None
    # Melt-pool limits, checked against resolved pool runs passed as ``pools`` (see pool_evidence). All off by default:
    # penetration is under-predicted (no plasma jet in the model), and a pool run stands for one location, not the part.
    min_pool_penetration_mm: float | None = None           # fusion depth below the surface the bead is laid on
    max_dilution: float | None = None                      # remelted area / (remelted + deposited) in the bead section
    max_bead_width_error: float | None = None              # |resolved - planned| / planned
    max_bead_height_error: float | None = None
    max_pool_width_to_wall: float | None = None            # pool width / local wall thickness
    min_boiling_margin_C: float | None = None              # boiling point minus the hottest metal
    max_pool_length_drift: float | None = None             # change of pool length over the last fifth of the run / final length

    @classmethod
    def from_file(cls, path):
        import yaml
        data = yaml.safe_load(open(path)) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seal(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "seal"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=float).encode()).hexdigest()


def _clean(o):
    """JSON-safe copy: numpy scalars and arrays to Python, NaN to None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _volume_cm3(part):
    v = getattr(part, "volume", None)
    v = v() if callable(v) else v
    if isinstance(v, dict):                                  # some solids return several volumes: take the part's own
        v = v.get("part", v.get("solid", next(iter(v.values()), None)))
    return None if v is None else float(v) * 1e6


def _cost(plan, model, material, rates):
    from .cost import cost_of_build
    try:
        return cost_of_build(plan, model, material, rates)
    except KeyError:                                         # no wire price for this alloy
        return None


def _check(cid, description, value, limit, unit, basis, confidence, larger_is_worse=True):
    if limit is None or value is None:
        result = "not evaluated"
    else:
        result = "pass" if (value <= limit if larger_is_worse else value >= limit) else "fail"
    return dict(id=cid, description=description, value=value, limit=limit, unit=unit, result=result, basis=basis, confidence=confidence)


def pool_evidence(sim, location="", layer_height=None, bead_width=None, wall_thickness=None, history=None) -> dict:
    """What a resolved melt-pool run says about one place in the build, as a block for the record.

    sim             a ``MeltPoolSim`` that has been run
    layer_height, bead_width, wall_thickness   planned values there (m); the comparisons that need a missing one are left out
    history         [(time, pool length), ...] sampled during the run; without it nothing is said about steadiness
    """
    cfg, h, mat = sim.cfg, sim.cfg.h, sim.mat
    pool = sim.pool_dimensions()
    bead = sim.bead_metrics()
    a = sim.interior(sim.alpha); Tp = sim.interior(sim.Tpeak); ks = sim.k_substrate
    x0, x1 = cfg.torch_x0 + 3e-3, sim.torch_position()[0] - 4e-3
    i0, i1 = max(int(x0 / h), 0), min(int(x1 / h), sim.nx - 1)
    if i1 < i0:
        i0, i1 = 0, sim.nx - 1
    remelted = float((Tp[i0:i1 + 1, :, :ks] >= 0.5 * (mat.T_solidus + mat.T_liquidus)).sum()) * h * h
    deposited = float(a[i0:i1 + 1, :, ks:].sum()) * h * h
    dilution = remelted / (remelted + deposited) if remelted + deposited > 0 else 0.0
    peak_C = float(sim.diagnostics()["Tmax"]) - 273.15
    two_d = bool(getattr(cfg, "two_d", False))
    domain_w = cfg.ly * (2.0 if (cfg.symmetry_y and not two_d) else 1.0)
    touches = (not two_d) and pool["width"] >= 0.9 * domain_w
    drift = None
    if history is not None and len(history) >= 5 and history[-1][1] > 0:
        t, L = np.array([v[0] for v in history], float), np.array([v[1] for v in history], float)
        drift = float(abs(L[-1] - np.interp(t[0] + 0.8 * (t[-1] - t[0]), t, L)) / L[-1])
    rel = lambda got, plan: None if plan is None else float(abs(got - plan) / plan)
    return dict(
        location=location, material=mat.name, grid_mm=h * 1e3, time_s=float(sim.t), initial_temperature_C=float(cfg.T_initial) - 273.15,
        pool_mm={k: float(v) * 1e3 for k, v in pool.items()},
        bead_mm=dict(height=bead["height"] * 1e3, width=bead["width"] * 1e3, penetration=bead["penetration"] * 1e3),
        dilution=float(dilution), peak_temperature_C=peak_C, boiling_temperature_C=float(mat.T_boil) - 273.15,
        boiling_margin_C=float(mat.T_boil) - 273.15 - peak_C,
        planned_bead_width_mm=None if bead_width is None else bead_width * 1e3,
        planned_layer_height_mm=None if layer_height is None else layer_height * 1e3,
        bead_width_error=rel(bead["width"], bead_width), bead_height_error=rel(bead["height"], layer_height),
        wall_thickness_mm=None if wall_thickness is None else wall_thickness * 1e3,
        pool_width_to_wall=None if wall_thickness is None else float(pool["width"] / wall_thickness),
        pool_length_drift=drift, touches_domain=bool(touches),
        note=("The pool reaches the side of its domain, so its size is set by the domain and it is not judged. " if touches else "")
             + "One bead on flat metal at the starting temperature; penetration is under-predicted (no plasma jet).")


def simulate_pool(material, process, t_end, location="", config=None, T_initial=None, layer_height=None, bead_width=None,
                  wall_thickness=None, samples=40, verbose=False) -> dict:
    """Run the melt-pool model for one place in the build and return its evidence block (see pool_evidence).

    T_initial is the metal temperature the bead is laid on there (K), usually the interpass temperature. A fine run takes
    of the order of an hour, so this is for a few representative places, not every bead.
    """
    from .materials import get_material
    from .meltpool import MeltPoolConfig, MeltPoolSim
    mat = get_material(material) if isinstance(material, str) else material
    from dataclasses import replace
    cfg = config or MeltPoolConfig()
    if T_initial is not None:
        cfg = replace(cfg, T_initial=float(T_initial))             # the caller's config is left as it was
    sim = MeltPoolSim(mat, process, cfg)
    history = []
    sim.run(t_end, callback=lambda s_: history.append((float(s_.t), float(s_.pool_dimensions()["length"]))),
            callback_dt=t_end / samples, verbose=verbose)
    return pool_evidence(sim, location, layer_height, bead_width, wall_thickness, history)


def _pool_checks(pools, crit):
    """One check per pool quantity; the worst place decides. A pool that reaches the side of its domain is not judged."""
    rows = (("pool_penetration", "Smallest fusion depth below the surface the bead is laid on", lambda p: p["bead_mm"]["penetration"],
             crit.min_pool_penetration_mm, "mm", False, "under-predicted: the model has no plasma jet"),
            ("pool_dilution", "Largest dilution of the bead by remelted metal", lambda p: p["dilution"], crit.max_dilution, "fraction", True,
             "follows the under-predicted penetration"),
            ("pool_bead_width", "Largest difference between the resolved and the planned bead width", lambda p: p["bead_width_error"],
             crit.max_bead_width_error, "fraction", True, "three steel beads: width 8 to 18 % too large"),
            ("pool_bead_height", "Largest difference between the resolved bead height and the planned layer height", lambda p: p["bead_height_error"],
             crit.max_bead_height_error, "fraction", True, "three steel beads: height 5 to 15 % too low"),
            ("pool_width_to_wall", "Largest pool width as a share of the local wall thickness", lambda p: p["pool_width_to_wall"],
             crit.max_pool_width_to_wall, "fraction", True, "pool on flat metal, not on the wall itself"),
            ("pool_boiling_margin", "Smallest margin between the boiling point and the hottest metal", lambda p: p["boiling_margin_C"],
             crit.min_boiling_margin_C, "C", False, "pool surface temperature not compared with measurements"),
            ("pool_steadiness", "Largest change of pool length over the last fifth of a run", lambda p: p["pool_length_drift"],
             crit.max_pool_length_drift, "fraction", True, "a pool still growing has not reached its final size"))
    judged = [p for p in (pools or []) if not p.get("touches_domain")]
    left_out = [p["location"] for p in (pools or []) if p.get("touches_domain")]
    out = []
    for cid, desc, get, limit, unit, larger_is_worse, conf in rows:
        vals = [(get(p), p["location"]) for p in judged if get(p) is not None]
        if vals:
            value, where = (max if larger_is_worse else min)(vals, key=lambda v: v[0])
            basis = f"resolved melt-pool run, worst of {len(vals)} at: {where}"
        else:
            value, basis = None, "resolved melt-pool run" + ("" if pools else ": none supplied")
        if left_out:
            basis += "; not judged because the pool reaches the side of its domain: " + ", ".join(left_out)
        out.append(_check(cid, desc, value, limit, unit, basis, conf, larger_is_worse))
    return out


def build_record(plan, model, defect, material, outdir, criteria: AcceptanceCriteria | None = None, distortion: dict | None = None,
                 part_id=None, operator=None, interpass_limit=None, files=(), rates=None, pools=None, warnings=None) -> dict:
    """Assemble, check and seal the record of a planned and simulated build. Writes record.json and report.html.
    ``warnings``: what the caller found off during the run; the thermal model's own warnings are always added."""
    import openwaam
    crit = criteria or AcceptanceCriteria()
    outdir = Path(outdir)
    proc = plan.process
    info = dict(getattr(plan.trajectory, "info", {}) or {})
    ds = defect.summary()
    s = model.summary()
    ext = 0.012
    I_eq = float(proc.equilibrium_current(ext))
    starts = model._layer_starts
    layers = []
    for k in sorted(starts):
        layers.append(dict(index=int(k) + 1, start_s=float(starts[k]), wait_s=float(model.waits.get(k, 0.0)),
                           interpass_temperature_C=(float(model.interpass[k]) - 273.15) if k in model.interpass else None))
    Tmax = max((l["interpass_temperature_C"] for l in layers if l["interpass_temperature_C"] is not None), default=None)
    lim_T = crit.max_interpass_temperature_C
    if lim_T is None and interpass_limit is not None:
        lim_T = float(interpass_limit) - 273.15
    stl = outdir / "part.stl"
    rec = dict(
        schema=SCHEMA, kind="simulation-based build record", statement=STATEMENT,
        generated_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        software=dict(name="openwaam", version=openwaam.__version__),
        part=dict(id=part_id or getattr(plan.part, "name", "part"), name=getattr(plan.part, "name", None),
                  geometry_sha256=_sha256(stl) if stl.exists() else None,
                  volume_cm3=_volume_cm3(plan.part),
                  size_mm=[float(v * 1e3) for v in plan.toolpath.summary()["size"]]),
        operator=operator,
        material=dict(name=material.name, T_solidus_K=material.T_solidus, T_liquidus_K=material.T_liquidus),
        process=dict(transfer_mode=proc.transfer_mode, arc_power_W=proc.arc_power_W, current_A=proc.current, voltage_V=proc.voltage, efficiency=proc.efficiency,
                     wire_feed_m_min=proc.wire_feed_speed * 60, wire_diameter_mm=proc.wire_diameter * 1e3,
                     travel_speed_mm_s=proc.travel_speed * 1e3, heat_input_J_mm=proc.power / proc.travel_speed * 1e-3,
                     current_for_this_wire_feed_A=I_eq),
        plan=dict(layers=plan.toolpath.n_layers, weld_length_m=plan.toolpath.weld_length, arc_time_s=plan.toolpath.arc_time,
                  bead_width_mm=plan.step_over * 1e3, layer_height_mm=plan.layer_height * 1e3,
                  build_time_s=float(model.t - model.cfg.final_cooling), interpass_wait_s=float(model.t_shift),
                  energy_kWh=float(s["energy_in"] / 3.6e6), robot=info, feature_power=dict(plan.feature_power)),
        layers=layers,
        evidence=dict(
            thermal=dict(energy_evaporated_J=s["energy_evaporated_J"], energy_capped_J=s["energy_capped_J"],
                         voxel_mm=[float(v * 1e3) for v in model.d], peak_temperature_K=float(np.nanmax(model.Tpeak)),
                         interpass_limit_C=lim_T, highest_interpass_temperature_C=Tmax),
            defect_map=dict(summary=ds, regions=defect.regions[:200], regions_listed=min(len(defect.regions), 200),
                            regions_total=len(defect.regions), map_criteria=asdict(defect.criteria),
                            indicator_criteria=asdict(defect.report.criteria), indicators=defect.report.table()),
            distortion={k: v for k, v in (distortion or {}).items() if k != "result"} or None,
            cost=_cost(plan, model, material, rates),
            melt_pool=[dict(p) for p in pools] if pools else None),
        model_status=dict(MODEL_STATUS),
        acceptance_criteria=asdict(crit),
        warnings=list(dict.fromkeys(list(getattr(model, "warnings", []) or []) + list(warnings or []))),
    )
    weak, fair = "uncalibrated indicator", "model validated on one benchmark"
    reach = info.get("all_reachable")
    speed = info.get("max_joint_speed_fraction")
    checks = [
        _check("lack_of_fusion_fraction", "Share of the part marked as possible lack of fusion", ds["lack_of_fusion"]["fraction"],
               crit.max_lack_of_fusion_fraction, "fraction", "defect map from the thermal history", weak),
        _check("largest_lack_of_fusion_region", "Largest connected region of possible lack of fusion", ds["lack_of_fusion"]["largest_region_mm3"],
               crit.max_lack_of_fusion_region_mm3, "mm3", "defect map from the thermal history", weak),
        _check("porosity_fraction", "Share of the part marked as possible porosity", ds["porosity"]["fraction"],
               crit.max_porosity_fraction, "fraction", "defect map from the thermal history", weak),
        _check("largest_porosity_region", "Largest connected region of possible porosity", ds["porosity"]["largest_region_mm3"],
               crit.max_porosity_region_mm3, "mm3", "defect map from the thermal history", weak),
        _check("interpass_temperature", "Highest temperature at the arc start point when a layer begins", Tmax, lim_T, "C",
               "part-scale thermal model", fair),
        _check("distortion", "Largest displacement after release", None if not distortion else distortion["max_displacement"] * 1e3,
               crit.max_distortion_mm if distortion else None, "mm", "inherent-strain model" + (f", setting {distortion['setting']}" if distortion else ""),
               "order of magnitude only"),
        _check("robot_reach", "Every point of the path can be reached", None if reach is None else (0.0 if reach else 1.0),
               0.0 if crit.require_reachable else None, "unreachable (1) or not (0)", "inverse kinematics of the arm model", "geometry agrees with the manufacturer's data"),
        _check("joint_speed", "Largest joint speed as a share of its limit", speed, crit.max_joint_speed_fraction, "fraction",
               "planned joint trajectory", "speed limits are the manufacturer's"),
        _check("arc_consistency", "Mismatch between the set current and the current this wire feed draws",
               abs(proc.current - I_eq) / I_eq, crit.max_arc_mismatch, "fraction", "wire-melting relation at a 12 mm extension",
               "within 8 % on measured points for 1.2 mm steel wire; literature constants for steel only"),
        _check("build_time", "Build time including interpass waits", float(model.t - model.cfg.final_cooling), crit.max_build_time_s, "s",
               "part-scale thermal model", fair),
    ]
    checks += _pool_checks(pools, crit)
    rec["checks"] = checks
    failed = [c["id"] for c in checks if c["result"] == "fail"]
    rec["verdict"] = "does not meet the stated limits" if failed else "meets the stated limits"
    if not failed and any(c["limit"] is not None and c["result"] == "not evaluated"
                          and "lack_of_fusion" in c["id"] for c in checks):
        rec["verdict"] = "incomplete: lack of fusion not resolved"
    rec["failed_checks"] = failed
    rec["not_evaluated"] = [c["id"] for c in checks if c["result"] == "not evaluated"]
    manifest = {}
    for f in list(files) + ["part.stl", "part.gcode", "part.mod", "defect_map.png", "defect_map.vtk", "defect_regions.csv",
                            "history_maps.png", "defect_maps.png", "distortion.png"]:
        p = outdir / f
        if p.exists() and f not in manifest:
            manifest[f] = dict(sha256=_sha256(p), bytes=p.stat().st_size)
    rec["files"] = manifest
    rec = _clean(rec)
    rec["seal"] = dict(algorithm="sha256", digest=_seal(rec),
                       covers="every field of this record except the seal; the listed files by their own hashes",
                       note="shows that nothing changed since the record was written; it does not identify the author")
    (outdir / "record.json").write_text(json.dumps(rec, indent=1))
    write_report(rec, outdir / "report.html", outdir)
    return rec


def certify_part(part, material="ER70S-6", process=None, outdir="out/certify", criteria: AcceptanceCriteria | None = None,
                 distortion: str | None = "isotropic", arm: str | None = "abb_irb2600", voxel=4e-3, interpass_temperature=473.15,
                 part_id=None, operator=None, feature_power=None, verbose=True, clamp="bottom", pools=None) -> dict:
    """Plan, simulate, map defects, estimate distortion, check against the limits, and write the sealed record.

    part        a solid from ``openwaam.solids`` or ``openwaam.parts`` (see ``VoxelSolid.from_stl``)
    distortion  a name from ``DISTORTION_SETTINGS`` ("wall", "block", "isotropic") or None to leave it out
    pools       evidence blocks from ``simulate_pool`` or ``pool_evidence`` for a few places in the build, or None
    Returns the record (also written to outdir/record.json with report.html beside it).
    """
    from .defects import defect_map
    from .materials import get_material
    from .workflow import run_part
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    mat = get_material(material) if isinstance(material, str) else material
    plan, model, rep = run_part(part, material=mat, process=process, outdir=str(outdir), voxel=voxel, arm=arm,
                                interpass_temperature=interpass_temperature, feature_power=feature_power, verbose=verbose)
    dm = defect_map(model.fields(), rep.criteria)
    dm.plot(outdir / "defect_map.png", title=f"Possible lack of fusion and porosity, {mat.name}")
    dm.regions_csv(outdir / "defect_regions.csv")
    dm.to_vtk(outdir / "defect_map.vtk")
    dist = None
    if distortion:
        from .partscale import estimate_distortion_checked
        dist, dwarn = estimate_distortion_checked(model, setting=distortion, clamp=clamp)   # other settings if it fails
        if verbose:
            for w in dwarn:
                print("warning:", w)
    if dist is not None:
        try:
            from . import viz
            viz.plot_distortion(dist["result"], outdir / "distortion.png")
        except Exception:                                    # a picture is not worth failing the record for
            pass
    rec = build_record(plan, model, dm, mat, outdir, criteria=criteria, distortion=dist, part_id=part_id, operator=operator,
                       interpass_limit=interpass_temperature, pools=pools, warnings=dwarn if distortion else None)
    if verbose:
        print(f"record: {rec['verdict']}; failed: {rec['failed_checks'] or 'none'}; not evaluated: {rec['not_evaluated'] or 'none'}")
    return rec


def verify_record(path, base=None) -> dict:
    """Recompute the seal of a record and the hashes of its files. Returns dict(ok, problems)."""
    path = Path(path)
    rec = json.loads(path.read_text())
    base = Path(base) if base is not None else path.parent
    problems = []
    if rec.get("seal", {}).get("digest") != _seal(rec):
        problems.append("seal does not match the record: the record was changed after it was sealed")
    for name, meta in rec.get("files", {}).items():
        p = base / name
        if not p.exists():
            problems.append(f"{name}: file is missing")
        elif _sha256(p) != meta["sha256"]:
            problems.append(f"{name}: file differs from the one that was recorded")
    return dict(ok=not problems, problems=problems, files_checked=len(rec.get("files", {})), verdict=rec.get("verdict"))


LOG_COLUMNS = {"current_A": ("process", "current_A"), "voltage_V": ("process", "voltage_V"),
               "travel_speed_mm_s": ("process", "travel_speed_mm_s"), "wire_feed_m_min": ("process", "wire_feed_m_min")}


def compare_with_log(record_path, log_csv, out=None, tolerance=0.10, interpass_margin_C=0.0) -> dict:
    """Set the log of the real build against the planned record.

    log_csv: one row per layer with a ``layer`` column (1-based) and any of current_A, voltage_V,
    travel_speed_mm_s, wire_feed_m_min, interpass_temperature_C. A value further than ``tolerance``
    (relative) from the plan, or an interpass temperature above the record's limit, is a deviation.
    Writes a new sealed record (default: record_as_built.json beside the original) and returns it.
    """
    record_path = Path(record_path)
    rec = json.loads(record_path.read_text())
    rows = list(csv.DictReader(open(log_csv)))
    limit = rec["evidence"]["thermal"].get("interpass_limit_C")
    deviations, seen = [], set()
    for row in rows:
        k = int(float(row["layer"])); seen.add(k)
        for col, (sec, key) in LOG_COLUMNS.items():
            if row.get(col) not in (None, ""):
                v, p = float(row[col]), float(rec[sec][key])
                if abs(v - p) > tolerance * abs(p):
                    deviations.append(dict(layer=k, quantity=col, logged=v, planned=p, relative=(v - p) / p))
        if row.get("interpass_temperature_C") not in (None, "") and limit is not None:
            v = float(row["interpass_temperature_C"])
            if v > limit + interpass_margin_C:
                deviations.append(dict(layer=k, quantity="interpass_temperature_C", logged=v, planned=limit, relative=(v - limit) / max(limit, 1.0)))
    planned = {l["index"] for l in rec["layers"]}
    missing = sorted(planned - seen)
    rec["as_built"] = _clean(dict(
        log_sha256=_sha256(log_csv), log_file=os.path.basename(str(log_csv)), layers_logged=len(seen), layers_planned=len(planned),
        layers_missing_from_log=missing, tolerance=tolerance, deviations=deviations,
        verdict="deviates from the plan" if (deviations or missing) else "follows the plan within tolerance",
        note="Compares logged process values with the plan, layer by layer. It does not re-simulate the build as it was made."))
    rec["seal"]["digest"] = _seal(rec)
    out = Path(out) if out is not None else record_path.with_name("record_as_built.json")
    out.write_text(json.dumps(rec, indent=1))
    return rec


# ------------------------------------------------------------------ report
def _img(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def write_report(rec: dict, path, base=None):
    """One self-contained HTML page for people."""
    base = Path(base) if base is not None else Path(path).parent
    e = lambda v: html.escape(str(v))
    num = lambda v, n=3: "n/a" if v is None else (f"{v:.{n}g}" if isinstance(v, float) else str(v))
    badge = {"pass": "#1b7f3b", "fail": "#b3261e", "not evaluated": "#6b7280"}
    rows = "".join(f"<tr><td>{e(c['description'])}</td><td class=n>{num(c['value'])}</td><td class=n>{num(c['limit'])}</td><td>{e(c['unit'])}</td>"
                   f"<td><span class=b style='background:{badge[c['result']]}'>{c['result']}</span></td><td class=s>{e(c['basis'])}; {e(c['confidence'])}</td></tr>"
                   for c in rec["checks"])
    regs = rec["evidence"]["defect_map"]["regions"][:15]
    reg_rows = "".join(f"<tr><td class=n>{r['id']}</td><td>{e(r['type'].replace('_', ' '))}</td><td>{e(r['cause'])}</td><td class=n>{r['volume_mm3']:.0f}</td>"
                       f"<td class=n>{r['centroid_mm'][0]:.0f}, {r['centroid_mm'][1]:.0f}, {r['centroid_mm'][2]:.0f}</td><td class=n>{r['layers'][0] + 1} to {r['layers'][1] + 1}</td></tr>"
                       for r in regs) or "<tr><td colspan=6>none</td></tr>"
    lay = rec["layers"]
    lay_rows = "".join(f"<tr><td class=n>{l['index']}</td><td class=n>{l['start_s']:.0f}</td><td class=n>{l['wait_s']:.0f}</td>"
                       f"<td class=n>{num(l['interpass_temperature_C'])}</td></tr>" for l in lay[:40])
    files = "".join(f"<tr><td>{e(k)}</td><td class=n>{v['bytes']}</td><td class=h>{v['sha256']}</td></tr>" for k, v in rec["files"].items())
    status = "".join(f"<tr><td>{e(k)}</td><td>{e(v)}</td></tr>" for k, v in rec["model_status"].items())
    p, pr, pl = rec["part"], rec["process"], rec["plan"]
    ok = rec["verdict"] == "meets the stated limits"
    pics = ""
    for f, cap in (("defect_map.png", "Possible lack of fusion and porosity: cuts through the worst places"),
                   ("history_maps.png", "Thermal history"), ("distortion.png", "Distortion estimate")):
        if (base / f).exists():
            pics += f"<figure><img src='{_img(base / f)}' alt='{e(cap)}'><figcaption>{e(cap)}</figcaption></figure>"
    dist = rec["evidence"].get("distortion")
    dist_txt = (f"<p>Distortion estimate: {dist['max_displacement']*1e3:.2f} mm largest displacement, setting <b>{e(dist['setting'])}</b>. {e(dist['confidence'])}.</p>"
                if dist else "<p>Distortion was not estimated.</p>")
    pools = rec["evidence"].get("melt_pool")
    pool_html = ""
    if pools:
        p_rows = "".join(
            f"<tr><td>{e(q['location'])}</td><td class=n>{q['pool_mm']['length']:.1f} x {q['pool_mm']['width']:.1f} x {q['pool_mm']['depth']:.1f}</td>"
            f"<td class=n>{q['bead_mm']['width']:.1f} x {q['bead_mm']['height']:.1f}</td><td class=n>{q['bead_mm']['penetration']:.2f}</td>"
            f"<td class=n>{q['dilution']:.2f}</td><td class=n>{q['peak_temperature_C']:.0f}</td><td class=n>{q['boiling_margin_C']:.0f}</td>"
            f"<td class=n>{num(q['pool_length_drift'])}</td><td class=s>{q['grid_mm']:.2f} mm grid, {q['time_s']:.2f} s from {q['initial_temperature_C']:.0f} C. {e(q['note'])}</td></tr>"
            for q in pools)
        pool_html = ("<h2>Melt pool</h2><table><tr><th>Place</th><th>Pool l x w x d (mm)</th><th>Bead w x h (mm)</th><th>Penetration (mm)</th>"
                     "<th>Dilution</th><th>Hottest metal (C)</th><th>Margin to boiling (C)</th><th>Length drift</th><th>Run</th></tr>" + p_rows + "</table>")
    ab = rec.get("as_built")
    ab_html = ""
    if ab:
        d_rows = "".join(f"<tr><td class=n>{d['layer']}</td><td>{e(d['quantity'])}</td><td class=n>{num(d['logged'], 4)}</td><td class=n>{num(d['planned'], 4)}</td>"
                         f"<td class=n>{100*d['relative']:+.0f} %</td></tr>" for d in ab["deviations"][:40]) or "<tr><td colspan=5>none</td></tr>"
        ab_html = (f"<h2>As built</h2><p>Log {e(ab['log_file'])}: {ab['layers_logged']} of {ab['layers_planned']} layers. <b>{e(ab['verdict'])}</b>. {e(ab['note'])}</p>"
                   f"<table><tr><th>Layer</th><th>Quantity</th><th>Logged</th><th>Planned</th><th>Difference</th></tr>{d_rows}</table>")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Build record {e(p['id'])}</title><style>
body{{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;color:#14181f;background:#f6f7f9;margin:0}}main{{max-width:1040px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:26px;margin:0 0 4px}}h2{{font-size:18px;margin:34px 0 8px;border-bottom:1px solid #d9dce1;padding-bottom:4px}}
.caveat{{background:#fff4e5;border-left:5px solid #f2681f;padding:12px 16px;margin:16px 0;border-radius:4px}}
.verdict{{display:inline-block;padding:6px 14px;border-radius:999px;color:#fff;font-weight:600;background:{'#1b7f3b' if ok else '#b3261e'}}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:13.5px}}th,td{{padding:6px 9px;border-bottom:1px solid #e6e8ec;text-align:left;vertical-align:top}}
th{{background:#eef0f3;font-weight:600}}td.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}td.s{{color:#4b5563;font-size:12.5px}}td.h{{font-family:ui-monospace,monospace;font-size:11px;word-break:break-all}}
.b{{color:#fff;border-radius:4px;padding:1px 7px;font-size:12px;white-space:nowrap}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}}
.card{{background:#fff;border:1px solid #e6e8ec;border-radius:6px;padding:10px 12px}}.card b{{display:block;font-size:12px;color:#5b6672;font-weight:600}}
figure{{margin:14px 0;background:#fff;border:1px solid #e6e8ec;border-radius:6px;padding:8px}}img{{max-width:100%}}figcaption{{font-size:12.5px;color:#4b5563}}
footer{{margin-top:36px;font-size:12px;color:#5b6672}}</style></head><body><main>
<h1>Build record: {e(p['id'])}</h1>
<div>Generated {e(rec['generated_utc'])} by openwaam {e(rec['software']['version'])}{(' for ' + e(rec['operator'])) if rec.get('operator') else ''}</div>
<div class="caveat"><b>Not a certificate of conformity.</b> {e(rec['statement'])}</div>
<p><span class="verdict">Simulated build {e(rec['verdict'])}</span>
{(' &nbsp; Failed: ' + e(', '.join(rec['failed_checks']))) if rec['failed_checks'] else ''}{(' &nbsp; Not evaluated: ' + e(', '.join(rec['not_evaluated']))) if rec['not_evaluated'] else ''}</p>
<div class="grid">
<div class="card"><b>Part</b>{e(p.get('name') or p['id'])}<br>{' x '.join(f'{v:.0f}' for v in p['size_mm'])} mm{'' if p.get('volume_cm3') is None else f", {p['volume_cm3']:.1f} cm3"}</div>
<div class="card"><b>Material</b>{e(rec['material']['name'])}</div>
<div class="card"><b>Process</b>{pr['current_A']:.0f} A, {pr['voltage_V']:.1f} V, {pr['wire_feed_m_min']:.1f} m/min, {pr['travel_speed_mm_s']:.1f} mm/s<br>{pr['heat_input_J_mm']:.0f} J/mm</div>
<div class="card"><b>Build</b>{pl['layers']} layers, {pl['weld_length_m']:.1f} m of bead<br>{pl['build_time_s']/60:.0f} min, of which {pl['interpass_wait_s']/60:.0f} min waiting</div>
</div>
<h2>Acceptance checks</h2>
<table><tr><th>Check</th><th>Value</th><th>Limit</th><th>Unit</th><th>Result</th><th>Basis and confidence</th></tr>{rows}</table>
{('<h2>Warnings</h2><ul>' + ''.join(f'<li>{e(w)}</li>' for w in rec.get('warnings') or []) + '</ul>') if rec.get('warnings') else ''}
<h2>Defect map</h2>{pics}
<table><tr><th>No.</th><th>Type</th><th>Cause</th><th>Volume (mm3)</th><th>Position x, y, z (mm)</th><th>Layers</th></tr>{reg_rows}</table>
<p class="s">{e(rec['evidence']['defect_map']['summary']['note'])} {rec['evidence']['defect_map']['regions_total']} regions in all; the largest 15 are listed.</p>
{dist_txt}
{pool_html}
{ab_html}
<h2>Layers as planned</h2>
<table><tr><th>Layer</th><th>Start (s)</th><th>Wait before it (s)</th><th>Temperature at arc start (C)</th></tr>{lay_rows}</table>
{'' if len(lay) <= 40 else f'<p class=s>First 40 of {len(lay)} layers; all are in record.json.</p>'}
<h2>How far each model can be trusted</h2><table><tr><th>Model</th><th>Status</th></tr>{status}</table>
<h2>Files and seal</h2><table><tr><th>File</th><th>Bytes</th><th>SHA-256</th></tr>{files}</table>
<p>Seal (SHA-256 of the record): <span style="font-family:ui-monospace,monospace;font-size:12px;word-break:break-all">{e(rec['seal']['digest'])}</span><br>
<span class="s">{e(rec['seal']['note'])}. Check with <code>openwaam verify record.json</code>.</span></p>
<footer>{e(SCHEMA)}</footer></main></body></html>"""
    Path(path).write_text(page)
    return Path(path)
