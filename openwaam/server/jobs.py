"""One job of the web server: the request, the geometry, the run, and the files the browser reads.

Nothing here knows about HTTP. `run_job` is what the worker process calls; it can be called directly.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

import numpy as np

from ..materials import MATERIALS, get_material
from ..process import ARC_EFFICIENCY, Process
from ..robot import ARMS

MAX_SIZE_M = 0.5            # largest part dimension the server accepts
MIN_SIZE_M = 0.01
UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}
LEVELS = ("plan", "build", "full")
IMAGE_KINDS = ("auto", "extrude", "revolve")
WIRES_MM = (0.8, 0.9, 1.0, 1.2, 1.6)
STL_EXT, IMAGE_EXT = (".stl",), (".png", ".jpg", ".jpeg", ".webp", ".bmp")


class SpecError(ValueError):
    """The request cannot be run. The message is written for the person who made it."""


def _number(form, name, default, lo, hi, unit):
    raw = form.get(name, None)
    if raw is None or str(raw).strip() == "":
        return None if default is None else float(default)
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise SpecError(f"{name}: '{raw}' is not a number") from None
    if not np.isfinite(v) or not (lo <= v <= hi):
        raise SpecError(f"{name}: {v:g} {unit} is outside what this server runs ({lo:g} to {hi:g} {unit})")
    return v


def _choice(form, name, default, allowed):
    v = str(form.get(name, default) or default).strip()
    if v not in allowed:
        raise SpecError(f"{name}: '{v}' is not available; choose one of {', '.join(str(a) for a in allowed)}")
    return v


@dataclass(frozen=True)
class JobSpec:
    material: str = "ER70S-6"
    arm: str = "abb_irb2600"
    level: str = "plan"                 # 'plan': beads, robot, programs. 'build': + thermal simulation, defect modes.
                                        # 'full': + a melt-pool run, distortion and the sealed build record
    current: float = 164.0              # A
    voltage: float = 17.8               # V
    wire_feed: float = 4.0              # m/min
    travel_speed: float = 6.0           # mm/s
    wire_diameter: float = 1.2          # mm
    interpass_C: float = 200.0          # wait before each layer until the part is below this
    units: str = "mm"                   # of an uploaded STL
    size_mm: float = 0.0                # largest dimension; needed for a photo, optional rescale for an STL (0: keep)
    image_kind: str = "auto"            # how one photo becomes a solid
    height_mm: float = 0.0              # extrusion height for a photo seen from above (0: a fifth of its size)
    bore_mm: float = 0.0                # bore diameter of a round part seen from the side
    reorient: bool = True               # choose the build direction with the least overhang
    # acceptance limits for the build record of level 'full'; 0 means: record the value, do not judge it
    max_build_time_h: float = 0.0
    max_distortion_mm: float = 0.0
    min_boiling_margin_C: float = 0.0
    max_bead_width_error_pct: float = 0.0

    transfer_mode: str = "gmaw"
    arc_power_W: float | None = None

    @classmethod
    def from_form(cls, form) -> "JobSpec":
        d = cls()
        return cls(
            material=_choice(form, "material", d.material, sorted(MATERIALS)),
            arm=_choice(form, "arm", d.arm, sorted(ARMS)),
            level=_choice(form, "level", d.level, LEVELS),
            current=_number(form, "current", d.current, 40, 400, "A"),
            transfer_mode=_choice(form, "transfer_mode", d.transfer_mode, sorted(ARC_EFFICIENCY)),
            arc_power_W=_number(form, "arc_power_W", None, 0, 50000, "W"),
            voltage=_number(form, "voltage", d.voltage, 8, 40, "V"),
            wire_feed=_number(form, "wire_feed", d.wire_feed, 0.5, 20, "m/min"),
            travel_speed=_number(form, "travel_speed", d.travel_speed, 1, 30, "mm/s"),
            wire_diameter=float(_choice(form, "wire_diameter", f"{d.wire_diameter:g}", [f"{w:g}" for w in WIRES_MM])),
            interpass_C=_number(form, "interpass_C", d.interpass_C, 30, 600, "°C"),
            units=_choice(form, "units", d.units, sorted(UNITS)),
            size_mm=_number(form, "size_mm", d.size_mm, 0, 1e3 * MAX_SIZE_M, "mm"),
            image_kind=_choice(form, "image_kind", d.image_kind, IMAGE_KINDS),
            height_mm=_number(form, "height_mm", d.height_mm, 0, 1e3 * MAX_SIZE_M, "mm"),
            bore_mm=_number(form, "bore_mm", d.bore_mm, 0, 1e3 * MAX_SIZE_M, "mm"),
            reorient=str(form.get("reorient", "true")).lower() not in ("0", "false", "no", "off"),
            max_build_time_h=_number(form, "max_build_time_h", 0, 0, 1000, "h"),
            max_distortion_mm=_number(form, "max_distortion_mm", 0, 0, 1000, "mm"),
            min_boiling_margin_C=_number(form, "min_boiling_margin_C", 0, 0, 5000, "°C"),
            max_bead_width_error_pct=_number(form, "max_bead_width_error_pct", 0, 0, 1000, "%"),
        )

    def criteria(self):
        from ..certify import AcceptanceCriteria
        pos = lambda v, k=1.0: (v * k) if v > 0 else None
        return AcceptanceCriteria(max_build_time_s=pos(self.max_build_time_h, 3600.0), max_distortion_mm=pos(self.max_distortion_mm),
                                  min_boiling_margin_C=pos(self.min_boiling_margin_C), max_bead_width_error=pos(self.max_bead_width_error_pct, 0.01))

    def process(self) -> Process:
        return Process(transfer_mode=self.transfer_mode, arc_power_W=self.arc_power_W,
                       current=self.current, voltage=self.voltage, wire_feed_speed=self.wire_feed / 60.0,
                       wire_diameter=self.wire_diameter * 1e-3, travel_speed=self.travel_speed * 1e-3)


# ---------------------------------------------------------------------------------------------------- geometry
def check_upload(name: str, data: bytes) -> str:
    """Return the name the upload is stored under ('input.stl' or 'input.png'), or raise SpecError.
    The stored file is rewritten from what was parsed; the person's file name is not used."""
    ext = os.path.splitext(name or "")[1].lower()
    if ext in STL_EXT:
        return "input.stl"
    if ext in IMAGE_EXT:
        return "input.png"
    raise SpecError(f"file: '{ext or name}' is not accepted; upload an STL mesh or a photo ({', '.join(IMAGE_EXT)})")


def normalise_upload(stored: str, data: bytes, path) -> None:
    """Parse the upload and write a clean copy. Raises SpecError when it is not what its extension says."""
    if stored == "input.stl":
        import tempfile
        from ..robot.slicer import load_stl, save_stl
        with tempfile.NamedTemporaryFile(suffix=".stl") as f:
            f.write(data); f.flush()
            try:
                tris = load_stl(f.name)
            except Exception:
                tris = np.zeros((0, 3, 3))
        if len(tris) < 4 or not np.isfinite(tris).all():
            raise SpecError("file: this is not a readable STL mesh")
        save_stl(path, tris)
    else:
        import io
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = 40_000_000
        try:
            im = Image.open(io.BytesIO(data)); im.load()
        except Exception:
            raise SpecError("file: this is not a readable image") from None
        im = im.convert("RGB")
        im.thumbnail((1600, 1600))
        im.save(path, "PNG")


def load_part(spec: JobSpec, path, max_size_m: float = MAX_SIZE_M):
    """The uploaded file as a voxel solid in metres, standing on the build plate."""
    from ..solids import VoxelSolid
    path = str(path)
    if path.lower().endswith(".stl"):
        from ..robot.slicer import load_stl, save_stl
        tris = load_stl(path) * UNITS[spec.units]
        ext = float((tris.reshape(-1, 3).max(0) - tris.reshape(-1, 3).min(0)).max())
        if spec.size_mm > 0 and ext > 0:
            tris = tris * (spec.size_mm * 1e-3 / ext); ext = spec.size_mm * 1e-3
        _check_size(ext, max_size_m, f"read in {spec.units}")
        scaled = path[:-4] + "_m.stl"
        save_stl(scaled, tris)
        part = VoxelSolid.from_stl(scaled, h=_part_voxel(ext), name="uploaded mesh")
        os.remove(scaled)
        if not part.occ.any():
            raise SpecError("file: the mesh encloses no volume; it must be a closed surface")
    else:
        if spec.size_mm <= 0:
            raise SpecError("size_mm: a photo has no scale; give the largest dimension of the part in millimetres")
        size = spec.size_mm * 1e-3
        _check_size(size, max_size_m, "as given")
        from ..vision import part_from_images
        try:
            part = part_from_images(path, size, kind=spec.image_kind, height=spec.height_mm * 1e-3 or None, bore=0.5e-3 * spec.bore_mm,
                                    voxel=_part_voxel(size))
        except Exception as e:
            raise SpecError(f"file: no part could be read from this photo ({e}). A plain background and one part work best.") from None
    part.build_direction = "+z"
    if spec.reorient:
        # keep the orientation the part came in unless it overhangs: a flat plate must not be stood on its edge
        best, up, table = part.best_orientation()
        if table["+z"][0] > 0.02 and table[up][0] < 0.5 * table["+z"][0]:
            part = best; part.build_direction = up
    return part


def _check_size(ext, max_size_m, how):
    if ext > max_size_m:
        raise SpecError(f"size_mm: the part is {1e3 * ext:.0f} mm across ({how}), larger than the {1e3 * max_size_m:.0f} mm this server builds")
    if ext < MIN_SIZE_M:
        raise SpecError(f"size_mm: the part is {1e3 * ext:.2f} mm across ({how}), too small to build from weld beads; check the units")


def _part_voxel(ext):
    return float(np.clip(ext / 140.0, 1.0e-3, 3.0e-3))


def _thermal_voxel(part):
    """Coarse enough that a public job stays within minutes: about 40 000 part voxels at most."""
    return float(np.clip((part.volume()["total"] / 40_000.0) ** (1 / 3), 3.0e-3, 8.0e-3))


# ---------------------------------------------------------------------------------------------------- the run
def run_job(spec: JobSpec, outdir, input_name: str, progress=None, max_size_m: float = MAX_SIZE_M, max_weld_m: float = 600.0,
            pool_options: dict | None = None) -> dict:
    """Plan (and, for level 'build', simulate) the uploaded part. Writes the programs, result.json and scene.json into outdir."""
    from ..workflow import get_arm, run_part
    outdir = str(outdir)
    say = progress or (lambda stage, message: None)
    say("geometry", "reading the part")
    part = load_part(spec, os.path.join(outdir, input_name), max_size_m)
    proc, mat = spec.process(), get_material(spec.material)
    length = part.volume()["total"] / proc.bead_area
    if length > max_weld_m:
        raise SpecError(f"size_mm: this part needs about {length:.0f} m of bead with these settings, more than the {max_weld_m:.0f} m "
                        "this server plans; make it smaller or the bead larger")
    say("plan", "slicing into beads and solving the robot motion")
    thermal = spec.level in ("build", "full")
    if thermal:
        say("plan", "planning, then simulating the build layer by layer (this is the long step)")
    plan, model, rep = run_part(part, mat, proc, outdir, voxel=_thermal_voxel(part), interpass_temperature=spec.interpass_C + 273.15,
                                arm=spec.arm, thermal=thermal, verbose=False)
    say("results", "writing the results")
    report = json.load(open(os.path.join(outdir, "report.json")))
    s = plan.summary(); info = s["robot"]
    res = dict(
        spec=asdict(spec), material=mat.name,
        part=dict(size_mm=[round(1e3 * v, 1) for v in plan.part.size], volume_cm3=round(1e6 * part.volume()["total"], 1),
                  source=getattr(part, "source", ""), build_direction=getattr(part, "build_direction", "+z"),
                  mass_kg=round(part.volume()["total"] * mat.rho, 3)),
        plan=dict(layers=int(s["layers"]), weld_length_m=round(s["weld_length"], 2), arc_time_s=round(s["arc_time"], 1),
                  bead_width_mm=round(1e3 * float(plan.bead.width), 2), layer_height_mm=round(1e3 * float(plan.layer_height), 2),
                  step_over_mm=round(1e3 * float(plan.step_over), 2), wire_kg=round(s["wire_volume"] * mat.rho, 3)),
        robot=dict(arm=info["arm"], all_reachable=bool(info["all_reachable"]), unreachable_points=int(info["n_unreachable"]),
                   max_joint_speed_fraction=round(float(info.get("max_joint_speed_fraction", 0.0)), 3),
                   min_joint_limit_margin_deg=round(float(info.get("min_joint_limit_margin_deg", 0.0)), 1),
                   duration_s=round(float(plan.trajectory.t[-1]), 1)),
        warnings=list(report.get("warnings", [])),
    )
    if thermal:
        dm = report.get("defect_map", {})
        res["thermal"] = dict(build_time_s=round(report["build_time"], 1), interpass_wait_s=round(report["interpass_wait"], 1),
                              energy_kwh=round(report["energy_kwh"], 2), voxel_mm=round(1e3 * float(model.d[0]), 1),
                              peak_temperature_C=round(float(np.nanmax(model.Tpeak)) - 273.15),
                              lack_of_fusion_fraction=dm.get("lack_of_fusion", {}).get("fraction"),
                              porosity_fraction=dm.get("porosity", {}).get("fraction"))
        if "cost" in report:
            c = report["cost"]
            res["cost"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items() if not isinstance(v, (dict, list))}
    if thermal:
        from ..defects import criteria_for, defect_map
        dm = defect_map(model.fields(), criteria_for(mat.name))
        json.dump(_defect_modes(dm), open(os.path.join(outdir, "defects.json"), "w"), separators=(",", ":"))
        res["defects"] = dict(regions=len(dm.regions), **{k: v for k, v in dm.summary().items() if k in ("lack_of_fusion", "porosity")})
    if spec.level == "full":
        say("pool", "resolving the melt pool of one bead")
        pool = None
        try:
            pool, frames = _melt_pool(mat, proc, plan, spec, **(pool_options or {}))
        except Exception as e:                                  # the rest of the record does not depend on it
            res["warnings"].append(f"melt-pool run failed ({type(e).__name__}: {e}); the record has no melt-pool evidence")
        if pool is not None:
            json.dump(frames, open(os.path.join(outdir, "pool.json"), "w"), separators=(",", ":"))
            b = pool["bead_mm"]
            if pool.get("touches_domain"):
                res["warnings"].append("melt pool reached the side of its domain: its width is a lower bound")
            res["pool"] = dict(bead_width_mm=round(b["width"], 2), bead_height_mm=round(b["height"], 2), penetration_mm=round(b["penetration"], 2),
                               peak_temperature_C=round(pool["peak_temperature_C"]), boiling_margin_C=round(pool["boiling_margin_C"]),
                               dilution=round(pool["dilution"], 3), touches_domain=bool(pool.get("touches_domain")), grid_mm=pool["grid_mm"],
                               time_s=pool["time_s"], note=pool.get("note", ""))
        say("distortion", "estimating distortion after release")
        from ..partscale import estimate_distortion_checked
        dist, dwarn = estimate_distortion_checked(model, setting="isotropic", clamp="bottom")   # falls back to other settings
        res["warnings"] += dwarn                                # None: the record is still written, distortion not evaluated
        if dist is not None:
            res["distortion"] = dict(max_displacement_mm=round(1e3 * dist["max_displacement"], 3), plate_bow_mm=round(1e3 * dist["substrate_bow"], 3),
                                     loose_elements=int(dist.get("loose_elements", 0)), setting=str(dist.get("setting", "")),
                                     confidence=str(dist.get("confidence", "")))
        say("record", "checking against the limits and sealing the record")
        from ..certify import build_record
        rec = build_record(plan, model, dm, mat, outdir, criteria=spec.criteria(), distortion=dist, part_id=os.path.basename(outdir)[:12],
                           operator="openwaam web server", interpass_limit=spec.interpass_C + 273.15, pools=[pool] if pool is not None else None,
                           warnings=res["warnings"])
        seal = rec.get("seal") or {}
        res["record"] = dict(verdict=rec["verdict"], failed=list(rec["failed_checks"]), not_evaluated=list(rec["not_evaluated"]),
                             checks=[dict(id=c["id"], description=c.get("description", c["id"]), value=c["value"], limit=c["limit"],
                                          unit=c.get("unit", ""), result=c["result"]) for c in rec["checks"]],
                             seal=seal.get("digest", "") if isinstance(seal, dict) else str(seal), files_hashed=len(rec.get("files", [])))
    res["files"] = sorted(f for f in os.listdir(outdir) if (f.split(".")[-1] in ("gcode", "mod", "stl", "png", "csv", "vtk") or f in ("report.html", "record.json")) and not f.startswith("input"))
    json.dump(_scene(plan, model, spec), open(os.path.join(outdir, "scene.json"), "w"), separators=(",", ":"))
    json.dump(res, open(os.path.join(outdir, "result.json"), "w"), indent=1, default=float)
    return res


def _scene(plan, model, spec, max_points=9000, max_frames=240):
    """What the browser draws: the torch path in the robot's frame with times, and the arm at key times. Millimetres, seconds."""
    from ..workflow import get_arm
    tr = plan.trajectory
    n = len(tr.t)
    # keep every change of arc state or layer, thin the rest
    keep = np.zeros(n, bool); keep[[0, n - 1]] = True
    keep[1:] |= (tr.arc[1:] != tr.arc[:-1]) | (tr.layer[1:] != tr.layer[:-1]); keep[:-1] |= keep[1:]
    step = max(1, int(np.ceil(n / max_points)))
    keep[::step] = True
    idx = np.nonzero(keep)[0]
    F = plan.part_frame if plan.part_frame is not None else np.eye(4)
    xyz = tr.pos[idx] @ F[:3, :3].T + F[:3, 3]
    t = np.asarray(tr.t)[idx]
    # the waits of a simulated build stretch the clock: shift every layer by the waits before it
    waits = {int(k): float(v) for k, v in getattr(model, "waits", {}).items()} if model is not None else {}
    shift = np.cumsum([waits.get(k, 0.0) for k in range(int(tr.layer.max()) + 1)])
    tb = t + shift[np.clip(tr.layer[idx].astype(int), 0, len(shift) - 1)]
    arm = get_arm(spec.arm)
    fi = np.unique(np.linspace(0, len(idx) - 1, min(max_frames, len(idx))).astype(int))
    joints = [np.round(1e3 * np.asarray(arm.joint_positions(tr.q[idx[i]])), 1).tolist() for i in fi]
    size = np.asarray(plan.part.size)
    return dict(
        units="mm, s", frame=np.round(1e3 * F[:3, 3], 1).tolist(), part_size=np.round(1e3 * size, 1).tolist(),
        bead_width=round(1e3 * float(plan.bead.width), 2), layer_height=round(1e3 * float(plan.layer_height), 2),
        layers=int(tr.layer.max()) + 1,
        path=dict(t=np.round(tb, 2).tolist(), xyz=np.round(1e3 * xyz, 2).tolist(), arc=tr.arc[idx].astype(int).tolist(),
                  layer=tr.layer[idx].astype(int).tolist()),
        robot=dict(name=arm.name, t=np.round(tb[fi], 2).tolist(), joints=joints),
        waits=[round(waits.get(k, 0.0), 1) for k in range(int(tr.layer.max()) + 1)],
    )


def _defect_modes(dm, max_voxels=60000):
    """What the page draws of the defect map: the part's outer voxels, and the marked voxels by mode. Indices, not metres."""
    f = dm.fields
    born = np.asarray(f["born"], bool)
    pad = np.pad(born, 1)
    inner = np.ones_like(born)
    for ax in range(3):
        for sh in (1, -1):
            inner &= np.roll(pad, sh, ax)[1:-1, 1:-1, 1:-1]
    kind = np.asarray(dm.kind)

    def pts(mask):
        idx = np.argwhere(mask)
        if len(idx) > max_voxels:
            idx = idx[:: int(np.ceil(len(idx) / max_voxels))]
        return idx.astype(int).tolist()

    modes = {"lack_of_fusion": born & (kind == 1), "porosity": born & (kind == 2), "both": born & (kind == 3)}
    shown = {k: pts(v) for k, v in modes.items()}
    regions = [dict(type=r["type"], volume_mm3=round(float(r["volume_mm3"]), 1), layers=[int(v) for v in r["layers"]], cause=r.get("cause", ""),
                    centroid_mm=[round(float(v), 1) for v in r.get("centroid_mm", r.get("centroid", [0, 0, 0]))]) for r in dm.regions[:12]]
    return dict(voxel_mm=round(1e3 * float(np.asarray(f["d"]).ravel()[0]), 3), shape=list(born.shape), part_voxels=int(born.sum()),
                shell=pts(born & ~inner), modes=shown, counts={k: len(v) for k, v in shown.items()}, regions=regions,
                note="Screening map: thresholds are not calibrated against sectioned builds. Possible porosity follows the part-scale "
                     "model's overheated pool and is not a prediction.")


def _melt_pool(mat, proc, plan, spec, h=0.5e-3, t_end=3.0, frames=60):
    """One bead on metal at the interpass temperature, on a coarse grid: the evidence block for the record, and frames for the page."""
    import base64
    from ..certify import pool_evidence
    from ..meltpool import MeltPoolConfig, MeltPoolSim
    w = float(plan.bead.width)
    cfg = MeltPoolConfig(lx=max(30e-3, 5e-3 + proc.travel_speed * t_end + 12e-3), ly=max(8e-3, 1.1 * w), lz=10e-3, h=h, substrate_thickness=5e-3,
                         torch_x0=5e-3, T_initial=spec.interpass_C + 273.15)
    sim = MeltPoolSim(mat, proc, cfg)
    T_boil = float(getattr(mat, "T_boil", getattr(mat, "T_boiling", mat.T_liquidus + 1300.0)))
    lo, hi = float(cfg.T_initial), T_boil
    out, hist, series = [], [], dict(length_mm=[], width_mm=[], depth_mm=[], peak_C=[])
    times = []

    def snap(s_):
        T = np.asarray(s_.interior(s_.T)); a = np.asarray(s_.interior(s_.alpha))
        metal = a > 0.5
        q = np.clip(1 + 254 * (T - lo) / (hi - lo), 1, 255).astype(np.uint8)
        q[~metal] = 0                                                       # 0 = shielding gas
        side = q[:, 0, :]                                                   # the symmetry plane under the arc: x, z
        top = np.where(metal, q, 0).max(axis=2)                             # hottest metal in each column: x, y
        d = s_.pool_dimensions()
        hist.append((float(s_.t), float(d["length"])))
        times.append(round(float(s_.t), 4))
        series["length_mm"].append(round(1e3 * float(d["length"]), 2)); series["width_mm"].append(round(1e3 * float(d["width"]), 2))
        series["depth_mm"].append(round(1e3 * float(d["depth"]), 2))
        series["peak_C"].append(round(float(np.nanmax(np.where(metal, T, np.nan))) - 273.15))
        out.append(dict(side=base64.b64encode(np.ascontiguousarray(side.T[::-1]).tobytes()).decode(),      # rows from the top down
                        top=base64.b64encode(np.ascontiguousarray(top.T).tobytes()).decode(),
                        torch_x=round(1e3 * float(s_.torch_position()[0]), 2)))

    sim.run(t_end, callback=snap, callback_dt=t_end / frames, verbose=False)
    if not times or times[-1] < sim.t - 1e-9:
        snap(sim)
    pool = pool_evidence(sim, "one bead on metal at the interpass temperature, coarse grid", float(plan.layer_height), w, None, hist)
    nx, ny, nz = np.asarray(sim.interior(sim.T)).shape
    data = dict(shape=[int(nx), int(ny), int(nz)], h_mm=round(1e3 * h, 3), t=times, frames=out, series=series,
                T_range_C=[round(lo - 273.15), round(hi - 273.15)], liquidus_C=round(mat.T_liquidus - 273.15), solidus_C=round(mat.T_solidus - 273.15),
                half_width=bool(cfg.symmetry_y), material=mat.name,
                note="Coarse grid for speed. Penetration is under-predicted: the model has no plasma jet.")
    return pool, data
