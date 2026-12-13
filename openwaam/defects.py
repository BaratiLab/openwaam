"""Defect indicators from the thermal history of a build.

These are screening indicators, not predictions of a defect count. Each maps
one quantity of the thermal history onto a 0..1 risk between an "ok" and a
"bad" threshold. The thresholds in ``criteria_for`` are engineering starting
points per alloy family; they have not been calibrated against sectioned
builds. Calibrate them on your own coupons before trusting the numbers.

lack_of_fusion   Metal inside the part that was welded onto (a later bead lies on
                 it or beside it) but was never taken back to its solidus. Voxels
                 on a free side surface are left out: an unmelted bead toe there
                 is surface waviness, not an internal defect.
vaporisation     Peak temperature approaching the boiling point: porosity,
                 spatter, loss of volatile elements.
melt_residence   Total time spent above the liquidus: long residence means a large, slow
                 pool that sags on thin walls and overhangs.
slow_cooling     Low cooling rate just below the solidus: the sign of heat building
                 up. Coarse dendrites and more Laves phase in IN718, coarse alpha
                 colonies in Ti-6Al-4V, and a bead that flattens and widens.
time_critical    Time above a solid-state temperature of concern since the last
                 melting (beta transus for Ti-6Al-4V: beta grain growth;
                 liquation range for IN718: grain-boundary liquation).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

INDICATORS = ("lack_of_fusion", "vaporisation", "melt_residence", "slow_cooling", "time_critical")


@dataclass
class DefectCriteria:
    """(ok, bad) pairs: risk is 0 at ok and 1 at bad, linear in between."""
    fusion_deficit: tuple = (0.0, 0.15)         # (T_solidus - reheat peak) / T_solidus
    vaporisation: tuple = (0.85, 1.0)           # peak temperature / T_boil
    melt_residence: tuple = (8.0, 20.0)         # s
    slow_cooling: tuple = (100.0, 40.0)         # K/s over the window below the solidus (ok above, bad below)
    time_critical: tuple = (30.0, 120.0)        # s
    T_critical: float | None = None             # K, passed to the thermal model
    weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)  # order of INDICATORS
    occupancy_min: float = 0.5
    fusion_at: str = "interface"                # where the reheat is judged for lack of fusion:
    #   "interface" (0.13): on the face shared with the later neighbour, interpolated between this voxel's reheat
    #   peak and the neighbour's peak, which is where fusion happens and does not depend on the voxel size;
    #   "centre" (before 0.13): at the voxel centre, half a voxel below the face. On 2 mm voxels that flagged the
    #   centre column of every steel wall (16-34 %), against 2 % on 1 mm voxels (PIONEER M1_30)
    note: str = ""


def criteria_for(material_name: str) -> DefectCriteria:
    n = material_name.lower()
    if "ti" in n and "6" in n:
        return DefectCriteria(time_critical=(30.0, 120.0), T_critical=1268.0,
                              note="T_critical is the beta transus: time above it grows the prior-beta grains.")
    if "718" in n or "inconel" in n:
        return DefectCriteria(time_critical=(5.0, 25.0), T_critical=1433.0,
                              note="T_critical is the onset of grain-boundary liquation (Laves/NbC eutectics): "
                                   "time between it and the solidus is where liquation cracks open.")
    if "70s" in n or "steel" in n and "316" not in n:
        return DefectCriteria(time_critical=(20.0, 90.0), T_critical=1373.0,
                              note="T_critical is 1100 C: time above it coarsens the austenite grains, and with them "
                                   "the ferrite that forms on cooling.")
    if "316" in n:
        return DefectCriteria(note="T_critical is the default, 0.67 of the solidus (about 840 C). The stainless-specific "
                                   "risks, hot cracking and sensitisation between 450 and 850 C, are not separate indicators.")
    if n.startswith("al"):
        return DefectCriteria(note="T_critical is the default, 0.67 of the solidus (about 295 C). Hydrogen porosity, the "
                                   "main defect in aluminium, is not a thermal-history effect and is not captured here; "
                                   "the vaporisation indicator does bear on magnesium loss.")
    return DefectCriteria()


def _ramp(x, ok, bad):
    return np.clip((x - ok) / (bad - ok), 0.0, 1.0)


@dataclass
class DefectReport:
    risk: dict            # indicator -> 0..1 map, NaN outside the part
    fraction: dict        # indicator -> share of the part's voxels with risk > 0.5
    mean: dict            # indicator -> mean risk
    score: float | None   # weighted sum of the fractions, lower is better
    criteria: DefectCriteria

    def table(self):
        return {k: dict(fraction=self.fraction[k], mean=self.mean[k]) for k in INDICATORS}


def _resolved(fields):
    """Require four cells across a track or adjoining tracks in the same layer."""
    born = fields["born"]
    if "bead_width" not in fields or fields["bead_width"] >= 4 * fields["d"][0]:
        return born
    normal = fields["bead_direction"][born][:, ::-1] * [-1., 1.]
    indices = np.array(np.nonzero(born))
    span = np.ones(normal.shape[0], dtype=int)
    for sign in (-1, 1):
        contiguous = np.ones_like(span, dtype=bool)
        for j in range(1, 4):
            xy = indices[:2] + np.rint(sign * j * normal.T).astype(int)
            valid = ((xy >= 0) & (xy < np.array(born.shape[:2])[:, None])).all(axis=0)
            xy[:, ~valid] = 0
            contiguous &= valid & born[xy[0], xy[1], indices[2]]
            span += contiguous
    result = np.zeros_like(born)
    result[born] = (span >= 4) & np.any(normal != 0., axis=1)
    return result


def assess(fields: dict, criteria: DefectCriteria | None = None, same_bead_gap: float = 5.0,
           include_surface: bool = False, map_criteria=None) -> DefectReport:
    """Turn ``ThermalModel.fields()`` into risk maps and a score."""
    c = criteria or DefectCriteria()
    born = fields["born"]
    if not 0 <= c.occupancy_min <= 1:
        raise ValueError("occupancy_min must be in [0,1]")
    eligible = _resolved(fields)
    if "phi" in fields:
        eligible = eligible & (fields["phi"] >= c.occupancy_min)
    ta = np.where(eligible, fields["t_act"], np.inf)
    Ts, Tb = float(fields["T_solidus"]), float(fields["T_boil"])
    # welded onto: a neighbour above or beside that arrived later than the same bead would
    if c.fusion_at not in ("interface", "centre"):
        raise ValueError("fusion_at must be 'interface' or 'centre'")
    re = fields["reheat_peak"]
    later = np.zeros(born.shape, dtype=bool)
    pad = np.pad(ta, 1, constant_values=-np.inf)
    ppad = np.pad(np.asarray(fields["peak_temperature"], dtype=float), 1, constant_values=-np.inf)
    face = np.full(born.shape, -np.inf)          # hottest face shared with a later neighbour
    nx, ny, nz = born.shape
    for dx, dy, dz in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        nb = pad[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny, 1 + dz:1 + dz + nz]
        is_later = np.isfinite(nb) & (nb > ta + same_bead_gap)
        later |= is_later
        if c.fusion_at == "interface":
            pk = ppad[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny, 1 + dz:1 + dz + nz]
            face = np.where(is_later, np.maximum(face, 0.5 * (re + pk)), face)
    if not include_surface:
        bp = np.pad(born, 1)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            later &= bp[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny, 1:1 + nz]
    T_fus = np.where(later, np.maximum(re, face), re) if c.fusion_at == "interface" else re
    deficit = np.where(re < 0, 0.0, (Ts - T_fus) / Ts)       # never cooled before being covered: still fused
    risk = {
        "lack_of_fusion": np.where(later, _ramp(deficit, *c.fusion_deficit), 0.0),
        "vaporisation": _ramp(fields["peak_temperature"] / Tb, *c.vaporisation),
        "melt_residence": _ramp(fields["time_liquid"], *c.melt_residence),
        "slow_cooling": np.where(np.isnan(fields["cooling_rate"]), 0.0, _ramp(fields["cooling_rate"], *c.slow_cooling)),
        "time_critical": _ramp(fields["time_above_critical"], *c.time_critical),
    }
    if "time_at_cap" in fields:
        mc = map_criteria or DefectMapCriteria()
        sustained = _ramp(fields["time_at_cap"], *mc.cap_duration)
        loss = _ramp(fields["evaporation_fraction"], *mc.evaporation_fraction)
        risk["vaporisation"] = np.where(fields["cap_steps"] > 1, np.minimum(sustained, loss), 0.)
    frac, mean = {}, {}
    for k in INDICATORS:
        mask = eligible if k == "lack_of_fusion" else born
        r = np.where(mask, np.nan_to_num(risk[k]), np.nan)
        risk[k] = r
        frac[k] = float((r[mask] > 0.5).mean()) if mask.any() else None
        mean[k] = float(r[mask].mean()) if mask.any() else None
    score = (float(sum(w * frac[k] for w, k in zip(c.weights, INDICATORS)))
             if None not in frac.values() else None)
    return DefectReport(risk, frac, mean, score, c)


# ------------------------------------------------------------------ sections
def section_axial(arr, fields, angle=0.0, n=None):
    """Cut through the axis (x = y = 0 of the part) at `angle`. Returns (r, z, values[nr, nz])."""
    x, y, z = fields["x"], fields["y"], fields["z"]
    d = fields["d"]
    rmax = min(abs(x[0]), abs(x[-1]), abs(y[0]), abs(y[-1]))
    n = n or int(2 * rmax / d[0])
    r = np.linspace(-rmax, rmax, n)
    i = np.clip(np.round((r * np.cos(angle) - x[0]) / d[0]).astype(int), 0, len(x) - 1)
    j = np.clip(np.round((r * np.sin(angle) - y[0]) / d[1]).astype(int), 0, len(y) - 1)
    return r, z, arr[i, j, :]


def plot_maps(fields, maps: dict, path=None, heights=(0.25, 0.6), angle=0.0, title=None, cmaps=None, limits=None):
    """One row per map: an axial section and horizontal sections at the given fractions of the height."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, y, z = fields["x"], fields["y"], fields["z"]
    born = fields["born"]
    names = list(maps)
    nc = 1 + len(heights)
    fig, axs = plt.subplots(len(names), nc, figsize=(3.6 * nc + 2.4, 2.3 * len(names) + 0.5), squeeze=False,
                            gridspec_kw=dict(width_ratios=[2.6] + [1] * len(heights)), constrained_layout=True)
    for a, name in enumerate(names):
        arr = np.where(born, maps[name], np.nan)
        lo, hi = (limits or {}).get(name, (np.nanpercentile(arr, 1), np.nanpercentile(arr, 99)))
        cm = (cmaps or {}).get(name, "inferno")
        r, zz, sec = section_axial(arr, fields, angle)
        ax = axs[a, 0]
        im = ax.imshow(sec.T, origin="lower", aspect="equal", cmap=cm, vmin=lo, vmax=hi,
                       extent=[r[0] * 1e3, r[-1] * 1e3, 0, (z[-1] + 0.5 * fields["d"][2]) * 1e3])
        ax.set_ylabel("z (mm)", fontsize=8)
        ax.set_title(f"{name.replace('_', ' ')}: section through the axis", fontsize=9, loc="left")
        for b, hf in enumerate(heights):
            k = int(np.clip(round(hf * len(z)), 0, len(z) - 1))
            ax2 = axs[a, 1 + b]
            ax2.imshow(arr[:, :, k].T, origin="lower", aspect="equal", cmap=cm, vmin=lo, vmax=hi,
                       extent=[x[0] * 1e3, x[-1] * 1e3, y[0] * 1e3, y[-1] * 1e3])
            ax2.set_title(f"section at z = {z[k] * 1e3:.0f} mm", fontsize=9, loc="left")
            ax2.set_xticks([]); ax2.set_yticks([])
            ax.axhline(z[k] * 1e3, color="w", lw=0.5, ls=":")
        fig.colorbar(im, ax=axs[a, :].tolist(), fraction=0.02, pad=0.01)
        for ax_ in axs[a]:
            ax_.tick_params(labelsize=7)
            ax_.set_facecolor("#20262e")
    if title:
        fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig


def history_maps(fields):
    """The thermal-history maps in display units, ready for ``plot_maps``."""
    return {
        "peak temperature (°C)": fields["peak_temperature"] - 273.15,
        "time liquid (s)": fields["time_liquid"],
        f"time above {fields['T_critical'] - 273.15:.0f} °C since last melt (s)": fields["time_above_critical"],
        "solidification cooling rate (K/s)": fields["cooling_rate"],
        "highest reheat after first cooling (°C)": np.where(fields["reheat_peak"] > 0, fields["reheat_peak"] - 273.15, np.nan),
    }


# ------------------------------------------------------------------ defect map
@dataclass
class DefectMapCriteria:
    """What counts as a possible defect on the map. Screening thresholds, not calibrated."""
    cap_duration: tuple = (0.02, 0.2)          # seconds, uncalibrated
    evaporation_fraction: tuple = (0.02, 0.2)  # local loss / positive heating
    lack_of_fusion_risk: float = 0.5        # lack-of-fusion risk at or above which a voxel is marked
    porosity_risk: float = 0.5              # porosity risk at or above which a voxel is marked
    gas_entrapment: tuple | None = None     # K/s just below the solidus: (no risk, full risk), e.g. (800, 2500): metal
    #   that freezes this fast gives dissolved or shielding gas little time to leave. Off by default since 0.13:
    #   on six PIONEER steel walls it flagged 2-26 % of the wall, rising with dwell, while the radiographs showed
    #   a few pores and rejected the 0 s and 240 s walls. Shielding and gas pick-up are not in the thermal history
    plate_fusion_deficit: tuple = (0.0, 0.15)  # (T_solidus - peak of the plate surface) / T_solidus under the first layer
    plate_fusion_at: str = "interface"      # where fusion to the plate is judged, as DefectCriteria.fusion_at does for beads:
    #   "interface" (0.15): on the face the plate shares with the first-layer metal, halfway between the plate cell's
    #   reheat peak and the peak of the metal laid on it; "centre" (before 0.15): at the centre of the plate's top cell,
    #   half a voxel below the surface. On a 6-layer steel disc (0.7 mm cells) "centre" flagged ~49 % of the first
    #   layer as not fused to the plate and "interface" ~6 %; a plate that really stays cold is flagged by both
    min_region_voxels: int = 1              # smaller connected regions are dropped


@dataclass
class DefectMap:
    """Possible lack of fusion and porosity inside a part, voxel by voxel and as connected regions.

    kind      int array on the part's voxels: 0 sound, 1 possible lack of fusion, 2 possible porosity, 3 both; -1 outside
    lof, porosity   the two risks, 0..1, NaN outside the part
    regions   list of dicts, largest first: id, type, cause, voxels, volume_mm3, equivalent_diameter_mm,
              centroid_mm, extent_mm, layers [first, last], max_risk
    """
    kind: np.ndarray
    lof: np.ndarray
    porosity: np.ndarray
    regions: list
    fields: dict
    criteria: DefectMapCriteria
    report: DefectReport

    def summary(self):
        born = self.fields["born"]
        n = max(int(born.sum()), 1)
        vox = float(np.prod(self.fields["d"]) * 1e9)
        out = {}
        for name, codes in (("lack_of_fusion", (1, 3)), ("porosity", (2, 3))):
            reg = [r for r in self.regions if r["type"] == name]
            cnt = int(np.isin(self.kind, codes).sum())
            denom = int(np.isfinite(self.lof).sum()) if name == "lack_of_fusion" else n
            if not denom:
                out[name] = dict(voxels=None, fraction=None, volume_mm3=None, regions=None,
                                 largest_region_mm3=None, status="not resolved",
                                 required_voxel_mm=250 * float(self.fields.get("bead_width", 0)))
                continue
            out[name] = dict(voxels=cnt, evaluated_voxels=denom, fraction=cnt / denom, volume_mm3=cnt * vox, regions=len(reg),
                             largest_region_mm3=max((r["volume_mm3"] for r in reg), default=0.0))
        out["part_voxels"] = int(born.sum())
        if "bead_width" in self.fields:
            unresolved = int((born & ~_resolved(self.fields)).sum())
            if unresolved:
                out["lack_of_fusion"].update(unresolved_voxels=unresolved,
                    required_voxel_mm=250 * float(self.fields["bead_width"]),
                    status="not resolved" if unresolved == born.sum() else "partly resolved")
        out["voxel_mm"] = [float(v * 1e3) for v in self.fields["d"]]
        out["note"] = ("Screening map from the simulated thermal history. The thresholds are not calibrated against "
                       "sectioned or scanned builds; hydrogen porosity in aluminium is not a thermal-history effect "
                       "and is not on the map.")
        return out

    def regions_csv(self, path):
        cols = ["id", "type", "cause", "voxels", "volume_mm3", "equivalent_diameter_mm", "x_mm", "y_mm", "z_mm",
                "first_layer", "last_layer", "max_risk"]
        lines = [",".join(cols)]
        for r in self.regions:
            c = r["centroid_mm"]
            lines.append(",".join(str(v) for v in [r["id"], r["type"], r["cause"], r["voxels"], f"{r['volume_mm3']:.2f}",
                                                    f"{r['equivalent_diameter_mm']:.2f}", f"{c[0]:.2f}", f"{c[1]:.2f}", f"{c[2]:.2f}",
                                                    r["layers"][0], r["layers"][1], f"{r['max_risk']:.2f}"]))
        with open(path, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        return path

    def to_vtk(self, path):
        from .io_vtk import write_vti_legacy
        f = self.fields
        origin = (f["x"][0] - 0.5 * f["d"][0], f["y"][0] - 0.5 * f["d"][1], f["z"][0] - 0.5 * f["d"][2])
        return write_vti_legacy(path, origin, f["d"], {
            "defect_kind": self.kind.astype(np.float32),
            "fusion_evaluated": np.isfinite(self.lof).astype(np.float32),
            "lack_of_fusion_risk": np.nan_to_num(self.lof).astype(np.float32),
            "porosity_risk": np.nan_to_num(self.porosity).astype(np.float32), "part": f["born"].astype(np.float32)})

    def plot(self, path=None, title=None):
        """Three cuts through the worst places (or the middle of a sound part) and the list of the largest regions."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from matplotlib.patches import Patch
        f = self.fields
        x, y, z = f["x"] * 1e3, f["y"] * 1e3, f["z"] * 1e3
        flagged = self.kind > 0
        if flagged.any():
            i0 = int(np.argmax(flagged.sum(axis=(1, 2)))); j0 = int(np.argmax(flagged.sum(axis=(0, 2)))); k0 = int(np.argmax(flagged.sum(axis=(0, 1))))
        else:
            i0, j0, k0 = (s // 2 for s in self.kind.shape)
        cmap = ListedColormap(["#FFFFFF", "#D9DCE1", "#F2681F", "#1F6FF2", "#7A2FB5"])
        norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
        fig, ax = plt.subplots(1, 4, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1, 0.95]), constrained_layout=True)
        cuts = ((self.kind[:, j0, :].T, x, z, "x (mm)", "z (mm)", f"vertical cut at y = {y[j0]:.0f} mm"),
                (self.kind[i0, :, :].T, y, z, "y (mm)", "z (mm)", f"vertical cut at x = {x[i0]:.0f} mm"),
                (self.kind[:, :, k0].T, x, y, "x (mm)", "y (mm)", f"layer cut at z = {z[k0]:.1f} mm"))
        for a, (img, u, v, lu, lv, t) in zip(ax, cuts):
            du, dv = (u[1] - u[0]) if len(u) > 1 else 1.0, (v[1] - v[0]) if len(v) > 1 else 1.0
            a.imshow(img, origin="lower", cmap=cmap, norm=norm, interpolation="nearest", aspect="equal",
                     extent=(u[0] - du / 2, u[-1] + du / 2, v[0] - dv / 2, v[-1] + dv / 2))
            a.set_xlabel(lu); a.set_ylabel(lv); a.set_title(t, fontsize=9)
        s = self.summary()
        a = ax[3]; a.axis("off")
        a.legend(handles=[Patch(fc="#D9DCE1", ec="0.5", label="no indication"), Patch(fc="#F2681F", label="possible lack of fusion"),
                          Patch(fc="#1F6FF2", label="possible porosity"), Patch(fc="#7A2FB5", label="both")],
                 loc="upper left", fontsize=8, frameon=False)
        lof = s["lack_of_fusion"]
        lof_label = (f"lack of fusion: {100*lof['fraction']:.2f} % of evaluated cells"
                     if lof["fraction"] is not None else
                     f"lack of fusion: not resolved (need {lof['required_voxel_mm']:.2f} mm)")
        txt = [lof_label,
               f"porosity: {100*s['porosity']['fraction']:.2f} % of the part, {s['porosity']['regions']} regions", "", "largest regions:"]
        for r in self.regions[:6]:
            c = r["centroid_mm"]
            txt.append(f" {r['id']}: {r['type'].replace('_', ' ')}, {r['volume_mm3']:.0f} mm3 at ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f})")
        if not self.regions:
            txt.append(" none")
        txt += ["", "screening map, thresholds not calibrated"]
        a.text(0.0, 0.62, "\n".join(txt), fontsize=7.5, va="top", transform=a.transAxes)
        fig.suptitle(title or "Possible lack of fusion and porosity", fontsize=11)
        if path is not None:
            fig.savefig(path, dpi=160)
        plt.close(fig)
        return path


def defect_map(fields: dict, criteria: DefectCriteria | None = None, map_criteria: DefectMapCriteria | None = None) -> DefectMap:
    """Map of possible lack of fusion and porosity from ``ThermalModel.fields()``.

    Lack of fusion: metal inside the part that a later bead was laid on or beside without taking it
    back to its solidus at the shared face (the lack_of_fusion indicator of ``assess``), and first-layer
    metal on plate that never reached its solidus. Porosity: metal that came close to boiling
    (vaporisation) and, if ``map_criteria.gas_entrapment`` is set, metal that froze so fast that gas had
    little time to leave. Marked voxels are joined
    into regions with a position and a size. This is a screening map: the thresholds are starting
    points and have not been calibrated against sectioned or scanned builds.
    """
    from scipy import ndimage
    mc = map_criteria or DefectMapCriteria()
    rep = assess(fields, criteria, map_criteria=mc)
    born = fields["born"]
    Ts = float(fields["T_solidus"])
    lof_bead = np.nan_to_num(rep.risk["lack_of_fusion"])
    lof_plate = np.zeros(born.shape)
    if mc.plate_fusion_at not in ("interface", "centre"):
        raise ValueError("plate_fusion_at must be 'interface' or 'centre'")
    if "plate_reheat_peak" in fields and born.shape[2]:
        plate = np.asarray(fields["plate_reheat_peak"], dtype=float)
        if mc.plate_fusion_at == "interface":
            first = np.nan_to_num(np.asarray(fields["peak_temperature"], dtype=float)[:, :, 0], nan=-np.inf)
            plate = np.maximum(plate, 0.5 * (plate + first))
        deficit = (Ts - plate) / Ts
        lof_plate[:, :, 0] = np.where(born[:, :, 0], _ramp(deficit, *mc.plate_fusion_deficit), 0.0)
    vap = np.nan_to_num(rep.risk["vaporisation"])
    rate = fields["cooling_rate"]
    gas = (np.zeros(born.shape) if mc.gas_entrapment is None
           else np.where(np.isnan(rate), 0.0, _ramp(rate, *mc.gas_entrapment)))
    # Plate fusion retains its separate face test, independent of occupancy.
    valid = np.isfinite(rep.risk["lack_of_fusion"])
    if "plate_reheat_peak" in fields and born.shape[2]:
        valid[:, :, 0] = _resolved(fields)[:, :, 0]
    lof = np.where(valid, np.maximum(lof_bead, lof_plate), np.nan)
    por = np.maximum(vap, gas)
    is_lof = born & (lof >= mc.lack_of_fusion_risk)
    is_por = born & (por >= mc.porosity_risk)
    kind = np.where(born, is_lof.astype(int) + 2 * is_por.astype(int), -1)
    x, y, z, d = fields["x"], fields["y"], fields["z"], fields["d"]
    vox = float(np.prod(d) * 1e9)
    regions = []
    for name, mask, risk, causes in (("lack_of_fusion", is_lof, lof, (("not fused to the plate", lof_plate), ("not remelted by the next bead", lof_bead))),
                                     ("porosity", is_por, por, (("vaporisation", vap), ("gas entrapment", gas)))):
        lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
        for q in range(1, n + 1):
            m = lab == q
            cnt = int(m.sum())
            if cnt < mc.min_region_voxels:
                kind[m & (kind > 0)] -= 1 if name == "lack_of_fusion" else 2
                continue
            I, J, K = np.nonzero(m)
            cause = max(causes, key=lambda c: float(c[1][m].sum()))[0]
            vol = cnt * vox
            regions.append(dict(type=name, cause=cause, voxels=cnt, volume_mm3=vol,
                                equivalent_diameter_mm=float((6 * vol / np.pi) ** (1 / 3)),
                                centroid_mm=[float(x[I].mean() * 1e3), float(y[J].mean() * 1e3), float(z[K].mean() * 1e3)],
                                extent_mm=[float((np.ptp(I) + 1) * d[0] * 1e3), float((np.ptp(J) + 1) * d[1] * 1e3), float((np.ptp(K) + 1) * d[2] * 1e3)],
                                layers=[int(fields["layer"][m].min()), int(fields["layer"][m].max())], max_risk=float(risk[m].max())))
    regions.sort(key=lambda r: -r["voxels"])
    for n, r in enumerate(regions, 1):
        r["id"] = n
    return DefectMap(kind, np.where(born, lof, np.nan), np.where(born, por, np.nan), regions, fields, mc, rep)
