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
    score: float          # weighted sum of the fractions, lower is better
    criteria: DefectCriteria

    def table(self):
        return {k: dict(fraction=self.fraction[k], mean=self.mean[k]) for k in INDICATORS}


def assess(fields: dict, criteria: DefectCriteria | None = None, same_bead_gap: float = 5.0,
           include_surface: bool = False) -> DefectReport:
    """Turn ``ThermalModel.fields()`` into risk maps and a score."""
    c = criteria or DefectCriteria()
    born = fields["born"]
    ta = np.where(born, fields["t_act"], np.inf)
    Ts, Tb = float(fields["T_solidus"]), float(fields["T_boil"])
    # welded onto: a neighbour above or beside that arrived later than the same bead would
    later = np.zeros(born.shape, dtype=bool)
    pad = np.pad(ta, 1, constant_values=-np.inf)
    nx, ny, nz = born.shape
    for dx, dy, dz in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        nb = pad[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny, 1 + dz:1 + dz + nz]
        later |= np.isfinite(nb) & (nb > ta + same_bead_gap)
    if not include_surface:
        bp = np.pad(born, 1)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            later &= bp[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny, 1:1 + nz]
    re = fields["reheat_peak"]
    deficit = np.where(re < 0, 0.0, (Ts - re) / Ts)          # never cooled before being covered: still fused
    risk = {
        "lack_of_fusion": np.where(later, _ramp(deficit, *c.fusion_deficit), 0.0),
        "vaporisation": _ramp(fields["peak_temperature"] / Tb, *c.vaporisation),
        "melt_residence": _ramp(fields["time_liquid"], *c.melt_residence),
        "slow_cooling": np.where(np.isnan(fields["cooling_rate"]), 0.0, _ramp(fields["cooling_rate"], *c.slow_cooling)),
        "time_critical": _ramp(fields["time_above_critical"], *c.time_critical),
    }
    n = max(int(born.sum()), 1)
    frac, mean = {}, {}
    for k in INDICATORS:
        r = np.where(born, np.nan_to_num(risk[k]), np.nan)
        risk[k] = r
        frac[k] = float((r[born] > 0.5).sum() / n)
        mean[k] = float(r[born].mean()) if born.any() else 0.0
    score = float(sum(w * frac[k] for w, k in zip(c.weights, INDICATORS)))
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
