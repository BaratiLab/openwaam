"""Rebuild reference and demonstration tables using the archived study inputs."""

import csv
import json
import sys

from paths import DATA, REPO, TABLES

sys.path.insert(0, str(REPO))
from openwaam.defects import INDICATORS, criteria_for
from openwaam.materials import MATERIALS

archive = DATA / "historical"
defaults = json.loads((archive / "defaults.json").read_text())
demo = json.loads((archive / "demonstrations.json").read_text())


def w(name, s):
    (TABLES / name).write_text(s, encoding="utf-8")


esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")
pct = lambda v: f"{100 * v:.1f}"
# ---- materials
names = ["ER70S-6", "316L", "IN718", "Ti-6Al-4V", "Al-5356"]
rows = [
    ("Density (kg\\,m$^{-3}$)", "rho", "{:.0f}"),
    ("Specific heat, solid (J\\,kg$^{-1}$K$^{-1}$)", "cp_solid", "{:.0f}"),
    ("Specific heat, liquid", "cp_liquid", "{:.0f}"),
    ("Conductivity, solid (W\\,m$^{-1}$K$^{-1}$)", "k_solid", "{:.0f}"),
    ("Conductivity, liquid", "k_liquid", "{:.0f}"),
    ("Solidus (K)", "T_solidus", "{:.0f}"),
    ("Liquidus (K)", "T_liquidus", "{:.0f}"),
    ("Latent heat of fusion (kJ\\,kg$^{-1}$)", "latent_fusion", "{:.0f}", 1e-3),
    ("Viscosity (mPa\\,s)", "viscosity", "{:.1f}", 1e3),
    ("Surface tension (N\\,m$^{-1}$)", "surface_tension", "{:.2f}"),
    ("$\\mathrm{d}\\sigma/\\mathrm{d}T$ ($10^{-4}$ N\\,m$^{-1}$K$^{-1}$)", "dsigma_dT", "{:.1f}", 1e4),
    ("Boiling point (K)", "T_boil", "{:.0f}"),
    ("Emissivity", "emissivity", "{:.2f}"),
    ("Young's modulus (GPa)", "youngs", "{:.0f}", 1e-9),
    ("Poisson's ratio", "poisson", "{:.2f}"),
    ("Yield stress (MPa)", "yield_stress", "{:.0f}", 1e-6),
]
s = "\\begin{tabular}{l" + "r" * len(names) + "}\n\\toprule\n & " + " & ".join(names) + " \\\\\n\\midrule\n"
for r in rows:
    f = r[3] if len(r) > 3 else 1.0
    s += r[0] + " & " + " & ".join(r[2].format(getattr(MATERIALS[n], r[1]) * f) for n in names) + " \\\\\n"
melt = {
    n: MATERIALS[n].rho
    * (MATERIALS[n].cp_solid * (MATERIALS[n].T_liquidus - 300) + MATERIALS[n].latent_fusion)
    / 1e9
    for n in names
}
s += (
    "\\midrule\nEnergy to melt from 300 K (GJ\\,m$^{-3}$) & "
    + " & ".join(f"{melt[n]:.1f}" for n in names)
    + " \\\\\n\\bottomrule\n\\end{tabular}\n"
)
w("materials.tex", s)
# ---- defect criteria
s = "\\begin{tabular}{lrrrrrr}\n\\toprule\nAlloy & $T_\\mathrm{crit}$ (K) & Fusion deficit & $T_\\mathrm{peak}/T_\\mathrm{boil}$ & Melt residence (s) & Cooling rate (K\\,s$^{-1}$) & Time above $T_\\mathrm{crit}$ (s) \\\\\n\\midrule\n"
for n in names:
    c = criteria_for(n)
    tc = c.T_critical if c.T_critical else 0.67 * MATERIALS[n].T_solidus
    pr = lambda t: f"{t[0]:g}--{t[1]:g}"
    s += f"{n} & {tc:.0f}{'' if c.T_critical else '$^a$'} & {pr(c.fusion_deficit)} & {pr(c.vaporisation)} & {pr(c.melt_residence)} & {pr(c.slow_cooling)} & {pr(c.time_critical)} \\\\\n"
w("criteria.tex", s + "\\bottomrule\n\\end{tabular}\n")
# Column definitions of the original LaTeX tables.
formats = {
    "drive": ("lp{9cm}", "Parameter & Default"),
    "generic": (
        "p{4.6cm}p{3.2cm}rrrrrr",
        "Input & Route & IoU & Volume & Layers & Bead (m) & Covered (\\%) & Overhang (\\%)",
    ),
    "four_recon": (
        "lp{4.4cm}rrrrrr",
        "Part & Route & IoU & Volume & Overhang (\\%) & Layers & Bead (m) & Wire/solid",
    ),
    "four_builds": (
        "llrrrrrrrrr",
        "Part & Alloy & Power & Score & LOF & Vap. & Melt res. & Slow & Crit. & Build (h) & Wait (h)",
    ),
    "bracket": (
        "lrrrrrrrr",
        "Settings & Score & LOF & Vap. & Melt res. & Slow & Crit. & Build (h) & Energy (kWh)",
    ),
    "cost": (
        "llrrrrrrr",
        "Part & Alloy & Wire (kg) & Build (h) & Wire (\\pounds) & Machine and operator (\\pounds) & Other (\\pounds) & Total (\\pounds) & \\pounds/kg",
    ),
    "impeller_3mm": (
        "llrrrrrrrr",
        "Alloy & Settings & Score & LOF & Vap. & Melt res. & Slow & Crit. & Build (h) & Energy (kWh)",
    ),
    "sweep": (
        "llrrrrrrrrrr",
        "Alloy & Power (plate / walls) & Score & LOF & Vap. & Melt res. & Slow & Crit. & $T_\\mathrm{peak}/T_\\mathrm{liq}$ & Cooling (K\\,s$^{-1}$) & LOF, plate & Vap., walls",
    ),
    "tuning_log": (
        "lrrrrrrrrr",
        "Alloy & Hub & Blade & $T_\\mathrm{ip}$ (K) & Score & LOF & Vap. & Slow & Build (h) & Energy (kWh)",
    ),
    "process": ("lll", "Parameter & Default & Unit"),
}


def row(values):
    return " & ".join(map(str, values)) + " \\\\\n"


def table(name, rows, layout=None, group=False):
    columns, header = formats[layout or name]
    lines = [r"\begin{tabular}{" + columns + "}\n\\toprule\n", row([header]), "\\midrule\n"]
    last = None
    for values in rows:
        if group and last is not None and last != values[0]:
            lines.append("\\midrule\n")
        lines.append(row(values))
        last = values[0]
    w(name + ".tex", "".join(lines) + "\\bottomrule\n\\end{tabular}\n")


def archived_rows(name):
    with (archive / (name + ".csv")).open(newline="") as src:
        yield from csv.DictReader(src)


def value(x):
    if isinstance(x, list):
        return ", ".join(f"{n:g}" for n in x)
    if isinstance(x, float):
        return f"{x:g}"
    if x == {}:
        return r"\{\} (empty dictionary)"
    return esc(x)


def config(cls):
    return [(r"\texttt{" + esc(k) + "}", value(v)) for k, v in defaults[cls].items()]


for name, cls in [("drive", "DriveModel"), ("coupling", "CouplingConfig"), ("thermalcfg", "ThermalConfig")]:
    table(name, config(cls), "drive")

w(
    "meltpoolcfg.tex",
    r"""\begin{longtable}{ll}
\caption{Defaults of \texttt{MeltPoolConfig}.}\label{tab:mpcfg}\\
\toprule
Parameter & Default \\
\midrule
\endfirsthead
\toprule
Parameter & Default \\
\midrule
\endhead
"""
    + "".join(map(row, config("MeltPoolConfig")))
    + "\\bottomrule\n\\end{longtable}\n",
)

p = defaults["Process"]
units = {
    "current": "A",
    "voltage": "V",
    "wire_feed_speed": r"m\,s$^{-1}$",
    "wire_diameter": "m",
    "travel_speed": r"m\,s$^{-1}$",
    "melting_a": r"m\,s$^{-1}$\,A$^{-1}$",
    "melting_b": r"s$^{-1}$\,A$^{-2}$",
}
desc = {
    "wire_feed_speed": r"{:.4f} ({:.1f}~m\,min$^{{-1}}$)".format(
        p["wire_feed_speed"], p["wire_feed_speed"] * 60
    ),
    "wire_diameter": "{:g} ({:g}~mm)".format(p["wire_diameter"], p["wire_diameter"] * 1000),
    "travel_speed": r"{:g} ({:g}~mm\,s$^{{-1}}$)".format(p["travel_speed"], p["travel_speed"] * 1000),
    "melting_a": "not set: steel reference scaled to the wire diameter",
    "melting_b": "not set: steel reference",
}
table(
    "process", [(r"\texttt{" + esc(k) + "}", desc.get(k, value(v)), units.get(k, "--")) for k, v in p.items()]
)


def fractions(d):
    return [pct(d[k]) for k in INDICATORS]


times = r"$\times$"
rows = []
for r in demo["generic"]:
    route = "revolve" if "revolved" in r["source"] else ("hull" if "hull" in r["source"] else "extrude")
    iou, volume = (f"{r['iou']:.2f}", times + f"{r['volume_ratio']:.2f}") if "iou" in r else ("--", "--")
    rows.append(
        [
            esc(r["case"]),
            route,
            iou,
            volume,
            r["layers"],
            round(r["bead_m"]),
            pct(r["covered"]),
            round(100 * r["unsupported"]),
        ]
    )
table("generic", rows)

parts = {"nozzle": "Bell nozzle", "hook": "Crane hook", "rib": "Stiffened rib", "elbow": "Flanged elbow"}
rows = []
for key, label in parts.items():
    r = demo["four_recon"][key]
    rows.append(
        [
            label,
            esc(r["route"]),
            f"{r['iou']:.2f}",
            times + f"{r['volume_ratio']:.2f}",
            pct(r["unsupported"]),
            r["layers"],
            round(r["bead_m"]),
            f"{r['wire_over_solid']:.2f}",
        ]
    )
table("four_recon", rows)
rows = []
for tag, alloy, power in [
    ("nozzle", "IN718", 1),
    ("nozzle_p70", "IN718", 0.7),
    ("hook", "ER70S-6", 1),
    ("hook_p130", "ER70S-6", 1.3),
    ("rib", "Ti-6Al-4V", 1),
]:
    b = demo["four"][tag]
    rows.append(
        [
            parts[tag.split("_")[0]],
            alloy,
            times + str(power),
            f"{b['score']:.2f}",
            *fractions(b["fraction"]),
            f"{b['build_h']:.2f}",
            f"{b['wait_h']:.2f}",
        ]
    )
table("four_builds", rows)

rows = []
for tag, lab in [("base", "start"), ("tuned", r"rings $\times$0.8, single beads $\times$0.7")]:
    b = demo["bracket"][tag]
    rows.append(
        [lab, f"{b['score']:.2f}", *fractions(b["fraction"]), f"{b['build_h']:.2f}", f"{b['kwh']:.1f}"]
    )
table("bracket", rows)

rows = []
for tag, r in demo["sweep"].items():
    alloy, plate, wall = tag.split("|")
    rows.append(
        [
            alloy,
            times + plate + " / " + times + wall,
            f"{r['score']:.2f}",
            *fractions(r["fr"]),
            f"{r['pk']:.2f}",
            r["cooling_K_s"],
            pct(r["base_lof"]),
            pct(r["wall_vap"]),
        ]
    )
table("sweep", rows, group=True)

# These historical inputs retain the precision of the tabulated results.
rows = []
for r in archived_rows("tuning_log"):
    if r.pop("selected") == "1":
        r["score"] += r"$^*$"
    rows.append(list(r.values()))
table("tuning_log", rows, group=True)

rows = []
for r in archived_rows("impeller_3mm"):
    alloy = r.pop("alloy")
    hub, blade = r.pop("hub"), r.pop("blade")
    setting = "start" if hub == blade == "1" else f"hub {times}{hub}, blade {times}{blade}"
    rows.append([alloy, setting, *r.values()])
table("impeller_3mm", rows)

rows = []
sections = {"Rib": "four", "Rib panel": "sweep"}
for r in archived_rows("cost"):
    case = r.pop("case")
    if case in sections:
        case += r" (Section~\ref{sec:demo-" + sections[case] + "})"
    rows.append([case, *r.values()])
table("cost", rows)
