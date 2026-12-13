"""Check the selection rules and export the main comparisons as machine-readable metrics."""

import csv
import json
from statistics import mean

from paths import DATA, OUTPUT, campaign_rows

with (DATA / "posthoc/results.csv").open(newline="", encoding="utf-8") as src:
    results = {(r["Case"], r["Metric"]): r for r in csv.DictReader(src)}

trials = ("1", "2", "3")
walls = [f"M1_{s}" for s in (0, 30, 60, 90, 120, 240)]
beads = [f"Bead {i}" for i in (1, 2, 3)]


def choose(case, metric, loss):
    selected = min(trials, key=loss)
    if selected != results[case, metric]["Selected"]:
        raise ValueError(f"Selection mismatch for {case} {metric}")
    return selected


def error(row, trial):
    return abs(float(row[trial]) - float(row["Reference"]))


def mae(cases, metric):
    rows = [results[c, metric] for c in cases]
    return round(mean(error(r, r["Selected"]) for r in rows), 3)


def thermal_loss(trial):
    return mean(float(results[wall, "V record MAE K"][trial]) for wall in walls)


# Rank by the six wall MAEs. For the reported mean use the full-record
# aggregate checked against the traces in make_selected_figures.py.
# Averaging the two-decimal wall scores again introduces double rounding.
profile = choose("PIONEER", "mean V MAE K", thermal_loss)
for wall in walls:
    for metric in ("V record MAE K", "height mm"):
        if results[wall, metric]["Selected"] != profile:
            raise ValueError(f"Expected the shared thermal profile for {wall}")
for bead in beads:
    dimensions = [results[bead, m + " mm"] for m in ("width", "height")]

    def bead_loss(t, dimensions=dimensions):
        return sum(error(r, t) / float(r["Reference"]) for r in dimensions)

    winner = choose(bead, "width mm", bead_loss)
    if dimensions[1]["Selected"] != winner:
        raise ValueError(f"Inconsistent width and height selections for {bead}")

al = results["Dellarre", "width ratio"]
al_trial = choose("Dellarre", "width ratio", lambda t: error(al, t))
feed = results["CTWD 2.5 m/min", "mean current MAE (A)"]
feed_trial = choose(feed["Case"], feed["Metric"], lambda t: float(feed[t]))
impeller = {}
for alloy in ("IN718", "Ti-6Al-4V", "316L", "ER70S-6", "Al-5356"):
    loss = results[alloy, "loss %"]
    pick = choose(alloy, "loss %", lambda t, loss=loss: float(loss[t]))
    impeller[alloy] = {
        "profile": int(pick),
        "loss_percent": float(loss[pick]),
        "peak_C": float(results[alloy, "peak C"][pick]),
    }

m2 = campaign_rows("pioneer_thermal", "results_m2", "evaluation_m2.csv")
summary = {
    "posthoc": {
        "shared_thermal_profile": int(profile),
        "TC3_mean_wall_MAE_K": float(results["PIONEER", "mean V MAE K"][profile]),
        "M1_height_MAE_mm_excluding_anchor": mae([w for w in walls if w != "M1_60"], "height mm"),
        "bead_width_MAE_mm": mae(beads, "width mm"),
        "bead_height_MAE_mm": mae(beads, "height mm"),
        "aluminum_width_ratio": float(al[al_trial]),
        "low_feed_current_MAE_A": float(feed[feed_trial]),
        "impeller_simulation": impeller,
    },
    "campaign": {
        "M2_strict_MAE_mm": round(
            mean(abs(float(r["avg_layer_height_mm"]) - float(r["h_Tlaw_strict_mm"])) for r in m2), 3
        ),
        "M2_one_point_MAE_mm": round(
            mean(
                abs(float(r["avg_layer_height_mm"]) - float(r["h_Tlaw_1pt_mm"]))
                for r in m2
                if r["wall"] != "M2_60"
            ),
            3,
        ),
    },
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
