"""Figure A (and its arc-burning-current twin for the SI) from results/ of holscher_ctwd.py."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
# categorical slots 1-3 of the reference palette (validated all-pairs), neutral grey for the
# constant-current baseline; line style is a second encoding of model identity
STY = {"revised": dict(color="#257de0", ls="-", lw=2.0, label="revised melting law (v0.8+), anchored"),
       "absolute": dict(color="#00b894", ls="--", lw=2.0, label="revised melting law, no anchoring"),
       "legacy": dict(color="#f47230", ls="-.", lw=2.0, label="legacy line, $-4$ A/mm (v$\\leq$0.7)"),
       "constant": dict(color="#8c8c8c", ls=":", lw=2.0, label="constant current")}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})


def make(obs="I_mean"):
    w = pd.read_csv(os.path.join(R, "windows_and_predictions.csv"))
    M = json.load(open(os.path.join(R, "metrics.json")))
    sens = pd.read_csv(os.path.join(R, "sensitivity_arc_length_constants.csv"))
    w = w[w.valid]
    name = {"I_mean": "full-cycle mean current", "I_arc": "arc-burning current"}[obs]
    fig, ax = plt.subplots(2, 3, figsize=(11.5, 6.6), constrained_layout=True)
    tr, ev, ec = (w[w.run == r] for r in ("trainings_data", "eval_slope", "eval_constant"))
    # (a) current vs CTWD
    A = ax[0, 0]
    A.plot(tr.ctwd, tr[obs], "o", ms=3.5, mfc="none", mec="#b5b5b5", mew=0.8, label="measured, training ramp")
    A.plot(ev.ctwd, ev[obs], "o", ms=4, color=INK, label="measured, held-out ramp (eval_slope)")
    A.errorbar([ec.ctwd.mean()], [ec[obs].mean()], yerr=[[ec[obs].mean() - ec[obs].min()], [ec[obs].max() - ec[obs].mean()]],
               fmt="s", ms=6, color=INK, mfc="white", capsize=3, label="measured, held-out 10 mm run (range)")
    x = np.sort(ev.ctwd.values)
    for k, s in STY.items():
        A.plot(x, ev.sort_values("ctwd")[f"{obs}_{k}"], **{kk: vv for kk, vv in s.items() if kk != "label"})
    A.axvline(15, color="#cccccc", lw=0.8, zorder=0)
    A.set(xlabel="CTWD (mm, prescribed)", ylabel=f"{name} (A)", title="(a) current against CTWD, 3.4 m/min")
    A.legend(fontsize=6.8, loc="lower left")
    # (b) time history, eval_slope
    B = ax[0, 1]
    B.plot(ev.t, ev[obs], "-", color=INK, lw=1.2, label="measured")
    for k, s in STY.items():
        B.plot(ev.t, ev[f"{obs}_{k}"], **s)
    B.set(xlabel="time (s); CTWD rises 5 $\\rightarrow$ 30 mm", ylabel=f"{name} (A)",
          title="(b) held-out ramp, 0.2 s windows")
    B.legend(fontsize=6.8, loc="lower left")
    # (c) time history, eval_constant
    C = ax[0, 2]
    C.plot(ec.t, ec[obs], "-", color=INK, lw=1.2, label="measured")
    for k, s in STY.items():
        C.plot(ec.t, ec[f"{obs}_{k}"], **s)
    C.set(xlabel="time (s)", ylabel=f"{name} (A)", title="(c) held-out constant CTWD = 10 mm")
    # (d) residuals vs CTWD
    D = ax[1, 0]
    for k, s in STY.items():
        D.plot(ev.ctwd, ev[f"{obs}_{k}"] - ev[obs], marker="o", ms=2.5, color=s["color"], ls=s["ls"], lw=0.9, alpha=0.9)
    D.axhline(0, color=INK2, lw=0.8)
    rep = M["repeatability_train_vs_eval_slope"][obs]["MAE"]
    D.axhspan(-rep, rep, color="#f0f0f0", zorder=0)
    D.text(5.3, rep + 1, f"$\\pm$ run-to-run MAE ({rep:.1f} A)", fontsize=7, color=INK2)
    D.set(xlabel="CTWD (mm)", ylabel="predicted $-$ measured (A)", title="(d) residuals, held-out ramp")
    # (e) MAE with 95% block-bootstrap CI
    E = ax[1, 1]
    runs = [("eval_slope", "ramp\n3.4 m/min"), ("eval_constant", "10 mm\n3.4 m/min"), ("eval_lower_wire_feed", "ramp\n2.5 m/min\n(transfer)")]
    ks = list(STY)
    bw = 0.19
    for j, k in enumerate(ks):
        vals = [M["results"][r][obs][k] for r, _ in runs]
        xs = np.arange(len(runs)) + (j - 1.5) * bw
        y = [v["MAE"] for v in vals]
        lo = [v["MAE"] - v["MAE_CI95"][0] for v in vals]; hi = [v["MAE_CI95"][1] - v["MAE"] for v in vals]
        E.bar(xs, y, bw * 0.9, color=STY[k]["color"], edgecolor="white", linewidth=1.0,
              hatch={"-": "", "--": "////", "-.": "....", ":": "xx"}[STY[k]["ls"]], label=STY[k]["label"])
        E.errorbar(xs, y, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    E.axhline(rep, color=INK2, lw=0.8, ls="--")
    E.text(-0.45, rep + 0.6, "run-to-run MAE", fontsize=7, color=INK2, ha="left")
    E.set_xticks(range(len(runs)), [l for _, l in runs])
    E.set(ylabel="MAE (A), 95% block bootstrap", title="(e) error on held-out runs")
    E.grid(axis="x", visible=False)
    # (f) sensitivity to arc length and melting constants
    F = ax[1, 2]
    s = sens[sens.observable == obs]
    greys = {"Richardson 1994": "#257de0", "Quintino & Allum 1984": "#5b5b5b", "Fujimura 1987": "#8c8c8c", "Lesnewich (NISTIR 5037)": "#b5b5b5"}
    mk = {"Richardson 1994": "o", "Quintino & Allum 1984": "s", "Fujimura 1987": "^", "Lesnewich (NISTIR 5037)": "D"}
    for c in greys:
        q = s[s.constants == c]
        F.plot(q.arc_length_mm, q.MAE_revised, "-", marker=mk[c], ms=4, color=greys[c], lw=1.5, label=c)
        F.plot(q.arc_length_mm, q.MAE_absolute, "--", marker=mk[c], ms=4, mfc="white", color=greys[c], lw=1.0)
    F.axhline(s.MAE_legacy.iloc[0], color=STY["legacy"]["color"], ls="-.", lw=1.2)
    F.text(1.0, s.MAE_legacy.iloc[0] + 0.5, "legacy line", color=INK2, fontsize=7)
    F.axvline(3, color="#cccccc", lw=0.8, zorder=0)
    F.set(xlabel="assumed arc length (mm)", ylabel="MAE (A), both 3.4 m/min held-out runs",
          title="(f) melting constants and arc length", ylim=(0, 44))
    F.legend(fontsize=6.3, loc="upper right", title="solid: anchored; dashed: no anchoring", title_fontsize=6.3)
    fig.suptitle(f"Benchmark A: OpenWAAM arc-current law against Hölscher et al. waveforms ({name})", fontsize=10, color=INK)
    stem = os.path.join(R, "figure_A" if obs == "I_mean" else "figure_A_arc_burning")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    print("wrote", stem)


if __name__ == "__main__":
    make("I_mean")
    make("I_arc")
