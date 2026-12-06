"""Metrics and Figure B for the PIONEER timing benchmark (reads results/ and results_posthoc/)."""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WALLS = ["M1_30", "M1_60", "M1_240"]
VARS = ["A", "B", "C", "D"]
COOL_WIN = 600.0          # s after the build for the mean cooling rate
BLOCK = 100.0             # s, bootstrap block
STY = {"A": dict(color="#f47230", ls="-.", label="A nominal timing"),
       "B": dict(color="#00b894", ls="--", label="B measured layer starts"),
       "C": dict(color="#257de0", ls="-", label="C measured trajectory"),
       "D": dict(color="#6a4ce2", ls=":", label="D = C + measured power")}
INK, INK2 = "#191919", "#666666"


def load_meas(wall):
    ev = json.load(open(os.path.join(HERE, "data", f"{wall}_events.json")))
    tc = pd.read_csv(os.path.join(HERE, "data", f"{wall}_tc_1Hz.csv"))
    t0 = ev["events"][0]["t_on"]
    tc["t"] = tc.t - t0                                   # time from the first arc strike
    starts = np.array([e["t_on"] - t0 for e in ev["events"]])
    ends = np.array([e["t_off"] - t0 for e in ev["events"]])
    return ev, tc, starts, ends


def load_run(path):
    r = pd.read_csv(path)
    info = json.load(open(path[:-4] + ".json"))
    return r, info


def cycle_stats(t, T, starts, t_end):
    """Per layer: peak, time of peak (from the layer start) and the temperature at the layer start."""
    out = []
    edges = list(starts) + [t_end]
    for k in range(len(starts)):
        m = (t >= edges[k]) & (t < edges[k + 1])
        if m.sum() < 3:
            out.append((np.nan, np.nan, np.nan)); continue
        j = np.argmax(T[m])
        out.append((T[m][j], t[m][j] - edges[k], np.interp(edges[k], t, T)))
    return np.array(out)


def block_diff(t, e1, e2, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    b = (t // BLOCK).astype(int)
    groups = [np.nonzero(b == u)[0] for u in np.unique(b)]
    d = []
    for _ in range(n):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        d.append(np.mean(np.abs(e1[idx])) - np.mean(np.abs(e2[idx])))
    return np.percentile(d, [2.5, 97.5]).tolist()


def evaluate(wall, path):
    ev, tc, ms, me = load_meas(wall)
    r, info = load_run(path)
    t_end = me[-1] + 1200.0
    tg = np.arange(0.0, t_end, 1.0)
    y = np.interp(tg, tc.t, tc.TC3_degC)
    p = np.interp(tg, r.t, r.tc3_K - 273.15)
    e = p - y
    starts_m = np.array([info["layer_start_s"][str(k)] if str(k) in info["layer_start_s"] else info["layer_start_s"][k]
                         for k in range(len(ms))]) if isinstance(next(iter(info["layer_start_s"])), str) else \
        np.array([info["layer_start_s"][k] for k in range(len(ms))])
    build_end_model = float(info["build_duration_s"])
    cm = cycle_stats(tg, y, ms, me[-1] + 60)
    cp = cycle_stats(tg, p, starts_m, build_end_model + 60)
    jm, jp = int(np.argmax(y)), int(np.argmax(p))

    def cool(tt, TT, tb):
        a, b = np.interp([tb, tb + COOL_WIN], tt, TT)
        return (b - a) / COOL_WIN
    gaps_model = np.diff(starts_m) - (float(info["arc_on_s"]) / len(ms))
    res = dict(wall=wall, variant=info["variant"], voxel_mm=info["voxel"] * 1e3, efficiency=info["efficiency"],
               h_base=info.get("h_base", 200.0),
               MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)),
               RMSE_centred=float(np.std(e)),
               peak_meas=float(y[jm]), peak_err=float(p[jp] - y[jm]), t_peak_meas=float(tg[jm]), t_peak_err=float(tg[jp] - tg[jm]),
               layer_peak_MAE=float(np.nanmean(np.abs(cp[:, 0] - cm[:, 0]))), layer_peak_bias=float(np.nanmean(cp[:, 0] - cm[:, 0])),
               layer_tpeak_MAE=float(np.nanmean(np.abs(cp[:, 1] - cm[:, 1]))),
               prelayer_MAE=float(np.nanmean(np.abs(cp[1:, 2] - cm[1:, 2]))), prelayer_bias=float(np.nanmean(cp[1:, 2] - cm[1:, 2])),
               layer_start_offset_last_s=float(starts_m[-1] - ms[-1]), layer_start_offset_MAE_s=float(np.mean(np.abs(starts_m - ms))),
               cool_rate_meas=cool(tg, y, me[-1]), cool_rate_model=cool(tg, p, build_end_model),
               build_duration_model_s=build_end_model, build_duration_meas_s=float(me[-1]),
               arc_on_model_s=float(info["arc_on_s"]), arc_on_meas_s=float(np.sum(me - ms)),
               dwell_mean_model_s=float(np.mean(np.diff(starts_m)) - float(info["arc_on_s"]) / len(ms)),
               dwell_mean_meas_s=float(np.mean(ms[1:] - me[:-1])),
               net_energy_MJ=float(info["net_arc_energy_J"]) / 1e6, wall_clock_s=info["wall_clock_s"], grid=str(info["grid"]))
    # placement sensitivity: same metrics at the offset probes
    for c in r.columns:
        if c.endswith("_K") and c != "tc3_K":
            pp = np.interp(tg, r.t, r[c] - 273.15)
            res[f"MAE_probe_{c[:-2]}"] = float(np.mean(np.abs(pp - y)))
    series = dict(t=tg, y=y, p=p, e=e, cm=cm, cp=cp, starts_m=starts_m, ms=ms)
    return res, series


def main():
    rows, S = [], {}
    for f in sorted(glob.glob(os.path.join(HERE, "results", "*_L32.csv")) + glob.glob(os.path.join(HERE, "results_posthoc", "*.csv"))):
        wall = os.path.basename(f).split("_")[0] + "_" + os.path.basename(f).split("_")[1]
        res, ser = evaluate(wall, f)
        res["file"] = os.path.relpath(f, HERE)
        res["set"] = "posthoc" if "posthoc" in f else "frozen"
        rows.append(res); S[res["file"]] = ser
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(HERE, "results", "metrics_B.csv"), index=False, float_format="%.4g")
    # paired differences: frozen 1 mm (primary), frozen 2 mm, post-hoc setting 2 mm (held-out walls)
    diffs = []
    sets = (("frozen_1mm", "results/{w}_{v}_v1mm_L32.csv"), ("frozen_2mm", "results/{w}_{v}_v2mm_L32.csv"),
            ("posthoc_2mm_eff0.9_hb30", "results_posthoc/{w}_{v}_v2mm_L32_eff0.9_hb30.csv"))
    for sname, pat in sets:
        for w in WALLS:
            for a, b in (("A", "C"), ("B", "C"), ("A", "B"), ("C", "D")):
                ka, kb = pat.format(w=w, v=a), pat.format(w=w, v=b)
                if ka in S and kb in S:
                    sa, sb = S[ka], S[kb]
                    diffs.append(dict(set=sname, wall=w, pair=f"{a}-{b}", MAE_diff=float(np.mean(np.abs(sa["e"])) - np.mean(np.abs(sb["e"]))),
                                      CI95=block_diff(sa["t"], sa["e"], sb["e"]),
                                      RMSE_diff=float(np.sqrt(np.mean(sa["e"] ** 2)) - np.sqrt(np.mean(sb["e"] ** 2))),
                                      centred_RMSE_diff=float(np.std(sa["e"]) - np.std(sb["e"]))))
    json.dump(diffs, open(os.path.join(HERE, "results", "paired_differences_B.json"), "w"), indent=1)
    cols = ["wall", "variant", "voxel_mm", "set", "efficiency", "h_base", "MAE", "RMSE", "bias", "RMSE_centred", "peak_err", "t_peak_err",
            "layer_peak_MAE", "layer_tpeak_MAE", "prelayer_MAE", "layer_start_offset_last_s", "cool_rate_meas", "cool_rate_model",
            "build_duration_model_s", "build_duration_meas_s", "dwell_mean_model_s", "dwell_mean_meas_s", "net_energy_MJ"]
    print(tab[cols].sort_values(["set", "wall", "voxel_mm", "variant"]).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(json.dumps(diffs, indent=1))
    figure(tab, S)


POSTHOC = "_C_v2mm_L32_eff0.9_hb30.csv"     # the setting selected on M1_60 (PREREGISTRATION.md, amendment)


def posthoc_key(wall, S):
    k = f"results_posthoc/{wall}{POSTHOC}"
    return k if k in S else None


def figure(tab, S):
    plt.rcParams.update({"font.size": 8.2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
    w = "M1_30"
    fig = plt.figure(figsize=(12, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    A = fig.add_subplot(gs[0, :2])
    ev, tc, ms, me = load_meas(w)
    for c, col in (("TC1_degC", "#cfcfcf"), ("TC2_degC", "#b0b0b0")):
        A.plot(tc.t, tc[c], color=col, lw=0.8)
    A.plot(tc.t, tc.TC3_degC, color=INK, lw=1.3, label="measured TC3 (TC1, TC2 grey: positions undocumented)")
    for v in VARS:
        k = f"results/{w}_{v}_v1mm_L32.csv"
        if k in S:
            A.plot(S[k]["t"], S[k]["p"], lw=1.1, **STY[v])
    k = posthoc_key(w, S)
    if k:
        A.plot(S[k]["t"], S[k]["p"], color="#8c8c8c", lw=1.0, ls="-", label=f"C, post-hoc fixture/efficiency (fit on M1_60)")
    A.set(xlim=(-50, me[-1] + 1200), xlabel="time from first arc strike (s)", ylabel="temperature (°C)",
          title=f"(a) {w}: thermocouple 3, 1 mm voxels, frozen parameters")
    A.legend(fontsize=6.8, loc="upper right", ncol=3); A.set_ylim(top=330)
    # (b) zoom on the last layers
    B = fig.add_subplot(gs[0, 2])
    B.plot(tc.t, tc.TC3_degC, color=INK, lw=1.3)
    for v in VARS:
        k = f"results/{w}_{v}_v1mm_L32.csv"
        if k in S:
            B.plot(S[k]["t"], S[k]["p"], lw=1.1, **STY[v])
    for s in ms[-4:]:
        B.axvline(s, color="#dddddd", lw=0.8, zorder=0)
    B.set(xlim=(ms[-4] - 20, me[-1] + 60), xlabel="time (s)", ylabel="temperature (°C)",
          title="(b) last four layers (grey: measured arc strikes)")
    # (c) timing: layer start offsets
    C = fig.add_subplot(gs[1, 0])
    for ww, mk in zip(WALLS, ("o", "s", "^")):
        for v in ("A", "B", "C"):
            k = f"results/{ww}_{v}_v1mm_L32.csv"
            if k in S:
                C.plot(np.arange(len(S[k]["ms"])), S[k]["starts_m"] - S[k]["ms"], marker=mk, ms=3, lw=1, color=STY[v]["color"],
                       ls=STY[v]["ls"], label=f"{ww} {v}" if v == "A" else None)
    C.set(xlabel="layer", ylabel="model $-$ measured layer start (s)", title="(c) timing: drift of nominal plan")
    C.legend(fontsize=6.5, title="A (orange): marker = wall; B, C on zero", title_fontsize=6.3)
    # (d) layerwise peak and pre-layer temperature
    D = fig.add_subplot(gs[1, 1])
    k0 = f"results/{w}_C_v1mm_L32.csv"
    if k0 in S:
        cm = S[k0]["cm"]
        D.plot(cm[:, 0], "o-", color=INK, ms=3, lw=1, label="measured, layer peak")
        D.plot(cm[:, 2], "s--", color=INK, ms=3, lw=1, mfc="white", label="measured, at layer start")
    for v in ("A", "C"):
        k = f"results/{w}_{v}_v1mm_L32.csv"
        if k in S:
            cp = S[k]["cp"]
            D.plot(cp[:, 0], marker="o", ms=3, lw=1, color=STY[v]["color"], ls=STY[v]["ls"], label=f"{v}, layer peak")
            D.plot(cp[:, 2], marker="s", ms=3, mfc="white", lw=1, color=STY[v]["color"], ls=STY[v]["ls"], label=f"{v}, at layer start")
    D.set(xlabel="layer", ylabel="TC3 (°C)", title=f"(d) {w}: layerwise peak and pre-layer temperature")
    D.legend(fontsize=6.3, ncol=2)
    # (e) error by wall and variant
    E = fig.add_subplot(gs[1, 2])
    fr = tab[(tab.set == "frozen") & (tab.voxel_mm == 1)]
    bw = 0.2
    for j, v in enumerate(VARS):
        q = [fr[(fr.wall == ww) & (fr.variant == v)] for ww in WALLS]
        y = [x.MAE.iloc[0] if len(x) else np.nan for x in q]
        yc = [x.RMSE_centred.iloc[0] if len(x) else np.nan for x in q]
        xs = np.arange(len(WALLS)) + (j - 1.5) * bw
        E.bar(xs, y, bw * 0.9, color=STY[v]["color"], edgecolor="white", label=STY[v]["label"],
              hatch={"-": "", "--": "////", "-.": "....", ":": "xx"}[STY[v]["ls"]])
        E.plot(xs, yc, "_", color=INK, ms=9, mew=2)
    E.set_xticks(range(len(WALLS)), [f"{ww}\n({ww.split('_')[1]} s dwell)" for ww in WALLS])
    E.set(ylabel="TC3 error (K)", title="(e) MAE (bars) and bias-removed RMSE (ticks)")
    E.legend(fontsize=6.3, loc="upper center", ncol=2); E.set_ylim(top=118)
    E.grid(axis="x", visible=False)
    # (f) the other two walls, C and A
    for i, ww in enumerate(("M1_60", "M1_240")):
        F = fig.add_subplot(gs[2, i])
        _, tcw, msw, mew = load_meas(ww)
        F.plot(tcw.t, tcw.TC3_degC, color=INK, lw=1.2, label="measured TC3")
        for v in ("A", "C"):
            k = f"results/{ww}_{v}_v1mm_L32.csv"
            if k in S:
                F.plot(S[k]["t"], S[k]["p"], lw=1.0, **STY[v])
        kp = posthoc_key(ww, S)
        if kp:
            F.plot(S[kp]["t"], S[kp]["p"], color="#8c8c8c", lw=1.0, label="C, post-hoc setting (eff. 0.9, h_base 30)")
        F.set(xlim=(-50, mew[-1] + 1200), xlabel="time from first arc strike (s)", ylabel="temperature (°C)",
              title=f"({'fg'[i]}) {ww}" + (" (fit wall for the post-hoc sweep)" if ww == "M1_60" else " (held out)"))
        F.set_ylim(top=F.get_ylim()[1] * 1.4); F.legend(fontsize=6.5, loc="upper right", ncol=2)
    # (h) grid and placement sensitivity
    H = fig.add_subplot(gs[2, 2])
    for j, ww in enumerate(WALLS):
        for v, off in (("A", -0.12), ("C", 0.12)):
            r1 = tab[(tab.set == "frozen") & (tab.wall == ww) & (tab.variant == v) & (tab.voxel_mm == 1)]
            r2 = tab[(tab.set == "frozen") & (tab.wall == ww) & (tab.variant == v) & (tab.voxel_mm == 2)]
            if len(r1):
                pc = [c for c in r1.columns if c.startswith("MAE_probe_")]
                vals = r1[pc].values.ravel()
                H.plot([j + off] * 2, [np.nanmin(vals), np.nanmax(vals)], color=STY[v]["color"], lw=3, alpha=0.5)
                H.plot(j + off, r1.MAE.iloc[0], "o", color=STY[v]["color"], ms=5)
            if len(r2):
                H.plot(j + off, r2.MAE.iloc[0], "x", color=INK, ms=6)
    H.set_xticks(range(len(WALLS)), WALLS)
    H.set(ylabel="TC3 MAE (K)", title="(h) 1 mm (dot), 2 mm (x), probe ±2–40 mm (bar)")
    fig.suptitle("Benchmark B: recorded against nominal robot timing, PIONEER ER70S6 walls", fontsize=10)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(HERE, "results", f"figure_B.{ext}"), dpi=200)


if __name__ == "__main__":
    main()
