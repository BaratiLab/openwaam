"""Benchmark A: arc current against contact-tube-to-work distance (CTWD).

Data: Hoelscher, Maier, Hassel (2021) "Contact-Tube-to-Working-Distance slopes with
Gas-Metal-Arc-Welding", LUIS Leibniz University Hannover, v1.0, doi:10.25835/0011019,
CC BY-SA 3.0; experiment described in Hoelscher, Hassel, Maier, Int J Adv Manuf Technol
120 (2022) 989-999, doi:10.1007/s00170-022-08805-0 (Table 1, Sect. 2-3).
Columns t (s), U (V), I (A), CTWD (mm); 50 kHz; CTWD is the value prescribed by the CNC
program (paper Fig. 6 caption), not a measurement of the instantaneous distance.
Conventional GMAW in short-circuit mode, Cloos GLC 303 PA/3 rectifier with a constant-voltage
characteristic, 1.2 mm G42 4M21 3Si1 wire, 3.4 m/min, 0.3 m/min travel, M21 (Ar/CO2 82/18),
S235 plate; CTWD ramped 5 -> 30 mm over a 70 mm slope (14 s).

Files: trainings_data (ramp, used ONLY to estimate the shared reference current),
eval_slope (repeat of the ramp, held out), eval_constant (10 mm, held out),
eval_lower_wire_feed (2.5 m/min ramp, transfer test). CMT files are not used.

Models, evaluated on identical windows:
  revised   I = I_ref * I_eq(CTWD - l_arc; v_w) / I_eq(CTWD_ref - l_arc; v_w,train)  (OpenWAAM >= 0.8,
            cosim.arc_current with the set point at CTWD_ref)
  absolute  I = I_eq(CTWD - l_arc; v_w), no anchoring at all (uncalibrated prediction)
  legacy    I = I_ref - 4 A/mm * (CTWD - CTWD_ref)               (OpenWAAM <= 0.7)
  constant  I = I_ref
I_eq is the root of v_w = a I + b L I^2 (Process.equilibrium_current, Richardson constants).
I_ref is the mean measured current of the training windows with CTWD within 0.5 mm of
CTWD_ref = 15 mm (the co-simulation set point). It is estimated separately for each
observable (full-cycle mean current; arc-burning current).

Short circuits: U < 14 V for at least 30 us (the paper's threshold and minimum duration).

Usage: python holscher_ctwd.py --data /path/to/holscher_dataset [--out results]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from openwaam.process import Process

HERE = os.path.dirname(os.path.abspath(__file__))
FS = 50_000.0         # Hz, paper Sect. 2
WIN = 0.2              # s, analysis window (about 0.36 mm of CTWD on the ramps, ~20 short circuits)
SC_U, SC_MIN = 14.0, 30e-6
CTWD_REF, L_ARC = 15.0, 3.0         # mm; OpenWAAM CouplingConfig defaults (ctwd_set, arc_length)
LEGACY = -4.0                        # A/mm
START_SKIP = 0.5                     # s after arc ignition excluded
OFF_I = 30.0                         # A; a window containing samples below this is arc-off / extinction
BLOCK = 1.0                          # s, bootstrap block
RUNS = {"trainings_data": 3.4, "eval_slope": 3.4, "eval_constant": 3.4, "eval_lower_wire_feed": 2.5}
CONSTANTS = {"Richardson 1994": (2.7e-4, 5.9e-5), "Quintino & Allum 1984": (3.1e-4, 6.71e-5),
             "Fujimura 1987": (3.1e-4, 4.8e-5), "Lesnewich (NISTIR 5037)": (3.67e-4, 4.79e-5)}
BANDS = [(5, 10), (10, 15), (15, 20), (20, 25), (25, 30)]


def short_circuit_mask(U, dt):
    low = U < SC_U
    m = np.zeros_like(low)
    d = np.diff(np.r_[0, low.astype(np.int8), 0])
    st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    nmin = int(np.ceil(SC_MIN / dt - 1e-9))
    n_sc = 0
    for a, b in zip(st, en):
        if b - a >= nmin:
            m[a:b] = True
            n_sc += 1
    return m, st[(en - st) >= nmin]


def windows(path):
    d = pd.read_csv(path)
    # the t column is stored with ~5 significant digits (after 1 s it repeats in 0.1-1 ms steps);
    # the sampling is 50 kHz (paper Sect. 2), so time is rebuilt from the sample index
    dt = 1.0 / FS
    U, I, C = d.U.values, d.I.values, d.CTWD.values
    t = np.arange(len(d)) * dt
    assert abs(t[-1] - d.t.values[-1]) < 2e-3, "row count does not match 50 kHz sampling"
    sc, sc_starts = short_circuit_mask(U, dt)
    on = np.nonzero(I > OFF_I)[0]
    t_ign = t[on[0]]
    n = int(np.floor(t[-1] / WIN))
    rows = []
    for k in range(n):
        s = slice(int(round(k * WIN / dt)), int(round((k + 1) * WIN / dt)))
        tk = t[s]
        if len(tk) == 0:
            continue
        Ik, Uk, sck = I[s], U[s], sc[s]
        arc = ~sck
        valid = (tk[0] >= t_ign + START_SKIP) and (Ik.min() > OFF_I) and arc.any() and sck.any()
        nsc = int(((sc_starts >= s.start) & (sc_starts < s.stop)).sum())
        rows.append(dict(t=float(tk.mean()), ctwd=float(C[s].mean()), I_mean=float(Ik.mean()),
                         I_rms=float(np.sqrt((Ik ** 2).mean())), I_arc=float(Ik[arc].mean()) if arc.any() else np.nan,
                         I_sc=float(Ik[sck].mean()) if sck.any() else np.nan, U_mean=float(Uk.mean()),
                         sc_fraction=float(sck.mean()), sc_rate_hz=nsc / WIN, valid=bool(valid)))
    w = pd.DataFrame(rows)
    meta = dict(file=os.path.basename(path), n_samples=len(d), fs_hz=1 / dt, duration_s=float(t[-1]),
                ctwd_range=[float(C.min()), float(C.max())], t_ignition=float(t_ign),
                n_windows=len(w), n_valid=int(w.valid.sum()), n_short_circuits=int(len(sc_starts)))
    return w, meta


def i_eq(L_mm, v_mmin, a, b):
    L = np.asarray(L_mm, float) * 1e-3
    v = v_mmin / 60.0
    return (-a + np.sqrt(a * a + 4 * b * L * v)) / (2 * b * L)


def predict(ctwd, v_run, I_ref, l_arc=L_ARC, const=CONSTANTS["Richardson 1994"], v_train=3.4):
    a, b = const
    L = ctwd - l_arc
    ok = L >= 1.0                              # physically valid electrode extension (>= 1 mm)
    Lc = np.where(ok, L, np.nan)
    rev = I_ref * i_eq(Lc, v_run, a, b) / i_eq(CTWD_REF - l_arc, v_train, a, b)
    absolute = i_eq(Lc, v_run, a, b)
    # baselines have no wire-feed dependence; for the 2.5 m/min transfer run they are given the
    # revised law's own set-point current at that feed (stated in the report)
    I0 = I_ref * i_eq(CTWD_REF - l_arc, v_run, a, b) / i_eq(CTWD_REF - l_arc, v_train, a, b)
    return dict(revised=rev, absolute=absolute, legacy=I0 + LEGACY * (ctwd - CTWD_REF),
                constant=np.full_like(ctwd, I0)), ok


def metrics(y, p):
    e = p - y
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)), n=int(len(e)))


def fit_slope(x, y):
    if np.ptp(x) < 1.0:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def block_boot(w, fn, n=2000, seed=0):
    """Moving-block bootstrap over BLOCK-second blocks of windows."""
    rng = np.random.default_rng(seed)
    blk = (w.t // BLOCK).astype(int).values
    ub = np.unique(blk)
    groups = [np.nonzero(blk == u)[0] for u in ub]
    out = []
    for _ in range(n):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out.append(fn(w.iloc[idx]))
    out = np.array(out, dtype=float)
    return np.nanpercentile(out, [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("HOLSCHER_DATA", "."))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # consistency with the package: the revised-law expression equals Process/cosim
    p = Process(current=150.0, wire_feed_speed=3.4 / 60)
    assert abs(p.equilibrium_current(12e-3) - i_eq(12.0, 3.4, *CONSTANTS["Richardson 1994"])) < 1e-9

    W, META = {}, {}
    for r in RUNS:
        W[r], META[r] = windows(os.path.join(a.data, r + ".csv"))
        W[r]["run"] = r
    tr = W["trainings_data"][W["trainings_data"].valid]
    ref = tr[np.abs(tr.ctwd - CTWD_REF) <= 0.5]
    I_ref = {"I_mean": float(ref.I_mean.mean()), "I_arc": float(ref.I_arc.mean())}
    out = dict(meta=META, settings=dict(window_s=WIN, sc_threshold_V=SC_U, sc_min_s=SC_MIN, ctwd_ref_mm=CTWD_REF,
                                        arc_length_mm=L_ARC, legacy_slope=LEGACY, start_skip_s=START_SKIP,
                                        arc_off_current_A=OFF_I, bootstrap_block_s=BLOCK),
               I_ref=I_ref, I_ref_n_windows=int(len(ref)), results={}, sensitivity={}, slopes={})
    preds = []
    for r, v in RUNS.items():
        w = W[r]
        for obs in ("I_mean", "I_arc"):
            P, ok = predict(w.ctwd.values, v, I_ref[obs])
            for k, val in P.items():
                w[f"{obs}_{k}"] = val
            w["L_valid"] = ok
        preds.append(w)
        if r == "trainings_data":
            continue
        sel = w[w.valid & w.L_valid]
        res = {}
        for obs in ("I_mean", "I_arc"):
            res[obs] = {}
            for k in ("revised", "absolute", "legacy", "constant"):
                m = metrics(sel[obs].values, sel[f"{obs}_{k}"].values)
                ci = block_boot(sel, lambda s: [np.mean(np.abs(s[f"{obs}_{k}"] - s[obs])), np.mean(s[f"{obs}_{k}"] - s[obs])])
                m["MAE_CI95"], m["bias_CI95"] = ci[:, 0].tolist(), ci[:, 1].tolist()
                m["by_band"] = {f"{lo}-{hi}": metrics(sel[obs].values[(sel.ctwd >= lo) & (sel.ctwd < hi)],
                                                     sel[f"{obs}_{k}"].values[(sel.ctwd >= lo) & (sel.ctwd < hi)])
                                for lo, hi in BANDS if ((sel.ctwd >= lo) & (sel.ctwd < hi)).sum() > 2}
                res[obs][k] = m
            # paired MAE differences (revised minus baseline), block bootstrap
            for base in ("legacy", "constant"):
                f = lambda s: np.mean(np.abs(s[f"{obs}_revised"] - s[obs])) - np.mean(np.abs(s[f"{obs}_{base}"] - s[obs]))
                d0 = f(sel)
                ci = block_boot(sel, lambda s: [f(s)])[:, 0]
                res[obs][f"MAE_revised_minus_{base}"] = dict(value=float(d0), CI95=ci.tolist())
        res["coverage"] = dict(n_windows=int(len(w)), n_valid=int(len(sel)),
                               excluded_start_or_arc_off=int((~w.valid).sum()), excluded_extension=int((w.valid & ~w.L_valid).sum()))
        out["results"][r] = res
        if np.ptp(sel.ctwd) > 5:
            sl = {}
            for obs in ("I_mean", "I_arc"):
                sl[obs] = dict(measured=fit_slope(sel.ctwd.values, sel[obs].values),
                               measured_CI95=block_boot(sel, lambda s: [fit_slope(s.ctwd.values, s[obs].values)])[:, 0].tolist(),
                               **{k: fit_slope(sel.ctwd.values, sel[f"{obs}_{k}"].values) for k in ("revised", "absolute", "legacy")},
                               by_band={f"{lo}-{hi}": dict(
                                   measured=fit_slope(sel.ctwd.values[(sel.ctwd >= lo) & (sel.ctwd < hi)], sel[obs].values[(sel.ctwd >= lo) & (sel.ctwd < hi)]),
                                   revised=fit_slope(sel.ctwd.values[(sel.ctwd >= lo) & (sel.ctwd < hi)], sel[f"{obs}_revised"].values[(sel.ctwd >= lo) & (sel.ctwd < hi)]),
                                   mean_current=float(sel[obs].values[(sel.ctwd >= lo) & (sel.ctwd < hi)].mean()))
                                   for lo, hi in BANDS})
            out["slopes"][r] = sl
    # repeatability floor: training ramp against its repeat (eval_slope), same CTWD windows
    tr_all, ev = W["trainings_data"], W["eval_slope"]
    both = tr_all.valid.values & ev.valid.values[: len(tr_all)]
    out["repeatability_train_vs_eval_slope"] = {obs: metrics(tr_all[obs].values[both], ev[obs].values[: len(tr_all)][both])
                                                for obs in ("I_mean", "I_arc")}
    # Joule term with the measured RMS current (diagnostic only: uses the held-out signal)
    ev = W["eval_slope"][W["eval_slope"].valid]
    out["rms_over_mean_eval_slope"] = dict(mean=float((ev.I_rms / ev.I_mean).mean()), min=float((ev.I_rms / ev.I_mean).min()),
                                           max=float((ev.I_rms / ev.I_mean).max()))
    # sensitivity: arc length and melting constants (held-out eval_slope + eval_constant pooled)
    pooled = pd.concat([W["eval_slope"], W["eval_constant"]])
    pooled = pooled[pooled.valid]
    sens = []
    for cname, const in CONSTANTS.items():
        for la in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            ref_ok = ref
            for obs in ("I_mean", "I_arc"):
                P, ok = predict(pooled.ctwd.values, 3.4, I_ref[obs], la, const)
                y = pooled[obs].values[ok]
                row = dict(constants=cname, arc_length_mm=la, observable=obs, coverage=float(ok.mean()))
                for k in ("revised", "absolute", "legacy", "constant"):
                    row[f"MAE_{k}"] = float(np.mean(np.abs(P[k][ok] - y)))
                    row[f"bias_{k}"] = float(np.mean(P[k][ok] - y))
                sl = pooled[ok & (pooled.run == "eval_slope").values]
                Ps, oks = predict(sl.ctwd.values, 3.4, I_ref[obs], la, const)
                row["slope_revised_eval_slope"] = fit_slope(sl.ctwd.values, Ps["revised"])
                sens.append(row)
    pd.DataFrame(sens).to_csv(os.path.join(a.out, "sensitivity_arc_length_constants.csv"), index=False, float_format="%.4g")
    pd.concat(preds).to_csv(os.path.join(a.out, "windows_and_predictions.csv"), index=False, float_format="%.5g")
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    # compact table
    rows = []
    for r, res in out["results"].items():
        for obs in ("I_mean", "I_arc"):
            for k in ("revised", "absolute", "legacy", "constant"):
                m = res[obs][k]
                rows.append(dict(run=r, observable=obs, model=k, MAE_A=m["MAE"], MAE_lo=m["MAE_CI95"][0], MAE_hi=m["MAE_CI95"][1],
                                 RMSE_A=m["RMSE"], bias_A=m["bias"], n_windows=m["n"]))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, "metrics_table.csv"), index=False, float_format="%.2f")
    print("I_ref", I_ref)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(json.dumps(out["slopes"], indent=1))
    print("repeatability", out["repeatability_train_vs_eval_slope"], "rms/mean", out["rms_over_mean_eval_slope"])
    for r, res in out["results"].items():
        print(r, res["coverage"], {obs: {k: res[obs][k] for k in res[obs] if k.startswith("MAE_")} for obs in ("I_mean", "I_arc")})


if __name__ == "__main__":
    main()
