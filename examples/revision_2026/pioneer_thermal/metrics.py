"""Frozen thermal metrics for the revision 2026 PIONEER campaign (phases B and C).

Definitions are fixed by PREREGISTRATION_REVISION.md section 3; do not edit after the
preregistration commit (amend through the preregistration's amendment log instead).

Clock: seconds after the first arc strike. Measured: data_v2/<wall>_tc_1Hz.csv (per-bin means of raw
samples, NaN where no raw sample) shifted by the first measured t_on. Model: run_thermal.py output,
already on the first-strike clock.

Per-layer windows use each series' OWN layer times (measured events for the measurement, the model
trajectory's layer starts/ends for the model), so that nominal timing (variant A) is scored on what
temperature the next layer sees, not on clock alignment:
  peak_k  = max over [start_k, start_{k+1}); last layer [start_K, end_K + 120 s)
  pre_k   = mean over [start_k - 3 s, start_k), k = 2..K (measured: bins with a raw sample only;
            a layer with no measured bin in the window is dropped from both series)
  cooling = values at times since each series' own build end, (0, 1200] s, measured bins only
Whole-record metrics use the common first-strike clock over [0, measured build end + 1200 s].
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SIGMA_K = 2.2          # K; type-K thermocouple class-2 tolerance, equal for all three terms
COOL_S = 1200.0
LAST_LAYER_TAIL_S = 120.0
PRE_WINDOW_S = 3.0


def load_measured(wall, channel="TC3_degC"):
    ev = json.load(open(os.path.join(HERE, "data_v2", f"{wall}_events.json")))
    tc = pd.read_csv(os.path.join(HERE, "data_v2", f"{wall}_tc_1Hz.csv"))
    t0 = ev["events"][0]["t_on"]
    t = tc.t.values - t0
    T = tc[channel].values + 273.15
    starts = np.array([e["t_on"] for e in ev["events"]]) - t0
    ends = np.array([e["t_off"] for e in ev["events"]]) - t0
    return t, T, starts, ends


def load_model(path_csv, probe):
    r = pd.read_csv(path_csv)
    info = json.load(open(path_csv[:-4] + ".json"))
    K = info["n_layers"]
    starts = np.array([info["layer_start_s"][str(k)] for k in range(K)])
    ends = np.array([info["layer_end_s"][str(k)] for k in range(K)])
    return r.t.values, r[probe + "_K"].values, starts, ends, info


def _layer_peaks(t, T, starts, ends):
    out = []
    for k in range(len(starts)):
        hi = starts[k + 1] if k + 1 < len(starts) else ends[k] + LAST_LAYER_TAIL_S
        m = (t >= starts[k]) & (t < hi) & np.isfinite(T)
        out.append(np.max(T[m]) if m.any() else np.nan)
    return np.array(out)


def _pre(t, T, starts):
    out = [np.nan]
    for k in range(1, len(starts)):
        m = (t >= starts[k] - PRE_WINDOW_S) & (t < starts[k]) & np.isfinite(T)
        out.append(np.mean(T[m]) if m.any() else np.nan)
    return np.array(out)


def _cool(t, T, t_end):
    m = (t > t_end) & (t <= t_end + COOL_S)
    return t[m] - t_end, T[m]


def _tau(ts, T, T_amb):
    m = (ts >= 60.0) & np.isfinite(T) & (T - T_amb > 1.0)
    if m.sum() < 10:
        return np.nan
    slope = np.polyfit(ts[m], np.log(T[m] - T_amb), 1)[0]
    return -1.0 / slope if slope < 0 else np.nan


def evaluate(wall, run_csv, probe, channel="TC3_degC"):
    tm, Tm, sm, em = load_measured(wall, channel)
    tp, Tp, sp, ep, info = load_model(run_csv, probe)
    pk_m, pk_p = _layer_peaks(tm, Tm, sm, em), _layer_peaks(tp, Tp, sp, ep)
    pr_m, pr_p = _pre(tm, Tm, sm), _pre(tp, Tp, sp)
    ok_pk = np.isfinite(pk_m) & np.isfinite(pk_p)
    ok_pr = np.isfinite(pr_m) & np.isfinite(pr_p)
    # cooling: model interpolated to the measured times-since-build-end
    cm_t, cm_T = _cool(tm, Tm, em[-1])
    cp_t, cp_T = _cool(tp, Tp, ep[-1])
    cp_on_m = np.interp(cm_t, cp_t, cp_T) if len(cp_t) else np.full_like(cm_t, np.nan)
    okc = np.isfinite(cm_T) & np.isfinite(cp_on_m)
    # whole record on the common clock
    win = (tm >= 0) & (tm <= em[-1] + COOL_S) & np.isfinite(Tm)
    Tp_on_m = np.interp(tm[win], tp, Tp)
    e = Tp_on_m - Tm[win]
    T_amb = info["T0_K"]
    mae_pk = float(np.mean(np.abs(pk_p - pk_m)[ok_pk]))
    mae_pr = float(np.mean(np.abs(pr_p - pr_m)[ok_pr]))
    rmse_c = float(np.sqrt(np.mean((cp_on_m - cm_T)[okc] ** 2)))
    tau_m, tau_p = _tau(cm_t, cm_T, T_amb), _tau(cp_t, cp_T, T_amb)
    return dict(
        wall=wall, run=os.path.basename(run_csv)[:-4], probe=probe, channel=channel, variant=info["variant"],
        voxel=info["voxel"], efficiency=info["efficiency"], h_base=info["h_base"],
        MAE_peak_K=mae_pk, MAE_pre_K=mae_pr, RMSE_cool_K=rmse_c, J=(mae_pk + mae_pr + rmse_c) / SIGMA_K,
        MAE_record_K=float(np.mean(np.abs(e))), bias_record_K=float(np.mean(e)),
        RMSE_record_debiased_K=float(np.std(e)), max_abs_err_K=float(np.max(np.abs(e))),
        tau_cool_meas_s=tau_m, tau_cool_model_s=tau_p, tau_cool_err_s=tau_p - tau_m,
        n_layers_peak=int(ok_pk.sum()), n_layers_pre=int(ok_pr.sum()), n_cool=int(okc.sum()), n_record=int(win.sum()),
        layer_peak_err_K=(pk_p - pk_m).tolist(), layer_pre_err_K=(pr_p - pr_m).tolist(),
    )


def paired_layer_diff(ea, eb, key, n_boot=2000, seed=0):
    """Paired difference of per-layer absolute errors |err_a| - |err_b| (positive: b better).
    Returns mean and 95 % percentile bootstrap CI over layers."""
    a, b = np.abs(np.array(ea[key])), np.abs(np.array(eb[key]))
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[ok]
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))


# ---- prospective decision rules (preregistration section 3.6) -----------------------------
REPLAY_ABS_K, REPLAY_REL, REPLAY_MIN_WALLS, EQUIV_K = 5.0, 0.20, 2, 2.0


def replay_beneficial(per_wall):
    """per_wall: {wall: {"A": metrics, "C": metrics}} for one mapping, held-out walls only."""
    n = 0
    for w, d in per_wall.items():
        hit = False
        for key in ("MAE_peak_K", "MAE_pre_K"):
            dA, dC = d["A"][key], d["C"][key]
            if dA - dC >= REPLAY_ABS_K and dA - dC >= REPLAY_REL * dA:
                hit = True
        n += hit
    return n >= REPLAY_MIN_WALLS, n


def b_c_equivalent(per_wall):
    res = {w: all(abs(d["B"][k] - d["C"][k]) < EQUIV_K for k in ("MAE_peak_K", "MAE_pre_K")) for w, d in per_wall.items()}
    return all(res.values()), res
