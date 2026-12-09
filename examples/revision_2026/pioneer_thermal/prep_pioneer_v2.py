"""PIONEER monitoring preprocessing, revision 2 (2026-12-09).

Changes from ../../validation_pioneer_timing/prep_pioneer.py (v1, kept unchanged):

1. Arc-on rule. v1 used "Welding_Current > 20 A for > 2 s". On M1_0, M1_90 and M1_120 the
   logger holds the last electrical value while the arc is off (the current never falls to
   zero), so v1 merged whole build sequences into a few long "arcs" and those walls were
   excluded. v2 defines an arc-on interval as a run of samples with
       8 < TCP_SPEED < 12 mm/s  (process plan: 10 mm/s weld, 50 mm/s arc-off moves)
   lasting > 10 s, whose Welding_Current is live (more than 2 distinct values in the run).
   The live-current test rejects the arc-off approach move logged at 10 mm/s before layer 1
   (constant current, ~47 mm above layer 1). On M1_30/60/240, where v1 works, the v2 arc-on
   times agree with v1 to within 0.16 s (checked 2026-12-09, see PREREGISTRATION_REVISION.md).

2. No interpolation of thermocouple readings. v1 wrote a 1 Hz table with np.interp across
   logging pauses; on M1_30/60/240 the logger pauses for ~31/61/241 s during every dwell, so
   v1's dwell values are straight lines, not measurements. v2 writes, per 1 s bin
   [t-0.5, t+0.5), the mean of the raw samples in the bin and their count; bins without a raw
   sample are NaN and are never scored.

The raw archive is read only; outputs go to ./data_v2/.

Usage:
    python -I prep_pioneer_v2.py --root <.../pioneer_waam/extracted> --wall M1_90 [--material M1]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V_WELD_LO, V_WELD_HI = 8.0, 12.0   # mm/s
MIN_ARC_S = 10.0                   # s
MIN_LIVE_VALUES = 3                # distinct current values required within an arc-on run
TC = ("Thermocouple1", "Thermocouple2", "Thermocouple3")
COLS = ["Welding_Voltage", "Welding_Current", "Wire_Speed", "TCP_SPEED", *TC]


def md5(p, n=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(n):
            h.update(b)
    return h.hexdigest()


def load_monitor(root, wall):
    d = os.path.join(root, "4. PRODUCTION MONITORING", wall.split("_")[0], wall, "03_CombinedFiles")
    vtk = sorted(glob.glob(os.path.join(d, "*.vtk")) + glob.glob(os.path.join(d, "*.vtp")))
    import pyvista as pv
    src = vtk[0]
    m = pv.read(src)
    df = pd.DataFrame({k: np.asarray(m.point_data[k]) for k in m.point_data.keys()})
    df[["x", "y", "z"]] = np.asarray(m.points)
    tcol = "timestamp*" if "timestamp*" in df else "timestamp"
    df = df.sort_values(tcol, kind="stable").reset_index(drop=True)
    df["t"] = df[tcol] - df[tcol].iloc[0]
    return df[["t", "x", "y", "z"] + [c for c in COLS if c in df]], src


def arc_intervals(t, v, I):
    m = ((v > V_WELD_LO) & (v < V_WELD_HI)).astype(int)
    d = np.diff(np.r_[0, m, 0])
    st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
    out, rejected = [], []
    for a, b in zip(st, en):
        if t[b] - t[a] <= MIN_ARC_S:
            continue
        live = len(np.unique(I[a:b + 1])) >= MIN_LIVE_VALUES
        (out if live else rejected).append((int(a), int(b)))
    return out, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--wall", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "data_v2"))
    a = ap.parse_args()
    df, src = load_monitor(a.root, a.wall)
    t = df.t.values
    iv, rej = arc_intervals(t, df.TCP_SPEED.values, df.Welding_Current.values)
    on_idx = np.concatenate([np.arange(i0, i1 + 1) for i0, i1 in iv])
    P = df[["x", "y"]].values[on_idx]
    c = P.mean(0)
    u = np.linalg.svd(P - c, full_matrices=False)[2][0]
    s_all = (df[["x", "y"]].values - c) @ u
    s0 = s_all[on_idx].min()
    first = np.arange(iv[0][0], iv[0][1] + 1)
    if s_all[first[0]] - s0 > 0.5 * np.ptp(s_all[on_idx]):
        u = -u                                  # first layer runs towards +s
        s_all = (df[["x", "y"]].values - c) @ u
        s0 = s_all[on_idx].min()
    n = np.array([-u[1], u[0]])
    df["s_mm"] = s_all - s0
    df["n_mm"] = (df[["x", "y"]].values - c) @ n
    ev = []
    for k, (i0, i1) in enumerate(iv):
        seg = df.iloc[i0:i1 + 1]
        ev.append(dict(layer=k, t_on=float(t[i0]), t_off=float(t[i1]), arc_s=float(t[i1] - t[i0]),
                       s_start=float(seg.s_mm.iloc[0]), s_end=float(seg.s_mm.iloc[-1]),
                       lateral_sd_mm=float(seg.n_mm.std()), z_robot_mm=float(seg.z.median()),
                       I_mean=float(seg.Welding_Current.mean()), U_mean=float(seg.Welding_Voltage.mean()),
                       P_mean=float((seg.Welding_Current * seg.Welding_Voltage).mean()),
                       wfs_mean=float(seg.Wire_Speed.mean()), v_tcp_median=float(seg.TCP_SPEED.median())))
    gaps = [ev[k + 1]["t_on"] - ev[k]["t_off"] for k in range(len(ev) - 1)]
    dts = np.diff(t)
    pauses = [dict(t_start=float(t[i]), length_s=float(dts[i])) for i in np.nonzero(dts > 5.0)[0]]
    build_end = ev[-1]["t_off"]
    # thermocouples: per-bin means of raw samples, no interpolation
    tg = np.arange(0.0, np.floor(t[-1]) + 1.0, 1.0)
    b = np.floor(t + 0.5).astype(int)
    cnt = np.bincount(b, minlength=len(tg))[: len(tg)]
    tc = pd.DataFrame({"t": tg, "n_raw": cnt})
    for i, col in enumerate(TC, 1):
        s = np.bincount(b, weights=df[col].values, minlength=len(tg))[: len(tg)]
        with np.errstate(invalid="ignore", divide="ignore"):
            tc[f"TC{i}_degC"] = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    meta = dict(wall=a.wall, prep_version=2, source=os.path.relpath(src, a.root), source_md5=md5(src),
                n_samples=int(len(df)), duration_s=float(t[-1]), sample_dt_median_s=float(np.median(dts)),
                logging_pauses_gt5s=pauses, n_pauses_during_build=int(sum(p["t_start"] < build_end for p in pauses)),
                n_pauses_in_eval_window=int(sum(p["t_start"] < build_end + 1200.0 for p in pauses)),
                arc_rule=dict(v_weld_mm_s=[V_WELD_LO, V_WELD_HI], min_arc_s=MIN_ARC_S, min_live_current_values=MIN_LIVE_VALUES),
                rejected_weld_speed_runs=[dict(t_on=float(t[i0]), t_off=float(t[i1]), z_mm=float(df.z.iloc[i0:i1 + 1].median()))
                                          for i0, i1 in rej],
                n_layers_detected=len(ev), build_end_s=float(build_end),
                wall_axis_unit_xy=u.tolist(), wall_axis_origin_xy_mm=(c + s0 * u).tolist(),
                gap_mean_s=float(np.mean(gaps)) if gaps else None, gap_sd_s=float(np.std(gaps)) if gaps else None,
                arc_mean_s=float(np.mean([e["arc_s"] for e in ev])),
                # initial temperature: mean of the first 20 raw samples of TC1-3 (as v1)
                TC_initial_degC=[float(df[c_].iloc[:20].mean()) for c_ in TC],
                tc_bins_total=int(len(tg)), tc_bins_measured=int((cnt > 0).sum()),
                events=ev)
    os.makedirs(a.out, exist_ok=True)
    json.dump(meta, open(os.path.join(a.out, f"{a.wall}_events.json"), "w"), indent=1)
    keep = np.zeros(len(df), bool)
    for i0, i1 in iv:
        keep[max(0, i0 - 40):i1 + 41] = True
    df.loc[keep, ["t", "s_mm", "n_mm", "z", "Welding_Voltage", "Welding_Current", "Wire_Speed", "TCP_SPEED"]].to_csv(
        os.path.join(a.out, f"{a.wall}_weld.csv.gz"), index=False, float_format="%.6f")
    tc.to_csv(os.path.join(a.out, f"{a.wall}_tc_1Hz.csv"), index=False, float_format="%.3f")
    print(f"{a.wall}: {len(ev)} layers, arc {meta['arc_mean_s']:.2f} s, gap {meta['gap_mean_s']:.1f}±{meta['gap_sd_s']:.2f} s, "
          f"build end {build_end:.0f} s, pauses during build {meta['n_pauses_during_build']}, "
          f"in eval window {meta['n_pauses_in_eval_window']}, rejected runs {len(rej)}, "
          f"TC bins measured {meta['tc_bins_measured']}/{meta['tc_bins_total']}")


if __name__ == "__main__":
    main()
