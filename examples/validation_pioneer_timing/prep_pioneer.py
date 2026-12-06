"""Preprocess PIONEER open WAAM repository (Zenodo 10.5281/zenodo.17608626) monitoring
files for the timing benchmark.

Reads the production-monitoring file of one ER70S6 (M1) wall, converts it to a common
table, detects arc-on intervals from the welding current, projects the robot TCP onto
the wall axis and writes small processed files next to this script (data/<wall>_*.csv,
data/<wall>_events.json). The raw archives are not modified and are not copied.

Usage:
    python prep_pioneer.py --root /path/to/pioneer_extracted --wall M1_30

Raw file locations inside the extracted archive "4. PRODUCTION MONITORING.zip":
    M1/M1_30/03_CombinedFiles/05_CombinedFile.csv (CSV) or 05_CombinedFile_<dwell>.vtk
Units (from the column names and values): timestamp in s (UNIX), robot position in mm
(robot base frame), TCP_SPEED in mm/s, Welding_Voltage in V, Welding_Current in A,
Wire_Speed in m/min, Thermocouple1-8 in degC. Thermocouple4 reads a constant 1372
(open circuit) and 5-8 read 0: only 1-3 are used.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ARC_ON_CURRENT = 20.0      # A; arc considered on above this current
MIN_ARC_S = 2.0            # s; shorter arc-on intervals are ignored (none occur in the clean walls)

COLS = ["Welding_Voltage", "Welding_Current", "Wire_Speed", "TCP_SPEED",
        "Thermocouple1", "Thermocouple2", "Thermocouple3"]


def load_monitor(root, wall):
    d = os.path.join(root, "4. PRODUCTION MONITORING", wall.split("_")[0], wall, "03_CombinedFiles")
    csv = glob.glob(os.path.join(d, "*.csv"))
    if csv:
        df = pd.read_csv(csv[0])
        df = df.rename(columns={"x": "x", "y": "y", "z": "z"})
        src = csv[0]
    else:
        import pyvista as pv
        src = glob.glob(os.path.join(d, "*.vtk"))[0]
        m = pv.read(src)
        df = pd.DataFrame({k: np.asarray(m.point_data[k]) for k in m.point_data.keys()})
        df[["x", "y", "z"]] = np.asarray(m.points)
    df = df.sort_values("timestamp*").reset_index(drop=True)
    df["t"] = df["timestamp*"] - df["timestamp*"].iloc[0]
    return df[["t", "x", "y", "z"] + COLS], src


def arc_intervals(t, I):
    on = I > ARC_ON_CURRENT
    e = np.diff(on.astype(int))
    st = list(np.nonzero(e == 1)[0] + 1)
    en = list(np.nonzero(e == -1)[0] + 1)
    if on[0]:
        st = [0] + st
    if on[-1]:
        en = en + [len(on) - 1]
    out = [(a, b) for a, b in zip(st, en) if t[b] - t[a] > MIN_ARC_S]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("PIONEER_ROOT", "."))
    ap.add_argument("--wall", default="M1_30")
    a = ap.parse_args()
    df, src = load_monitor(a.root, a.wall)
    t = df.t.values
    dts = np.diff(t)
    iv = arc_intervals(t, df.Welding_Current.values)
    # wall axis: principal direction of the TCP xy positions while the arc is on
    on_idx = np.concatenate([np.arange(i0, i1) for i0, i1 in iv])
    P = df[["x", "y"]].values[on_idx]
    c = P.mean(0)
    u = np.linalg.svd(P - c, full_matrices=False)[2][0]
    s_all = (df[["x", "y"]].values - c) @ u
    s0 = s_all[on_idx].min()
    if np.median(s_all[on_idx[: len(on_idx) // 64]]) - s0 > 0.5 * np.ptp(s_all[on_idx]):
        u = -u                                # first layer runs towards +s
        s_all = (df[["x", "y"]].values - c) @ u
        s0 = s_all[on_idx].min()
    n = np.array([-u[1], u[0]])
    df["s_mm"] = s_all - s0
    df["n_mm"] = (df[["x", "y"]].values - c) @ n
    ev = []
    for k, (i0, i1) in enumerate(iv):
        seg = df.iloc[i0:i1]
        ev.append(dict(layer=k, t_on=float(t[i0]), t_off=float(t[i1]), arc_s=float(t[i1] - t[i0]),
                       s_start=float(seg.s_mm.iloc[0]), s_end=float(seg.s_mm.iloc[-1]),
                       lateral_sd_mm=float(seg.n_mm.std()), z_robot_mm=float(seg.z.median()),
                       I_mean=float(seg.Welding_Current.mean()), U_mean=float(seg.Welding_Voltage.mean()),
                       P_mean=float((seg.Welding_Current * seg.Welding_Voltage).mean()),
                       wfs_mean=float(seg.Wire_Speed.mean()), v_tcp_median=float(seg.TCP_SPEED.median())))
    gaps = [ev[k + 1]["t_on"] - ev[k]["t_off"] for k in range(len(ev) - 1)]
    meta = dict(wall=a.wall, source=src, n_samples=int(len(df)), duration_s=float(t[-1]),
                sample_dt_median_s=float(np.median(dts)), sample_dt_max_s=float(dts.max()),
                n_layers_detected=len(ev), arc_on_threshold_A=ARC_ON_CURRENT,
                wall_axis_unit_xy=u.tolist(), wall_axis_origin_xy_mm=(c + s0 * u).tolist(),
                gap_mean_s=float(np.mean(gaps)) if gaps else None, gap_sd_s=float(np.std(gaps)) if gaps else None,
                arc_mean_s=float(np.mean([e["arc_s"] for e in ev])),
                TC_initial_degC=[float(df[f"Thermocouple{i}"].iloc[:20].mean()) for i in (1, 2, 3)],
                events=ev)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", f"{a.wall}_events.json"), "w") as f:
        json.dump(meta, f, indent=1)
    # full-rate trajectory/power table only while welding (+-1 s), 1 Hz thermocouple table for all
    keep = np.zeros(len(df), bool)
    for i0, i1 in iv:
        keep[max(0, i0 - 40):i1 + 40] = True
    df.loc[keep, ["t", "s_mm", "n_mm", "z", "Welding_Voltage", "Welding_Current", "Wire_Speed", "TCP_SPEED"]].to_csv(
        os.path.join(HERE, "data", f"{a.wall}_weld.csv.gz"), index=False, float_format="%.6f")
    tg = np.arange(0, t[-1], 1.0)
    tc = pd.DataFrame({"t": tg})
    for i in (1, 2, 3):
        tc[f"TC{i}_degC"] = np.interp(tg, t, df[f"Thermocouple{i}"].values)
    tc.to_csv(os.path.join(HERE, "data", f"{a.wall}_tc_1Hz.csv"), index=False, float_format="%.3f")
    print(json.dumps({k: v for k, v in meta.items() if k != "events"}, indent=1))


if __name__ == "__main__":
    main()
