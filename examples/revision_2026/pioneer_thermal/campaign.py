"""Revision 2026 PIONEER campaign driver: job lists, frozen calibration selection, held-out analysis.

Steps (PREREGISTRATION_REVISION.md sections 2-4):
  python -I campaign.py coarse        # B: 5 x 8 (eff, h_base) grid on M1_60, variant C, 2 mm
  python -I campaign.py local         # B: 3x3 neighbourhoods of the best 3 coarse pairs per mapping
  python -I campaign.py select        # B: writes results/frozen_params.json (commit before 'heldout')
  python -I campaign.py heldout       # C: M1_0/30/90/120/240 x A/B/C/D x {V,S params}, 2 mm; 1 mm for 30, 240
  python -I campaign.py analyze       # C: metrics, paired layer differences, decision rules
  python -I campaign.py m2            # D: M2 thermal fields (A, frozen-default eff 0.8 / h_base 200), + k x 0.8
Jobs run in parallel (--jobs, NUMBA_NUM_THREADS per job via --threads); existing outputs are skipped.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

PY = sys.executable
CAL_WALL = "M1_60"
HELDOUT = ["M1_0", "M1_30", "M1_90", "M1_120", "M1_240"]
FINE_WALLS = ["M1_30", "M1_240"]
ETA = [0.50, 0.60, 0.70, 0.80, 0.90]
HB = [10, 20, 30, 50, 75, 100, 150, 200]
MAPPINGS = ["V", "S"]
D_ETA = 0.025
NONIDENT_FACTOR = 1.10
RES = os.path.join(HERE, "results")


def dh(h):
    return 5.0 if h <= 30 else (10.0 if h <= 100 else 25.0)


def tag(wall, var, vox, eff, hb, extra=""):
    return f"{wall}_{var}_v{vox*1e3:g}mm_eff{eff:g}_hb{hb:g}{extra}"


def run_jobs(jobs, n_jobs, threads):
    def one(j):
        wall, var, vox, eff, hb, out, extra_args, extra = j
        if os.path.exists(os.path.join(out, tag(wall, var, vox, eff, hb, extra) + ".json")):
            return "skip"
        env = dict(os.environ, NUMBA_NUM_THREADS=str(threads), PYTHONWARNINGS="ignore")
        cmd = [PY, "-I", os.path.join(HERE, "run_thermal.py"), "--wall", wall, "--variant", var, "--voxel", str(vox),
               "--eff", f"{eff:g}", "--hbase", f"{hb:g}", "--out", out] + extra_args
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        line = (r.stdout.strip().splitlines() or ["?"])[-1]
        if r.returncode:
            line = f"FAILED {wall} {var} {eff} {hb}: {r.stderr[-500:]}"
        print(line, flush=True)
        return line
    with ThreadPoolExecutor(n_jobs) as ex:
        return list(ex.map(one, jobs))


def calib_table():
    d = os.path.join(HERE, "runs", "calib")
    rows = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".csv"):
            for p in MAPPINGS:
                r = M.evaluate(CAL_WALL, os.path.join(d, f), p)
                rows.append({k: v for k, v in r.items() if not isinstance(v, list)})
    t = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    t.to_csv(os.path.join(RES, "calibration_M1_60.csv"), index=False, float_format="%.4f")
    return t


def local_points(t):
    pts = set()
    for p in MAPPINGS:
        c = t[(t.probe == p) & t.efficiency.round(3).isin(ETA) & t.h_base.isin(HB)].nsmallest(3, "J")
        for eff, hb in zip(c.efficiency, c.h_base):
            for de, s in itertools.product((-D_ETA, 0, D_ETA), (-1, 0, 1)):
                e2, h2 = round(eff + de, 3), hb + s * dh(hb)
                if 0.45 <= e2 <= 0.95 and h2 >= 5:
                    pts.add((e2, h2))
    return sorted(pts)


def select(t):
    out = {}
    for p in MAPPINGS:
        s = t[t.probe == p]
        b = s.loc[s.J.idxmin()]
        near = s[s.J <= NONIDENT_FACTOR * b.J]
        out[p] = dict(efficiency=float(b.efficiency), h_base=float(b.h_base), J=float(b.J),
                      MAE_peak_K=float(b.MAE_peak_K), MAE_pre_K=float(b.MAE_pre_K), RMSE_cool_K=float(b.RMSE_cool_K),
                      near_optimal_set=[(float(e), float(h)) for e, h in zip(near.efficiency, near.h_base)],
                      near_eta_range=[float(near.efficiency.min()), float(near.efficiency.max())],
                      near_hbase_range=[float(near.h_base.min()), float(near.h_base.max())],
                      pathological_nonidentifiability=bool(near.efficiency.min() <= ETA[0] and near.efficiency.max() >= ETA[-1]),
                      n_points_evaluated=int(len(s)))
    json.dump(out, open(os.path.join(RES, "frozen_params.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def heldout_jobs(fp):
    pairs = {(fp[p]["efficiency"], fp[p]["h_base"]) for p in MAPPINGS}
    jobs = []
    for (eff, hb), w, v in itertools.product(sorted(pairs), HELDOUT, "ABCD"):
        jobs.append((w, v, 2e-3, eff, hb, os.path.join(HERE, "runs", "heldout"), [], ""))
    for (eff, hb), w, v in itertools.product(sorted(pairs), FINE_WALLS, "ABCD"):
        jobs.append((w, v, 1e-3, eff, hb, os.path.join(HERE, "runs", "heldout"), [], ""))
    return jobs


def analyze(fp):
    d = os.path.join(HERE, "runs", "heldout")
    rows, per = [], {}
    for p in MAPPINGS:
        eff, hb = fp[p]["efficiency"], fp[p]["h_base"]
        for vox in (2e-3, 1e-3):
            walls = HELDOUT if vox == 2e-3 else FINE_WALLS
            for w in walls:
                for v in "ABCD":
                    f = os.path.join(d, tag(w, v, vox, eff, hb) + ".csv")
                    if not os.path.exists(f):
                        continue
                    r = M.evaluate(w, f, p)
                    r["mapping"] = p
                    per.setdefault((p, vox), {}).setdefault(w, {})[v] = r
                    rows.append({k: v_ for k, v_ in r.items() if not isinstance(v_, list)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "heldout_metrics.csv"), index=False, float_format="%.4f")
    paired, decisions = [], {}
    for (p, vox), walls in per.items():
        for w, dv in walls.items():
            for a, b in (("A", "B"), ("B", "C"), ("A", "C"), ("C", "D")):
                if a in dv and b in dv:
                    for key in ("layer_peak_err_K", "layer_pre_err_K"):
                        m, lo, hi, n = M.paired_layer_diff(dv[a], dv[b], key)
                        paired.append(dict(mapping=p, voxel=vox, wall=w, comparison=f"{a}-{b}", metric=key,
                                           mean_abs_err_reduction_K=m, ci95_lo=lo, ci95_hi=hi, n_layers=n))
        full = {w: dv for w, dv in walls.items() if all(v in dv for v in "ABC")}
        if vox == 2e-3 and len(full) == len(HELDOUT):
            ben, n = M.replay_beneficial(full)
            eq, eqw = M.b_c_equivalent(full)
            decisions[p] = dict(replay_materially_beneficial=ben, walls_meeting_replay_rule=n,
                                B_C_equivalent_all_walls=eq, B_C_equivalent_per_wall=eqw)
    pd.DataFrame(paired).to_csv(os.path.join(RES, "heldout_paired_layer_differences.csv"), index=False, float_format="%.4f")
    json.dump(decisions, open(os.path.join(RES, "heldout_decisions.json"), "w"), indent=1)
    print(t.pivot_table(index=["mapping", "voxel", "wall"], columns="variant",
                        values=["MAE_peak_K", "MAE_pre_K", "MAE_record_K"]).round(1).to_string())
    print(json.dumps(decisions, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["coarse", "local", "select", "heldout", "analyze", "m2"])
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    cal = os.path.join(HERE, "runs", "calib")
    if a.step == "coarse":
        run_jobs([(CAL_WALL, "C", 2e-3, e, h, cal, [], "") for e in ETA for h in HB], a.jobs, a.threads)
        calib_table()
    elif a.step == "local":
        pts = local_points(calib_table())
        print(f"{len(pts)} local points")
        run_jobs([(CAL_WALL, "C", 2e-3, e, h, cal, [], "") for e, h in pts], a.jobs, a.threads)
        calib_table()
    elif a.step == "select":
        select(calib_table())
    elif a.step == "heldout":
        run_jobs(heldout_jobs(json.load(open(os.path.join(RES, "frozen_params.json")))), a.jobs, a.threads)
    elif a.step == "analyze":
        analyze(json.load(open(os.path.join(RES, "frozen_params.json"))))
    elif a.step == "m2":
        m2 = os.path.join(HERE, "runs", "m2")
        walls = ["M2_0", "M2_30", "M2_60", "M2_90", "M2_120", "M2_240"]
        jobs = [(w, "A", 2e-3, 0.8, 200, m2, ["--save-fields"], "") for w in walls]
        jobs += [(w, "A", 2e-3, 0.8, 200, m2, ["--save-fields", "--k-scale", "0.8", "--tag-extra", "_k0.8"], "_k0.8") for w in walls]
        run_jobs(jobs, a.jobs, a.threads)
