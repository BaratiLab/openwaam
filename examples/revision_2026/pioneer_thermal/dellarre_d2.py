"""Phase D2: frozen, reference-width-free test of the temperature-dependent width law on the
Dellarre et al. aluminium walls (Grenoble, CMT, idle 2 s vs 30 s). PREREGISTRATION_REVISION.md, amendment 3.

Steps, run separately:
  run       thermal simulation of one wall at one arc power (model output only)
  predict   reads the model fields of both walls at each power of the band, writes
            results_d2/predictions_d2.csv and its sha256. Commit BEFORE the reveal.
  evaluate  reads the predictions and the revealed width.csv/height.csv
            (datasets/dellarre_grenoble_al_walls/holdout_revealed/, written only by
            datasets/_scripts/dellarre_reveal_holdout.py) and scores.

Process inputs (Dellarre et al. 2023, IJAMT 127:625, section 2.2.1 and Table 1): AlMg3Cr 1.2 mm wire,
Fronius CMT synergic line 875, wall 150 mm, 44 layers (2 base layers at TS 30 cm/min and WFS 5 m/min,
then 42 layers at TS 40 cm/min and WFS 4 m/min), zigzag, delta z 2.3 mm, idle 2 or 30 s; plate
250 x 250 x 5 mm AlMg3 at 60 C; 2 preheating beads on each side of the wall at 20 mm (TS 30 cm/min,
WFS 6.1 m/min). Not reported, declared here: arc power (band, see POWER_BAND_W), idle between the
side beads and base layers (2 s), ambient 20 C, material table Al-5356 standing in for AlMg3Cr.
Thermal model settings are the frozen OpenWAAM defaults (efficiency 0.8, h_base 200, h_conv 15, pool
conductivity factor 3), not the PIONEER calibration, which is specific to a steel plate on its fixture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel
from openwaam.robot.bead import interlayer_width_factor
from openwaam.robot.trajectory import Trajectory

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_RUNS = os.path.join(HERE, "runs", "d2")
OUT = os.path.join(HERE, "results_d2")
DS = os.path.join(HERE, "..", "..", "..", "..", "datasets", "dellarre_grenoble_al_walls")
REVEALED = os.path.join(DS, "holdout_revealed")

L = 0.150; LH = 2.3e-3; N_BASE = 2; N_WALL = 42
TS = 0.40 / 60; TS_BASE = 0.30 / 60
WFS = 4.0 / 60; WFS_BASE = 5.0 / 60; WFS_SIDE = 6.1 / 60
SIDE_Y = 0.020; GAP = 2.0
VOLT = 14.0                        # nominal; only the product V*I (the arc power) enters the model
POWER_BAND_W = (1000.0, 1400.0, 1800.0)
MATERIAL = "Al-5356"
T_PLATE = 333.15; T_AMB = 293.15
WALLS = {"idle2": 2.0, "idle30": 30.0}
WINDOW = (10, 42)                  # wall layers 10..42 (1-based among the 42 wall layers): steady part
X_CENTRAL = 0.100                  # central 100 mm of the 150 mm wall


def process(P):
    return Process(current=P / VOLT, voltage=VOLT, efficiency=0.8, wire_feed_speed=WFS, wire_diameter=1.2e-3,
                   travel_speed=TS)


def trajectory(idle):
    """Side beads (layer 0, on the plate), 2 base layers, 42 wall layers; zigzag; power multiplier per pass
    proportional to the wire feed (CMT synergic lines scale power with WFS)."""
    rows, t = [], 0.0
    def pas(x0, x1, y, z, v, layer, mult, pause):
        nonlocal t
        n = max(2, int(round(abs(x1 - x0) / 1e-3)) + 1)
        xs = np.linspace(x0, x1, n)
        for i, x in enumerate(xs):
            rows.append((t + i * 1e-3 / v, (x, y, z), i < n - 1, layer, mult))
        t = rows[-1][0] + pause
    for y in (-SIDE_Y, -SIDE_Y, SIDE_Y, SIDE_Y):
        pas(0.0, L, y, LH, TS_BASE, 0, WFS_SIDE / WFS, GAP)
    for k in range(N_BASE):
        a, b = (0.0, L) if k % 2 == 0 else (L, 0.0)
        pas(a, b, 0.0, (k + 1) * LH, TS_BASE, k, WFS_BASE / WFS, GAP)
    for j in range(N_WALL):
        k = N_BASE + j
        a, b = (0.0, L) if k % 2 == 0 else (L, 0.0)
        pas(a, b, 0.0, (k + 1) * LH, TS, k, 1.0, idle)
    t_arr = np.array([r[0] for r in rows]); pos = np.array([r[1] for r in rows])
    keep = np.r_[np.diff(t_arr) > 1e-9, True]
    return Trajectory(t=t_arr[keep], pos=pos[keep], arc=np.array([r[2] for r in rows])[keep],
                      layer=np.array([r[3] for r in rows])[keep], power=np.array([r[4] for r in rows])[keep])


def tag(wall, P, voxel):
    return f"{wall}_P{P:g}_v{voxel*1e3:g}mm"


def run(wall, P, voxel):
    proc = process(P)
    bead = BeadModel.from_process(proc)
    tr = trajectory(WALLS[wall])
    cfg = ThermalConfig(voxel=voxel, substrate_thickness=5e-3, substrate_size=(0.25, 0.25), T_ambient=T_AMB,
                        T_substrate=T_PLATE, h_conv=15.0, h_base=200.0, pool_conductivity_factor=3.0,
                        monitor_dt=1.0, final_cooling=0.0, interpass_temperature=None)
    m = ThermalModel(get_material(MATERIAL), proc, tr, bead.width, LH, cfg)
    tw = time.time()
    m.run(t_end=float(tr.t[-1]), verbose=False)
    os.makedirs(OUT_RUNS, exist_ok=True)
    tg = tag(wall, P, voxel)
    f = m.fields()
    np.savez_compressed(os.path.join(OUT_RUNS, tg + "_fields.npz"), **{k: np.asarray(v) for k, v in f.items()})
    rev = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump(dict(wall=wall, idle_s=WALLS[wall], arc_power_W=P, voxel=voxel, bead_width_model_m=bead.width,
                   bead_area_model_m2=bead.area, grid=[m.nx, m.ny, m.nz], dt=m.dt, wall_clock_s=time.time() - tw,
                   git_rev=rev, build_time_s=float(tr.t[-1])), open(os.path.join(OUT_RUNS, tg + ".json"), "w"), indent=1)
    print(f"{tg}: {m.nx}x{m.ny}x{m.nz} wall-clock {time.time() - tw:.0f} s", flush=True)


def landing_per_layer(fields):
    """Mean landing temperature (K) of the cells of each wall layer in the central 100 mm."""
    d = np.load(fields)
    b, lay, lt, x = d["born"], d["layer"], d["landing_temperature"], d["x"]
    xs = x[b.any(axis=(1, 2))]
    xc = 0.5 * (xs.min() + xs.max())
    cen = (np.abs(x - xc) < 0.5 * X_CENTRAL)[:, None, None]
    out = {}
    for j in range(1, N_WALL + 1):
        s = b & cen & (lay == N_BASE + j - 1)
        out[j] = float(np.nanmean(lt[s])) if s.any() else np.nan
    return out


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def predict(voxel):
    Ts = get_material(MATERIAL).T_solidus
    rows = []
    for P in POWER_BAND_W:
        T = {w: landing_per_layer(os.path.join(OUT_RUNS, tag(w, P, voxel) + "_fields.npz")) for w in WALLS}
        Tm = {w: float(np.nanmean([T[w][j] for j in range(WINDOW[0], WINDOW[1] + 1)])) for w in WALLS}
        inside = all(Tm[w] < Ts for w in WALLS)
        # width ratio w(idle2)/w(idle30) = factor(T2; Tref=T30); layer-height ratio is its inverse (same bead area)
        Rw = interlayer_width_factor(Tm["idle2"], Tm["idle30"], Ts) if inside else np.nan
        row = dict(arc_power_W=P, T_land_idle2_C=Tm["idle2"] - 273.15, T_land_idle30_C=Tm["idle30"] - 273.15,
                   T_solidus_K=Ts, law_in_domain=inside, width_ratio_pred=Rw, layer_height_ratio_pred=1 / Rw)
        for w in WALLS:
            for j in range(WINDOW[0], WINDOW[1] + 1):
                row[f"{w}_L{j}_T_C"] = T[w][j] - 273.15
        rows.append(row)
    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "predictions_d2.csv")
    d.to_csv(p, index=False, float_format="%.6f")
    json.dump(dict(file=os.path.basename(p), sha256=sha256(p), voxel=voxel,
                   fields={tag(w, P, voxel): sha256(os.path.join(OUT_RUNS, tag(w, P, voxel) + "_fields.npz"))
                           for P in POWER_BAND_W for w in WALLS}), open(p + ".sha256.json", "w"), indent=1)
    print(d[["arc_power_W", "T_land_idle2_C", "T_land_idle30_C", "law_in_domain", "width_ratio_pred",
             "layer_height_ratio_pred"]].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "predict"])
    ap.add_argument("--wall", choices=list(WALLS))
    ap.add_argument("--power", type=float)
    ap.add_argument("--voxel", type=float, default=2e-3)
    a = ap.parse_args()
    run(a.wall, a.power, a.voxel) if a.step == "run" else predict(a.voxel)
