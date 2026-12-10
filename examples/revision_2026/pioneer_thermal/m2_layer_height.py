"""Phase D: frozen transfer of the M1 temperature-dependent layer-height law to PIONEER M2 (ER110SG).

Two steps, run separately (PREREGISTRATION_REVISION.md section 4):

  predict   needs only model output (M2 thermal fields); writes results_m2/predictions_m2.csv and its
            sha256. Run and commit BEFORE the M2 measurements are revealed.
  evaluate  reads the predictions plus the reveal output
            (datasets/pioneer_waam/holdout_revealed_m2/M2_manual_measurements.csv, written only by
            datasets/_scripts/pioneer_m2_reveal_holdout.py after the preregistration commit), checks the
            prediction file hash, and scores.

Models (all use BeadModel.from_process with the M2 AML process; bead area is the same as M1 because
wire feed, wire diameter, travel speed and deposition efficiency are the same):
  const_default  layer_height_wall() with the bead's own width (v0.12 default)
  const_cad      layer_height_wall(0.005), the CAD wall width
  Tlaw_strict    width w_ref = 5.361826542 mm held at T_ref = 306.830 C (M1_60, frozen-default thermal
                 model) scaled by sqrt((Ts - T_ref)/(Ts - T)), Ts = 1750 K, T = M2 wall's mean landing
                 temperature; nothing taken from M2 measurements
  Tlaw_1pt       same form; w_ref and T_ref re-anchored on M2_60 (its measured layer height and its model
                 landing temperature); scored on the other five walls only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "validation_pioneer_extra"))
from layer_height import landing  # noqa: E402  (unchanged M1 extraction: central 100 mm, layers 2..n)

from openwaam import Process  # noqa: E402
from openwaam.robot import BeadModel  # noqa: E402
from openwaam.robot.bead import interlayer_width_factor  # noqa: E402

WALLS = ["M2_0", "M2_30", "M2_60", "M2_90", "M2_120", "M2_240"]
W_REF_M1 = 5.361826542176936e-3       # m, examples/validation_pioneer_extra/results/layer_height_interlayer.json
T_REF_M1_C = 306.8299                 # C, M1_60 landing temperature, frozen-default thermal model (2 mm, A)
T_SOLIDUS_K = 1750.0                  # ER70S-6 table, used as the declared ER110SG proxy
PROC_M2 = Process(current=137.0, voltage=14.1, wire_feed_speed=4.0 / 60.0, wire_diameter=1.2e-3, travel_speed=10e-3)
OUT = os.path.join(HERE, "results_m2")
REVEALED = os.path.join(HERE, "..", "..", "..", "..", "datasets", "pioneer_waam", "holdout_revealed_m2",
                        "M2_manual_measurements.csv")


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def h_tlaw(bead, w_ref, T_ref_K, T_K):
    return bead.area / (0.9 * w_ref * interlayer_width_factor(T_K, T_ref_K, T_SOLIDUS_K))


def predict(fields_dir, tag):
    bead = BeadModel.from_process(PROC_M2)
    rows = []
    for w in WALLS:
        f = os.path.join(fields_dir, f"{w}_A_v2mm_eff0.8_hb200{tag}_fields.npz")
        Tl = landing(f)[0]
        rows.append(dict(wall=w, dwell_s=float(w.split("_")[1]), landing_temperature_model_C=Tl,
                         h_const_default_mm=bead.layer_height_wall() * 1e3,
                         h_const_cad_mm=bead.layer_height_wall(0.005) * 1e3,
                         h_Tlaw_strict_mm=h_tlaw(bead, W_REF_M1, T_REF_M1_C + 273.15, Tl + 273.15) * 1e3,
                         fields_file=os.path.basename(f), fields_sha256=sha256(f)))
    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"predictions_m2{tag}.csv")
    d.to_csv(p, index=False, float_format="%.6f")
    json.dump(dict(file=os.path.basename(p), sha256=sha256(p), bead_area_mm2=bead.area * 1e6, w_ref_mm=W_REF_M1 * 1e3,
                   T_ref_C=T_REF_M1_C, T_solidus_K=T_SOLIDUS_K), open(p + ".sha256.json", "w"), indent=1)
    print(d.drop(columns=["fields_sha256"]).round(4).to_string())


def evaluate(tag):
    p = os.path.join(OUT, f"predictions_m2{tag}.csv")
    rec = json.load(open(p + ".sha256.json"))
    if sha256(p) != rec["sha256"]:
        raise SystemExit("prediction file changed after it was recorded")
    d = pd.read_csv(p)
    meas = pd.read_csv(REVEALED)
    d = d.merge(meas[["wall", "avg_layer_height_mm", "n_layers"]], on="wall", how="left")
    bead = BeadModel.from_process(PROC_M2)
    i = d.index[d.wall == "M2_60"][0]
    h60 = d.avg_layer_height_mm[i] * 1e-3
    T60 = d.landing_temperature_model_C[i] + 273.15
    w_ref_m2 = bead.area / (0.9 * h60)
    d["h_Tlaw_1pt_mm"] = [h_tlaw(bead, w_ref_m2, T60, t + 273.15) * 1e3 for t in d.landing_temperature_model_C]
    for c in ("h_const_default_mm", "h_const_cad_mm", "h_Tlaw_strict_mm", "h_Tlaw_1pt_mm"):
        d["err_" + c[2:-3]] = d[c] - d.avg_layer_height_mm
    ok = d.avg_layer_height_mm.notna()
    held = ok & (d.wall != "M2_60")
    mae = lambda c, m: float(d.loc[m, c].abs().mean())
    res = dict(n_walls=int(ok.sum()), w_ref_M2_mm=w_ref_m2 * 1e3,
               MAE_all_mm={k: mae("err_" + k, ok) for k in ("const_default", "const_cad", "Tlaw_strict")},
               MAE_heldout5_mm={k: mae("err_" + k, held) for k in ("const_default", "const_cad", "Tlaw_strict", "Tlaw_1pt")})
    wins = int((d.loc[ok, "err_Tlaw_strict"].abs() < d.loc[ok, "err_const_default"].abs()).sum())
    red_strict = 1 - res["MAE_all_mm"]["Tlaw_strict"] / res["MAE_all_mm"]["const_default"]
    red_1pt = 1 - res["MAE_heldout5_mm"]["Tlaw_1pt"] / res["MAE_heldout5_mm"]["const_default"]
    need = int(np.ceil(5 / 6 * ok.sum()))  # 5 of 6 (4 of 5 if a wall is unavailable)
    res.update(strict_wins=wins, strict_wins_required=need, strict_pooled_reduction=red_strict,
               strict_success=bool(wins >= need and red_strict >= 0.25),
               onepoint_pooled_reduction=red_1pt, onepoint_success=bool(red_1pt >= 0.50),
               excluding_M2_90=dict(
                   strict_MAE_mm=mae("err_Tlaw_strict", ok & (d.wall != "M2_90")),
                   default_MAE_mm=mae("err_const_default", ok & (d.wall != "M2_90")),
                   onepoint_MAE_mm=mae("err_Tlaw_1pt", held & (d.wall != "M2_90"))))
    d.to_csv(os.path.join(OUT, f"evaluation_m2{tag}.csv"), index=False, float_format="%.5f")
    json.dump(res, open(os.path.join(OUT, f"evaluation_m2{tag}.json"), "w"), indent=1)
    print(d.drop(columns=["fields_sha256", "fields_file"]).round(4).to_string())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["predict", "evaluate"])
    ap.add_argument("--fields-dir", default=os.path.join(HERE, "runs", "m2"))
    ap.add_argument("--tag", default="", help="'' for the primary analysis, e.g. _k0.8 for the conductivity sensitivity")
    a = ap.parse_args()
    predict(a.fields_dir, a.tag) if a.step == "predict" else evaluate(a.tag)
