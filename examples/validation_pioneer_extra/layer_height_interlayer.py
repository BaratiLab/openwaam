"""Layer height against dwell with the 0.13 interlayer-temperature width scaling (BeadModel.layer_height_wall).

The bead model's width is scaled by sqrt((T_s - T_ref) / (T_s - T)) (Rosenthal; exponent not fitted), with T
the model's mean landing temperature of each wall (results/layer_height.csv, frozen thermal settings, 2 mm).
One number is calibrated: the wall width at the reference wall's landing temperature, chosen so that the
reference wall's layer height is reproduced. Two splits are reported:
  - reference M1_60 (the wall used for the thermal post-hoc fit), the other five held out;
  - leave one out: each wall predicted from a width set on each of the other five, averaged.
Uncalibrated (0.12) values are listed for comparison. All six walls were seen before this model was chosen.
"""
import json
import os

import numpy as np
import pandas as pd

from openwaam import Process, get_material
from openwaam.robot import BeadModel

HERE = os.path.dirname(os.path.abspath(__file__))
PROC = Process(current=131.0, voltage=13.4, wire_feed_speed=4.0 / 60.0, wire_diameter=1.2e-3, travel_speed=10e-3)


def predict(bead, Ts, T, T_ref, h_ref):
    w_ref = bead.area / (0.9 * h_ref)          # wall width that reproduces the reference wall
    return np.array([bead.layer_height_wall(w_ref, t, T_ref, Ts) for t in T])


def main():
    d = pd.read_csv(os.path.join(HERE, "results", "layer_height.csv"))
    Ts = get_material("ER70S-6").T_solidus
    bead = BeadModel.from_process(PROC)
    T = d.landing_temperature_model_C.values + 273.15
    h = d.layer_height_measured_mm.values * 1e-3
    i = int(np.where(d.wall == "M1_60")[0][0])
    ref = predict(bead, Ts, T, T[i], h[i])
    loo = np.array([np.mean([predict(bead, Ts, T[[k]], T[j], h[j])[0] for j in range(len(d)) if j != k]) for k in range(len(d))])
    d["layer_height_model_v012_mm"] = bead.layer_height_wall() * 1e3
    d["layer_height_interlayer_ref_M1_60_mm"] = ref * 1e3
    d["layer_height_interlayer_leave_one_out_mm"] = loo * 1e3
    held = d.wall != "M1_60"
    err = lambda c, m=slice(None): float(np.mean(np.abs(d[c][m] - d.layer_height_measured_mm[m])))
    out = dict(T_solidus_K=Ts, reference_wall="M1_60",
               MAE_mm=dict(v012_all=err("layer_height_model_v012_mm"), v012_held_out=err("layer_height_model_v012_mm", held),
                           interlayer_ref_M1_60_held_out=err("layer_height_interlayer_ref_M1_60_mm", held),
                           interlayer_leave_one_out=err("layer_height_interlayer_leave_one_out_mm")),
               max_abs_error_held_out_mm=float(np.max(np.abs(d.layer_height_interlayer_ref_M1_60_mm[held] - d.layer_height_measured_mm[held]))),
               calibrated_wall_width_mm=float(bead.area / (0.9 * h[i]) * 1e3),
               note="landing temperature from the frozen-settings thermal model (40-85 K too cold at the plate thermocouple)")
    d[["wall", "dwell_s", "landing_temperature_model_C", "layer_height_measured_mm", "layer_height_model_v012_mm",
       "layer_height_interlayer_ref_M1_60_mm", "layer_height_interlayer_leave_one_out_mm"]].to_csv(
        os.path.join(HERE, "results", "layer_height_interlayer.csv"), index=False, float_format="%.4f")
    json.dump(out, open(os.path.join(HERE, "results", "layer_height_interlayer.json"), "w"), indent=1)
    print(d[["wall", "landing_temperature_model_C", "layer_height_measured_mm", "layer_height_model_v012_mm",
             "layer_height_interlayer_ref_M1_60_mm", "layer_height_interlayer_leave_one_out_mm"]].round(3).to_string())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
