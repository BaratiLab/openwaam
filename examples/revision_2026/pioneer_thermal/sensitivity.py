"""Pre-specified sensitivities (PREREGISTRATION_REVISION.md section 1 'Probe offsets recorded for sensitivity'
and section 4 'Pre-specified secondary analysis'). Neither decides any primary outcome.

  probes   phase C metrics and decisions recomputed at every recorded probe offset (existing 2 mm runs)
  m2cal    M1_60 (variant A) and the six M2 walls re-run with each mapping's frozen (eta, h_base);
           T_ref and w_ref refitted on M1_60 only (M1 measured layer height); M2 predicted again and scored
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign as C  # noqa: E402
import metrics as M  # noqa: E402

RES = os.path.join(HERE, "results")
FP = json.load(open(os.path.join(RES, "frozen_params.json")))
OFFSETS = {"V": ["V", "V_y-2", "V_y+2", "V_x-10", "V_x+10", "V_z+2", "V_z-2"],
           "S": ["S", "S_y-2", "S_y+2", "S_x-10", "S_x+10"]}


def probes():
    rows, dec = [], {}
    for p in ("V", "S"):
        eff, hb = FP[p]["efficiency"], FP[p]["h_base"]
        for probe in OFFSETS[p]:
            per = {}
            for w in C.HELDOUT:
                for v in "ABCD":
                    f = os.path.join(HERE, "runs", "heldout", C.tag(w, v, 2e-3, eff, hb) + ".csv")
                    r = M.evaluate(w, f, probe)
                    per.setdefault(w, {})[v] = r
                    rows.append(dict(mapping=p, probe=probe, wall=w, variant=v, J=r["J"], MAE_peak_K=r["MAE_peak_K"],
                                     MAE_pre_K=r["MAE_pre_K"], RMSE_cool_K=r["RMSE_cool_K"]))
            ben, n = M.replay_beneficial(per)
            eq, _ = M.b_c_equivalent(per)
            dec[probe] = dict(replay_materially_beneficial=ben, walls_meeting_replay_rule=n, B_C_equivalent_all_walls=eq)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "sensitivity_probe_offsets.csv"), index=False, float_format="%.4f")
    json.dump(dec, open(os.path.join(RES, "sensitivity_probe_offsets_decisions.json"), "w"), indent=1)
    print(t.groupby(["mapping", "probe", "variant"]).J.mean().unstack().round(2).to_string())
    print(json.dumps(dec, indent=1))


def _run(args):
    import run_thermal as R
    w, eff, hb, out = args
    tag = f"{w}_A_v2mm_eff{eff:g}_hb{hb:g}"
    if not os.path.exists(os.path.join(out, tag + "_fields.npz")):
        R.run(w, "A", eff, hb, 2e-3, out, save_fields=True)
    return os.path.join(out, tag + "_fields.npz")


def m2cal():
    import m2_layer_height as L
    from openwaam import Process
    from openwaam.robot import BeadModel
    out = os.path.join(HERE, "runs", "m2cal")
    jobs = [(w, FP[p]["efficiency"], FP[p]["h_base"], out) for p in ("V", "S") for w in ["M1_60"] + L.WALLS]
    os.environ.setdefault("NUMBA_NUM_THREADS", "4")
    with ProcessPoolExecutor(len(jobs)) as ex:
        files = list(ex.map(_run, jobs))
    F = {(j[0], j[1], j[2]): f for j, f in zip(jobs, files)}
    lh = pd.read_csv(os.path.join(HERE, "..", "..", "validation_pioneer_extra", "results", "layer_height.csv"))
    h_ref = float(lh.loc[lh.wall == "M1_60", "layer_height_measured_mm"].iloc[0]) * 1e-3
    bead = BeadModel.from_process(Process(current=131.0, voltage=13.4, wire_feed_speed=4.0 / 60, wire_diameter=1.2e-3,
                                          travel_speed=0.010))
    meas = pd.read_csv(L.REVEALED).set_index("wall")
    res, rows = {}, []
    for p in ("V", "S"):
        eff, hb = FP[p]["efficiency"], FP[p]["h_base"]
        T_ref = L.landing(F[("M1_60", eff, hb)])[0] + 273.15
        w_ref = bead.area / (0.9 * h_ref)
        err, err_def = [], []
        for w in L.WALLS:
            Tl = L.landing(F[(w, eff, hb)])[0] + 273.15
            h = L.h_tlaw(bead, w_ref, T_ref, Tl) * 1e3
            hm = float(meas.loc[w, "avg_layer_height_mm"])
            err.append(h - hm); err_def.append(bead.layer_height_wall() * 1e3 - hm)
            rows.append(dict(mapping=p, wall=w, landing_C=Tl - 273.15, h_pred_mm=h, h_meas_mm=hm, err_mm=h - hm))
        res[p] = dict(efficiency=eff, h_base=hb, T_ref_C=T_ref - 273.15, w_ref_mm=w_ref * 1e3,
                      MAE_mm=float(np.mean(np.abs(err))), MAE_const_default_mm=float(np.mean(np.abs(err_def))),
                      wins_vs_default=int(sum(abs(a) < abs(b) for a, b in zip(err, err_def))))
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "results_m2", "sensitivity_m2_calibrated.csv"), index=False, float_format="%.4f")
    json.dump(res, open(os.path.join(HERE, "results_m2", "sensitivity_m2_calibrated.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"probes": probes, "m2cal": m2cal}[sys.argv[1]]()
