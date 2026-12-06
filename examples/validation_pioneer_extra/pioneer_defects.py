"""OpenWAAM defect map of the PIONEER M1 walls against the radiographic test (RT) results.

Thermal fields: pioneer_timing.py --variant A --voxel 2e-3 --save-fields (nominal timing, frozen
thermal settings). Defect map: openwaam.defects.defect_map with the default criteria (0.13: lack
of fusion judged at the shared face, gas entrapment off; the 0.12 results are in results/v0.12/). Nothing
fitted. RT: AIMEN report 1162926 (ISO 17636-1, acceptance ISO 10675-1 level 1, ISO 5817 B),
indication codes 2 porosity, 3 grouped porosity.
"""
import argparse, json, os
import numpy as np
from openwaam.defects import defect_map

HERE = os.path.dirname(os.path.abspath(__file__))
RT = {  # wall: (result, indication codes, RT thickness mm, location of indications read from the sketch)
    "M1_0": ("rejected", "2, 3", 9.0, "many, in a band along one long edge (the wavy, top edge), most of the length"),
    "M1_30": ("accepted", "none", 7.0, "none"),
    "M1_60": ("accepted", "2", 6.5, "isolated, few"),
    "M1_90": ("accepted", "2", 6.5, "isolated, few"),
    "M1_120": ("accepted", "2", 6.5, "isolated, few"),
    "M1_240": ("rejected", "2, 3", 6.5, "isolated plus a group; no band"),
}


def analyse(path):
    f = dict(np.load(path))
    for k in ("T_solidus", "T_liquidus", "T_boil", "T_critical"):
        f[k] = float(f[k])
    dm = defect_map(f)
    s = dm.summary()
    born = f["born"]
    por = dm.kind >= 2
    lof = (dm.kind == 1) | (dm.kind == 3)
    nl = int(f["layer"][born].max()) + 1
    by_layer = [float(por[born & (f["layer"] == k)].mean()) for k in range(nl)]
    rate = f["cooling_rate"][born]
    tp = f["peak_temperature"][born]
    return dict(file=os.path.basename(path), voxels=int(born.sum()), voxel_mm=[float(v * 1e3) for v in f["d"]],
                porosity_fraction=float(s["porosity"]["fraction"]), porosity_regions=int(s["porosity"]["regions"]),
                lack_of_fusion_fraction=float(s["lack_of_fusion"]["fraction"]), lack_of_fusion_regions=int(s["lack_of_fusion"]["regions"]),
                porosity_fraction_by_layer=by_layer,
                porosity_fraction_top5_layers=float(por[born & (f["layer"] >= nl - 5)].mean()),
                porosity_fraction_rest=float(por[born & (f["layer"] < nl - 5)].mean()),
                cooling_rate_K_s_median=float(np.nanmedian(rate)), cooling_rate_K_s_p95=float(np.nanpercentile(rate, 95)),
                peak_over_boil_max=float(np.nanmax(tp) / f["T_boil"]),
                causes=sorted({r["cause"] for r in dm.regions if r["type"] == "porosity"}),
                lof_causes=sorted({r["cause"] for r in dm.regions if r["type"] == "lack_of_fusion"})), dm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields-dir", default=os.path.join(HERE, "..", "validation_pioneer_timing", "results_fields"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    res = {}
    for w in RT:
        r, dm = analyse(os.path.join(a.fields_dir, f"{w}_A_v2mm_L32_fields.npz"))
        r["rt_result"], r["rt_indications"], r["rt_thickness_mm"], r["rt_location"] = RT[w]
        res[w] = r
        dm.plot(os.path.join(a.out, f"defect_map_{w}.png"), title=f"{w}: OpenWAAM defect map (2 mm, 0.13 defaults); RT {RT[w][0]}")
        print(f"{w}: porosity {100*r['porosity_fraction']:.2f} % ({r['porosity_regions']} regions; top 5 layers {100*r['porosity_fraction_top5_layers']:.1f} %, "
              f"rest {100*r['porosity_fraction_rest']:.2f} %), LoF {100*r['lack_of_fusion_fraction']:.2f} %, cooling median {r['cooling_rate_K_s_median']:.0f} K/s, "
              f"p95 {r['cooling_rate_K_s_p95']:.0f}, Tpeak/Tboil {r['peak_over_boil_max']:.2f}, causes {r['causes']} | RT {r['rt_result']} ({r['rt_indications']})", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "defect_map_vs_rt.json"), "w"), indent=1)
