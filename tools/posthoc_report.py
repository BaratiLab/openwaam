"""Summarise already opened cases without writing into campaign directories."""
import csv
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openwaam import get_material
from openwaam.robot.bead import interlayer_width_factor
from posthoc_runs import directory, jobs, out

root = Path(__file__).resolve().parents[1]
examples = root / "examples"
thermal = examples / "revision_2026/pioneer_thermal"
paper = root.parent / "OpenWAAM_paper"
trials = (1, 2, 3)


def read(path):
    return json.loads(path.read_text())


def load(family, case):
    return [read(directory((family,case,i)) / "result.json") for i in trials]


def dellarre():
    # Evaluate with the campaign code against the revealed files. Redirect both
    # output paths before calling it, including its duplicate-column sensitivity.
    sys.path.insert(0, str(thermal))
    import dellarre_d2 as d
    import contextlib
    d.OUT = str(out)
    Ts = get_material(d.MATERIAL).T_solidus
    rows = []
    for a,b in zip(load("dellarre","idle2"), load("dellarre","idle30")):
        assert a["power"] == b["power"]
        inside = max(a["T_K"], b["T_K"]) < Ts
        w = interlayer_width_factor(a["T_K"],b["T_K"],Ts) if inside else np.nan
        row = dict(arc_power_W=a["power"], T_land_idle2_C=a["T_K"]-273.15,
                   T_land_idle30_C=b["T_K"]-273.15,T_solidus_K=Ts,law_in_domain=inside,
                   width_ratio_pred=w, layer_height_ratio_pred=1/w)
        for name, data in zip(d.WALLS,(a,b)):
            for j,v in data["layers"].items():
                row[f"{name}_L{j}_T_C"]=v-273.15
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/"predictions_d2.csv",index=False)
    with (out/"dellarre_eval.log").open("w") as log, contextlib.redirect_stdout(log):
        runpy.run_path(str(thermal/"dellarre_d2_eval.py"))
    return rows, read(out/"evaluation_d2.json")["primary"]


def write():
    records = []
    def add(case, metric, old, obs, values, profile, winner=""):
        records.append([case,metric,old,obs,*values,profile,winner])

    def best(loss):
        return int(np.nanargmin(loss))+1 if np.isfinite(loss).any() else "none"

    ct = [read(out/f"ctwd_{i}/result.json")["MAE"] for i in trials]
    add("CTWD 2.5 m/min","mean current MAE (A)",20.81,"45 windows",[f"{v:.2f}" for v in ct],"ctwd",best(ct))
    done = {f for f,c,i in jobs if all((directory(j)/"result.json").exists() for j in jobs if j[0]==f)}
    if "dellarre" in done:
        rows, measured = dellarre()
        win = best([abs(r["width_ratio_pred"]-measured["Rw_meas"]) for r in rows])
        for key, metric,old,obs in [
            ("arc_power_W","gross W","1000,1400,1800","unreported"),
            ("T_land_idle2_C","2 s landing C","504,642,801","solidus 573.85"),
            ("T_land_idle30_C","30 s landing C","386,478,577","solidus 573.85"),
            ("width_ratio_pred","width ratio","1.636, out, out",f'{measured["Rw_meas"]:.4f}'),
            ("layer_height_ratio_pred","height ratio","0.611, out, out",f'{measured["Rh_meas"]:.4f}')]:
            add("Dellarre", metric, old,obs,[f"{r[key]:.4f}" if np.isfinite(r[key]) else "out" for r in rows],"dellarre",win)
    if "pioneer" in done:
        extra = examples / "validation_pioneer_extra/results"
        rt = read(extra/"defect_map_vs_rt.json")
        heights = pd.read_csv(extra/"layer_height.csv").set_index("wall")
        walls = list(heights.index)
        base = pd.read_csv(examples/"validation_pioneer_timing/results/metrics_B.csv")
        base = base.query("variant=='C' and voxel_mm==2 and efficiency==0.8 and h_base==200").groupby("wall").MAE.first()
        vals = {wall:load("pioneer",wall) for wall in walls}
        mae = np.array([[t["V"]["MAE_record_K"] for t in v] for v in vals.values()])
        win = best(mae.mean(axis=0))
        add("PIONEER","mean V MAE K","3 walls only","TC3", [f"{v:.2f}" for v in mae.mean(axis=0)],"pioneer_thermal",win)
        ref = heights.loc["M1_60"].layer_height_measured_mm
        for wall in walls:
            v = vals[wall]
            for probe in ("V","S"):
                add(wall,probe+" record MAE K",base.get(wall,"-") if probe=="V" else "-","TC3",
                    [f'{t[probe]["MAE_record_K"]:.2f}' for t in v],"pioneer_thermal",win)
            h = [ref/interlayer_width_factor(t["landing_K"],r["landing_K"],1750.) for t,r in zip(v,vals["M1_60"])]
            add(wall,"height mm",1.32,heights.loc[wall].layer_height_measured_mm,
                [f"{x:.3f}" for x in h],"pioneer_thermal",win)
            for k in ("lack_of_fusion","porosity"):
                obs = "none" if k=="lack_of_fusion" else rt[wall]["rt_result"]+" "+rt[wall]["rt_indications"]
                fractions = [t["defects"][k]["fraction"] for t in v]
                add(wall,k+" %",f'{100*rt[wall][k+"_fraction"]:.2f}',obs,
                    ["NR" if x is None else f"{100*x:.3f}" for x in fractions],"pioneer_defects")
    if "elsokaty" in done:
        for case,old in enumerate([(5.76,1.41,.29),(7.47,2.04,.35),(8.93,2.33,.79)],1):
            v = load("elsokaty",case)
            obs = v[0]["measured"]
            win = best([sum(abs(t[k+"_mm"]/obs[k]-1) for k in ("width","height"))
                        if t["width_mm"] is not None else np.nan for t in v])
            for k,prev in zip(("width","height","penetration"),old):
                values = [t[k+"_mm"] if k!="penetration" else t["default_metrics"][k]*1000 for t in v]
                add(f"Bead {case}",k+" mm",prev,obs.get(k,"unreported"),
                    [f"{x:.3f}" if x is not None else "no section" for x in values],"elsokaty",win)
    if "impeller" in done:
        for alloy,old in [("IN718",3510),("Ti-6Al-4V",4530),("316L",3520),("ER70S-6","-"),("Al-5356","-")]:
            v=load("impeller",alloy)
            s=[t["summary"] for t in v]
            loss=[(x["energy_evaporated_J"]+x["energy_capped_J"])/x["energy_in"] for x in s]
            win=best(loss)
            add(alloy,"peak C",old,f'boil {v[0]["T_boil"]-273.15:.0f}',[round(x["peak_temperature"]-273.15,2) for x in s],"impeller",win)
            for k in ["energy_evaporated_J","energy_capped_J"]:
                add(alloy,k,"-","-",[round(x[k],1) for x in s],"impeller",win)
            add(alloy,"loss %","-","warn > 2",[round(x*100,4) for x in loss],"impeller",win)
            for k in ("lack_of_fusion","porosity"):
                frac = [t["defects"][k]["fraction"] for t in v]
                add(alloy,k+" %","-","-",["NR" if x is None else round(100*x,3) for x in frac],"impeller",win)
            add(alloy,"energy residual","-","1e-6",[f'{t["energy_residual"]:.2e}' for t in v],"impeller",win)
    grid = out / "verification"
    if all((grid / f"bead{n}_{h}/exit").exists() for n in trials for h in ("0.3","0.225")):
        with (out / "grid_check.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["bead","metric","0.3 mm","0.225 mm","change percent","below 5 percent"])
            for n in trials:
                pair = [read(next((grid/f"bead{n}_{h}").glob("bead*.json"))) for h in ("0.3","0.225")]
                for key in ("width_mm","height_mm"):
                    a,b = (t[key] for t in pair)
                    change = 100*abs(a-b)/b
                    writer.writerow([n,key,a,b,change,change < 5])
                    add(f"Bead {n}", key+" grid change %","-","<5",[f"{change:.2f}","-","-"],"grid check")
    for case,metric,old in [
        ("Ushio-Mao","dynamic current","1.2 to 3 times too weak"),
        ("Li block","distortion","ranking failed"),
        ("PIONEER","bow","no dwell trend"),
        ("Ding","clamp improvement","3 and 6% vs 25% target"),
        ("PIONEER","timing improvement","no benefit"),
        ("Impeller H","ordering","2 of 9"),
        ("Arm","settling time","4 to 6 times too long"),
        ("Arm-pool","coupling","below grid uncertainty")]:
        add(case,metric,old,"unchanged",["-"]*3,"outside scope")
    header=["Case","Metric","Prior","Reference","1","2","3","Profile","Selected"]
    with (out/"results.csv").open("w",newline="") as f:
        csv.writer(f).writerows([header,*records])
    with (out/"results.md").open("w") as f:
        print("# Development comparisons on opened cases\n",file=f)
        print("Post hoc only. No preregistered outcome changes. Completed families include CTWD, "+", ".join(sorted(done))+".\n",file=f)
        print("Profiles in tools/profiles use best_NAME.yaml, best_NAME_2.yaml and best_NAME_3.yaml (ctwd starts at _1). PIONEER combines matching thermal and defect files. NR means fewer than four cells across, requiring 1.25 mm or finer. A dash means unavailable or outside scope.\n",file=f)
        print("Selection minimizes absolute width-ratio error inside the law domain, mean six-wall V record MAE, summed absolute relative width and height error per bead, lower-feed current MAE or simulated impeller loss share per alloy. Profile selection uses known outcomes. Layer heights use M1_60 as a one-point calibration. Porosity has no selected profile.\n",file=f)
        print("Prior values come from the paper and campaign exports. Prior impeller peaks use 2.5 mm versus 3 mm here. Prior PIONEER defect maps used nominal timing, thermal comparisons use recorded timing C and the revised clock. Bead comparisons use 0.4 mm cells.\n",file=f)
        for row in [header,["---"]*len(header),*records]:
            print("| "+" | ".join(map(str,row))+" |",file=f)
        print("\nGrid checks repeat bead profile 1 at 0.300 and 0.225 mm. The percent change uses the finer result as denominator. See grid_check.csv. For the numerical checks and limitations, see [verification.md](verification.md).",file=f)
    print(len(records),"rows",sorted(done))
    return records


if __name__=="__main__":
    write()
