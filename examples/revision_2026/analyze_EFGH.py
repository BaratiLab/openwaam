"""Scoring of phases E-H exactly as preregistered (PREREGISTRATION_REVISION.md, phases E-H and amendments 7-13).
Writes results_EFGH/*.json and prints a summary."""
import glob
import json
import os

import numpy as np
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_EFGH")
os.makedirs(OUT, exist_ok=True)
J = lambda p: json.load(open(p))
GRIDS = (0.4, 0.3, 0.225)


# ---------------- E ----------------
def phase_E():
    runs = {}
    for p in glob.glob(os.path.join(HERE, "meltpool_grid", "runs", "*.json")):
        d = J(p)
        fed = d["volume_fed_mm3"]
        d["volume_balance_pct_sym"] = 100 * (2 * (d["volume_final_mm3"] - d["volume_initial_mm3"]) - fed) / fed
        d["recycled_pct_of_fed_sym"] = 100 * 2 * d["recycled_cumulative_mm3"] / fed
        runs[(d["bead"], d["h_mm"], d["recycle"])] = d
    out = {"runs": {f"bead{b}_h{h}_{r}": {k: runs[(b, h, r)][k] for k in (
        "width_mm", "height_mm", "penetration_mm", "area_mm2", "fed_area_mm2", "u_pool_max_m_s",
        "volume_balance_pct_sym", "recycled_pct_of_fed_sym", "recycle_calls_nonzero", "recycle_cells_cleared",
        "frozen_sections", "seconds", "status")} for (b, h, r) in sorted(runs)}}
    r_ = 4 / 3
    beads = {}
    for b in (1, 2, 3):
        m = runs[(b, 0.4, "on")]["measured"]
        res = {}
        for q, unc in (("width_mm", m["width_unc"]), ("height_mm", m["height_unc"])):
            f3, f2, f1 = (runs[(b, h, "on")][q] for h in GRIDS)          # coarse, medium, fine
            ch = abs(f1 - f2)
            ratio = (f3 - f2) / (f2 - f1) if f2 != f1 else np.nan
            mono = bool(np.isfinite(ratio) and ratio > 0)
            g = dict(coarse=f3, medium=f2, fine=f1, measured=m[q.split("_")[0]],
                     medium_to_fine_abs=ch, medium_to_fine_pct=100 * ch / abs(f1), exp_unc=unc,
                     criterion_met=bool(100 * ch / abs(f1) < 5 and ch < unc), monotonic=mono,
                     penetration_fine=runs[(b, 0.225, "on")]["penetration_mm"])
            g["convergent"] = bool(mono and ratio > 1)       # monotonic and shrinking changes: p > 0
            if g["convergent"]:
                p = np.log(ratio) / np.log(r_)
                g.update(order_p=float(p), f_ext=float(f1 + (f1 - f2) / (r_ ** p - 1)),
                         GCI_fine_pct=float(100 * 1.25 * abs((f1 - f2) / f1) / (r_ ** p - 1)))
            for h in (0.3, 0.225):
                g[f"recycle_off_minus_on_h{h}"] = (runs[(b, h, "off")][q] - runs[(b, h, "on")][q]
                                                   if runs[(b, h, "off")][q] is not None else None)
            res[q] = g
        beads[b] = res
    out["beads"] = beads
    out["absolute_geometry_quantitatively_validated"] = all(beads[b][q]["criterion_met"] for b in beads
                                                             for q in ("width_mm", "height_mm"))
    # largest medium-to-fine change per quantity (recycling on), used by phase F
    out["U_E_mm"] = {q: max(abs(runs[(b, 0.225, "on")][q] - runs[(b, 0.3, "on")][q]) for b in (1, 2, 3))
                     for q in ("width_mm", "height_mm", "penetration_mm")}
    return out


# ---------------- F ----------------
def phase_F(UE):
    R = {}
    for p in glob.glob(os.path.join(HERE, "cosim_factorial", "runs", "*.json")):
        d = J(p); R[(d["case"], d["h_mm"])] = d
    Q = ("width_mm", "height_mm", "penetration_mm")
    U = {q: max(abs(R[("R0", 0.3)][q] - R[("R0", 0.225)][q]), abs(R[("R4", 0.3)][q] - R[("R4", 0.225)][q]), UE[q])
         for q in Q}
    rows = {}
    for c in ("R1", "R2", "R3", "R4"):
        rows[f"{c}-R0_h0.4"] = {q: dict(diff=R[(c, 0.4)][q] - R[("R0", 0.4)][q],
                                       meaningful=bool(abs(R[(c, 0.4)][q] - R[("R0", 0.4)][q]) > U[q])) for q in Q}
    for h in (0.3, 0.225):
        rows[f"R4-R0_h{h}"] = {q: dict(diff=R[("R4", h)][q] - R[("R0", h)][q],
                                      meaningful=bool(abs(R[("R4", h)][q] - R[("R0", h)][q]) > U[q])) for q in Q}
    proc = {f"{c}_h{h}": {k: R[(c, h)][k] for k in ("rms_dx_tip_mm", "rms_dy_tip_mm", "rms_dz_tip_mm", "ctwd_mean_mm",
                                                    "ctwd_sd_mm", "current_mean_A", "current_sd_A", *Q,
                                                    "recycled_cumulative_pct_of_fed", "seconds")}
            for (c, h) in sorted(R)}
    return dict(U_mm=U, differences=rows, runs=proc)


# ---------------- G ----------------
def nafems():
    p = os.path.join(HERE, "..", "..", "..", "datasets", "nafems_manwg_waam", "raw", "waam_supplementary_data_10.12.2025.xlsx")
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    rows = [r for r in wb["Distortion"].iter_rows(values_only=True) if any(c is not None for c in r)]
    m1 = [r[2] for r in rows[2:] if isinstance(r[1], (int, float)) and isinstance(r[2], (int, float))]
    m2 = [r[3] for r in rows[2:] if isinstance(r[1], (int, float)) and isinstance(r[3], (int, float))]
    bow = float(np.mean([max(m1) - min(m1), max(m2) - min(m2)]))
    sub, cur = {}, None
    for r in wb["Residual stress in substrate"].iter_rows(values_only=True):
        c = [x for x in r if x is not None]
        if not c:
            continue
        if isinstance(c[0], str) and "layer sample" in c[0]:
            cur = int(c[0][0]); sub[cur] = []
        elif cur and isinstance(c[0], (int, float)) and len(c) > 1:
            sub[cur].append((float(c[0]), float(c[1])))
    wall = [(float(c[0]), float(c[1])) for r in wb["Residual stress in wall"].iter_rows(values_only=True)
            for c in [[x for x in r if x is not None]] if c and isinstance(c[0], (int, float)) and len(c) > 1]
    return bow, sub, wall


def phase_G():
    bow_m, sub, wall = nafems()
    D = J(os.path.join(HERE, "ding_bc", "runs", "ding_bc.json"))
    out = {"measured_bow_mm": bow_m}
    for bc, L in D.items():
        L = {int(k): v for k, v in L.items()}
        e_bow = abs(L[4]["bow_mm"] - bow_m)
        zw, sw = np.array(L[20]["wall_z_mm"]), np.array(L[20]["wall_sx_MPa"])
        zm, sm = np.array(wall).T
        r_wall = np.interp(zm, zw, sw) - sm
        r_plate = []
        for n in (1, 2, 3):
            y, s = np.array(L[n]["y_mm"]), np.array(L[n]["sx_plate_2mm_released_MPa"])
            ym, smm = np.array(sub[n]).T
            r_plate += list(np.interp(ym, y, s) - smm)
        r_plate = np.array(r_plate)
        out[bc] = dict(bow_mm=L[4]["bow_mm"], bow_abs_err_mm=e_bow,
                       wall_rmse_MPa=float(np.sqrt((r_wall ** 2).mean())), plate_rmse_MPa=float(np.sqrt((r_plate ** 2).mean())),
                       pooled_stress_rmse_MPa=float(np.sqrt((np.r_[r_wall, r_plate] ** 2).mean())))
    ref = out["bottom"]
    for bc in ("six_clamps", "corners"):
        o = out[bc]
        o["bow_err_reduction_pct"] = 100 * (1 - o["bow_abs_err_mm"] / ref["bow_abs_err_mm"])
        o["stress_rmse_change_pct"] = 100 * (o["pooled_stress_rmse_MPa"] / ref["pooled_stress_rmse_MPa"] - 1)
        o["improves_agreement"] = bool(o["bow_err_reduction_pct"] >= 25 and o["stress_rmse_change_pct"] <= 10)
    out["mechanics_screening_level_only"] = not any(out[b]["improves_agreement"] for b in ("six_clamps", "corners"))
    return out


# ---------------- H ----------------
def phase_H():
    R = [J(p) for p in glob.glob(os.path.join(HERE, "impeller_robust", "runs", "*.json"))]
    A = ("IN718", "Ti-6Al-4V", "316L")
    combos, n_hold = [], 0
    for pm in (0.85, 1.0, 1.15):
        for hb in (30.0, 100.0, 200.0):
            w = {r["alloy"]: r for r in R if r["voxel"] == 0.0025 and abs(r["power_mult"] - pm) < 1e-9 and r["h_base"] == hb}
            t = {a: w[a]["total_wait_s"] for a in A}
            ok = t["IN718"] > t["Ti-6Al-4V"] > t["316L"]
            n_hold += ok
            combos.append(dict(power_mult=pm, h_base=hb, total_wait_s=t, ordering_holds=ok,
                               build_h={a: w[a]["build_duration_s"] / 3600 for a in A},
                               hit_max_wait={a: w[a]["hit_max_wait"] for a in A},
                               hub_reheats={a: w[a]["hub_reheats_above_200C"] for a in A}))
    fine = {r["alloy"]: r["total_wait_s"] for r in R if r["voxel"] == 0.002}
    coarse_c = {r["alloy"]: r["total_wait_s"] for r in R if r["voxel"] == 0.0025 and r["power_mult"] == 1.0 and r["h_base"] == 100.0}
    return dict(combinations=combos, n_ordering_holds=int(n_hold), robust=bool(n_hold >= 8),
                grid_check={a: dict(v2p5=coarse_c[a], v2p0=fine[a], change_pct=100 * (fine[a] / coarse_c[a] - 1)) for a in A},
                grid_check_ordering_holds=bool(fine["IN718"] > fine["Ti-6Al-4V"] > fine["316L"]))


if __name__ == "__main__":
    E = phase_E(); F = phase_F(E["U_E_mm"]); G = phase_G(); H = phase_H()
    for n, v in (("E", E), ("F", F), ("G", G), ("H", H)):
        json.dump(v, open(os.path.join(OUT, f"phase_{n}.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(E_validated=E["absolute_geometry_quantitatively_validated"],
                          G_screening_only=G["mechanics_screening_level_only"], H_n=H["n_ordering_holds"], H_robust=H["robust"]), indent=1))
