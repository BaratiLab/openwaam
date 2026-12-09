"""Phase D2 scoring (PREREGISTRATION_REVISION.md amendments 3 and 4). Run only after the gated reveal."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dellarre_d2 as d  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from openwaam.robot.bead import interlayer_width_factor  # noqa: E402

def load(wall, kind, dup=0):
    p = os.path.join(d.REVEALED, "Depot", f"wall_with_{wall}", "processed_data", f"{kind}.csv")
    raw = pd.read_csv(p, sep=";", header=None, dtype=str, encoding="utf-8-sig")
    labels = [c.strip() for c in raw.iloc[0, 1:]]
    x = pd.to_numeric(raw.iloc[1:, 0], errors="coerce").values
    vals = raw.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce").values
    cols, seen = {}, {}
    for i, lab in enumerate(labels):
        k = int(float(lab)); seen[k] = seen.get(k, -1) + 1
        if seen[k] == 0 or (k in cols and seen[k] == dup):
            cols[k] = vals[:, i]
    cen = (x >= 25) & (x <= 125)
    return {k: v[cen] for k, v in cols.items()}, int(np.isnan(vals).sum())

def measured(dup=0):
    out = {}
    for w in d.WALLS:
        W, nW = load(w, "width", dup if w == "idle2" else 0)
        H, nH = load(w, "height")
        L = range(d.WINDOW[0], d.WINDOW[1] + 1)
        out[w] = dict(width=float(np.nanmean(np.concatenate([W[k] for k in L]))),
                      layer_h=float(np.nanmean((H[42] - H[10]) / 32)),
                      width_per_layer={k: float(np.nanmean(W[k])) for k in L}, n_nan_width=nW, n_nan_height=nH)
    return out

pred = pd.read_csv(os.path.join(d.OUT, "predictions_d2.csv"))
res = {}
for dup in (0, 1):
    m = measured(dup)
    Rw = m["idle2"]["width"] / m["idle30"]["width"]; Rh = m["idle2"]["layer_h"] / m["idle30"]["layer_h"]
    rows = []
    for _, r in pred.iterrows():
        ok = bool(r.law_in_domain)
        pw = r.width_ratio_pred if ok else np.nan; ph = r.layer_height_ratio_pred if ok else np.nan
        rho = {}
        if ok:
            Ts = r.T_solidus_K
            for w in d.WALLS:
                Tl = [r[f"{w}_L{j}_T_C"] + 273.15 for j in range(d.WINDOW[0], d.WINDOW[1] + 1)]
                f = [interlayer_width_factor(t, Tl[0], Ts) if t < Ts else np.nan for t in Tl]
                mw = list(m[w]["width_per_layer"].values()); ok2 = ~np.isnan(f)
                rho[w] = float(spearmanr(np.array(f)[ok2], np.array(mw)[ok2])[0]) if ok2.sum() > 3 else None
        rows.append(dict(arc_power_W=r.arc_power_W, in_domain=ok, Rw_pred=pw, Rh_pred=ph,
                         width_pass=bool(ok and abs(pw - Rw) <= 0.5 * abs(1 - Rw)),
                         height_pass=bool(ok and abs(ph - Rh) <= 0.5 * abs(1 - Rh)),
                         spearman_within_wall=rho))
    n = sum(x["width_pass"] for x in rows)
    verdict = "uninformative" if abs(1 - Rw) < 0.02 else ("pass" if n == 3 else "partial" if n else "fail")
    res["primary" if dup == 0 else "sensitivity_second_42_column"] = dict(
        Rw_meas=Rw, Rh_meas=Rh, width_idle2=m["idle2"]["width"], width_idle30=m["idle30"]["width"],
        layer_h_idle2=m["idle2"]["layer_h"], layer_h_idle30=m["idle30"]["layer_h"],
        n_nan={w: [m[w]["n_nan_width"], m[w]["n_nan_height"]] for w in d.WALLS},
        per_power=rows, width_verdict=verdict)
json.dump(res, open(os.path.join(d.OUT, "evaluation_d2.json"), "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
