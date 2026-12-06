"""How many of a new cell's own beads does the bead model need?

Each source with at least 15 usable beads is held out in turn, as if it were a new cell. The model, trained on all other
sources, predicts its beads (a) as it is and (b) after BeadModel.calibrate() with 3, 5, 10 or 15 of that source's beads,
drawn at random ten times. The error is measured on the source's remaining beads. For reference, the last column is a
model trained only on that source's own beads (five-fold).

    python examples/ml/calibration_test.py [output folder]
"""
import sys

import numpy as np
import pandas as pd

from openwaam.ml import BeadModel, load_beads

out = sys.argv[1] if len(sys.argv) > 1 else "."
b = load_beads()
err = lambda y, p: float(np.median(np.abs(p - y) / y)) * 100
rng = np.random.default_rng(0)
rows = []
for s, g in b.groupby("source"):
    if len(g) < 15:
        continue
    m = BeadModel().fit(b[b.source != s])
    for n in (0, 3, 5, 10, 15):
        if len(g) - n < 5:
            continue
        for rep in range(10 if n else 1):
            cal = g.loc[rng.choice(g.index, n, replace=False)] if n else None
            te = g if cal is None else g.drop(cal.index)
            m.calibrate(cal)
            p = m.predict_frame(te)
            rows.append(dict(source=s, family=g.family.iloc[0], beads=len(g), n_cal=n, width=err(te.width_mm.values, p.width_mm.values),
                             height=err(te.height_mm.values, p.height_mm.values)))
    # reference: this source's own beads only (needs enough of them to train on)
    if len(g) < 40:
        continue
    idx = rng.permutation(len(g)); folds = np.array_split(idx, 5); pw = np.zeros(len(g)); ph = np.zeros(len(g))
    for f in folds:
        own = BeadModel().fit(g.iloc[np.setdiff1d(idx, f)]); q = own.predict_frame(g.iloc[f]); pw[f] = q.width_mm.values; ph[f] = q.height_mm.values
    rows.append(dict(source=s, family=g.family.iloc[0], beads=len(g), n_cal=-1, width=err(g.width_mm.values, pw), height=err(g.height_mm.values, ph)))

R = pd.DataFrame(rows)
per = R.groupby(["family", "source", "beads", "n_cal"])[["width", "height"]].mean().reset_index()
per.to_csv(f"{out}/calibration_by_source.csv", index=False)
name = {-1: "own beads only", 0: "no calibration"}
for q in ("width", "height"):
    t = per.pivot_table(index=["family", "source", "beads"], columns="n_cal", values=q).round(0)
    t.columns = [name.get(c, f"{c} beads") for c in t.columns]
    print(f"\nmedian {q} error, %\n" + t.to_string())
S = per.groupby("n_cal").agg(sources=("source", "nunique"), width_median=("width", "median"), width_worst=("width", "max"),
                             height_median=("height", "median"), height_worst=("height", "max")).round(1)
S.index = [name.get(c, f"{c} beads") for c in S.index]
print("\nacross sources\n" + S.to_string())
S.to_csv(f"{out}/calibration_summary.csv")
