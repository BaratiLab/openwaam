"""Regression check for the 0.13 dynamic arc (openwaam.arc) on the Hoelscher CTWD runs.

The quasi-static law passed on the held-out ramp; a dynamic model must not lose that. The dynamic
model is driven by the windowed CTWD history of each run (0.2 s windows from holscher_ctwd.py) and
anchored like the quasi-static law: steady state at the training-run current at CTWD 15 mm, 3.4 m/min.
Nothing is fitted here. Run holscher_ctwd.py first.
"""
import json
import os

import numpy as np
import pandas as pd

from openwaam.arc import ArcCircuit, DynamicArc
from openwaam.process import Process

HERE = os.path.dirname(os.path.abspath(__file__))
FEED = {"eval_slope": 3.4, "eval_constant": 3.4, "trainings_data": 3.4}


def main():
    w = pd.read_csv(os.path.join(HERE, "results", "windows_and_predictions.csv"))
    I_ref = json.load(open(os.path.join(HERE, "results", "metrics.json")))["I_ref"]["I_mean"]
    out = {}
    for run, feed in FEED.items():
        d = w[w.run == run].sort_values("t")
        p = Process(current=I_ref, wire_feed_speed=feed / 60.0)
        for name, circ in (("dynamic_open_arc", ArcCircuit()), ("dynamic_dip_averaged", ArcCircuit(short_circuit=True))):
            arc = DynamicArc(p, 15e-3, I_ref, circ)
            t = np.r_[d.t.iloc[0] - 2.0, d.t.values]               # 2 s settling at the first CTWD
            C = np.r_[d.ctwd.iloc[0], d.ctwd.values] * 1e-3
            I = arc.simulate(t, C).current[1:]
            d = d.assign(**{name: I})
        v = d[d.valid & d.L_valid]
        out[run] = {k: float(np.mean(np.abs(v[k] - v.I_mean))) for k in ("dynamic_open_arc", "dynamic_dip_averaged",
                                                                            "I_mean_revised", "I_mean_legacy", "I_mean_constant")}
        out[run]["n_windows"] = int(len(v))
    json.dump(out, open(os.path.join(HERE, "results", "dynamic_check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
