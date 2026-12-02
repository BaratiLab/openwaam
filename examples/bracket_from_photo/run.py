import sys, json, pickle, numpy as np, time
from model import bracket
from openwaam.workflow import run_part
tag = sys.argv[1]; fp = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
t0 = time.time()
s = bracket()
plan, model, rep = run_part(s, "Ti-6Al-4V", outdir=tag, voxel=4e-3, feature_power=fp, verbose=True,
                            extra=dict(analysis=s.analysis(), feature_power=fp))
f = model.fields()
np.savez_compressed(f"{tag}/fields.npz", **f, **{"risk_" + k: v for k, v in rep.risk.items()},
                    hist_t=np.array(model.history["t"]), hist_Tmax=np.array(model.history["Tmax"]))
print(tag, "wall", round(time.time() - t0), "score", round(rep.score, 4), {k: round(v, 4) for k, v in rep.fraction.items()},
      "build h", round((model.t - model.cfg.final_cooling) / 3600, 2), "wait min", round(model.t_shift / 60), flush=True)
