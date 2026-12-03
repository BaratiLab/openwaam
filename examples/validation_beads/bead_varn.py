"""Single beads of Elsokaty et al. (J. Manuf. Mater. Process. 7 (2023) 3), ER70S-6 on mild steel plate,
run with OpenWAAM's melt-pool solver at its defaults. Usage: bead_run.py <bead no.> [h_mm] [wetting]"""
import sys, json, time, numpy as np
from openwaam import Process, get_material
from openwaam.meltpool import MeltPoolConfig, MeltPoolSim
BEADS = {1: dict(V=17.8, I=164, wfs=4.0, ts=11.0, t=4.0, lx=0.0568, ly=0.0064, w=5.0, h=1.6),
         2: dict(V=17.8, I=164, wfs=4.0, ts=6.0, t=6.0, lx=0.0488, ly=0.0072, w=7.0, h=2.2),
         3: dict(V=19.0, I=190, wfs=4.7, ts=5.0, t=6.4, lx=0.0456, ly=0.0084, w=9.0, h=3.0)}
import os
n = int(os.environ.get("BEAD", 1)); hh = 0.4e-3; wet = "neutral"; ang = 90.0; wet_tag = sys.argv[1]
OV = dict(a.split("=") for a in sys.argv[2:]); MATOV = {k[4:]: float(v) for k, v in OV.items() if k.startswith("mat.")}; CFGOV = {k: float(v) for k, v in OV.items() if not k.startswith("mat.")}
b = BEADS[n]
mat = get_material("ER70S-6")
proc = Process(current=b["I"], voltage=b["V"], efficiency=0.8, wire_feed_speed=b["wfs"] / 60, wire_diameter=0.0012, travel_speed=b["ts"] * 1e-3)
r = lambda v: round(v / hh) * hh
cfg = MeltPoolConfig(h=hh, lx=r(b["lx"]), ly=r(b["ly"]), lz=r(0.0112), substrate_thickness=r(0.0048), torch_x0=0.005, wetting=wet, **{"contact_angle": ang, **CFGOV})
if MATOV: mat = mat.with_(**MATOV)
print("overrides", CFGOV, MATOV, "dsigma_dT", mat.dsigma_dT, flush=True)
sim = MeltPoolSim(mat, proc, cfg)
t0 = time.time(); sim.run(b["t"], verbose=True, log_every=2000)
a = sim.interior(sim.alpha); T = sim.interior(sim.T); ks = sim.k_substrate; h = cfg.h
xt = sim.torch_position()[0]
rows = []
for i in range(int((cfg.torch_x0 + 3e-3) / h), sim.nx):
    metal = a[i] > 0.5
    if not metal[:, ks:].any(): continue
    if T[i][metal].max() >= mat.T_solidus: continue             # only fully frozen sections
    above = a[i, :, ks:].sum(axis=1) * h
    rows.append((i * h, above.max(), 2 * (above > 0.5 * h).sum() * h, 2 * above.sum() * h))
rows = np.array(rows)
d = sim.diagnostics()
out = dict(bead=n, h_mm=hh * 1e3, wetting=wet_tag, measured=dict(width=b["w"], height=b["h"]), frozen_sections=len(rows),
           width_mm=float(1e3 * rows[:, 2].mean()) if len(rows) else None, height_mm=float(1e3 * rows[:, 1].mean()) if len(rows) else None,
           width_sd=float(1e3 * rows[:, 2].std()) if len(rows) else None, height_sd=float(1e3 * rows[:, 1].std()) if len(rows) else None,
           area_mm2=float(1e6 * rows[:, 3].mean()) if len(rows) else None, fed_area_mm2=float(1e6 * proc.bead_area) if hasattr(proc, "bead_area") else None,
           default_metrics=sim.bead_metrics(), diagnostics={k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)) for k, v in d.items()},
           torch_x_mm=xt * 1e3, seconds=round(time.time() - t0))
json.dump(out, open(f"var{n}_{wet_tag}.json", "w"), indent=1)
np.save(f"var{n}_{wet_tag}_sections.npy", rows)
np.savez_compressed(f"var{n}_{wet_tag}_fields.npz", alpha=a.astype(np.float32), T=T.astype(np.float32), ks=ks, h=h)
print(json.dumps({k: out[k] for k in ("bead", "wetting", "width_mm", "height_mm", "frozen_sections", "area_mm2", "fed_area_mm2", "seconds")}), {k: round(v * 1e3, 2) for k, v in out["default_metrics"].items() if k in ("width", "height", "penetration")})
