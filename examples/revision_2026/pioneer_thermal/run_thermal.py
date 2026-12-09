"""Revision 2026 thermal campaign runner (phases B, C and the M2 thermal runs of phase D).

One part-scale simulation of one PIONEER wall and one timing variant. Both candidate
thermocouple mappings are recorded as probes in the same run (a probe does not change the
solution):

  V  provider FE virtual probe probe_T_basePlate_T3:  x = mid-length, y = 10 mm, z = -10 mm
  S  Tannous et al. (2026) surface position:           x = mid-length, y = 5 mm (M1) / 7.5 mm (M2),
     z = 0- (the top substrate cell; a point at z = 0 exactly falls in the first deposit row)

Trajectory builders (variants A/B/C/D) are imported unchanged from
../../validation_pioneer_timing/pioneer_timing.py; the monitoring inputs come from the
prep v2 files in ./data_v2 (M1) or the staged M2 inputs. All settings that are not command-line
arguments are in BASE and are frozen by PREREGISTRATION_REVISION.md.

Usage:
  python -I run_thermal.py --wall M1_60 --variant C --eff 0.8 --hbase 30 --voxel 2e-3 --out runs/calib
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "validation_pioneer_timing"))
import pioneer_timing as pt  # noqa: E402  (trajectory builders only)

from openwaam import Process, get_material  # noqa: E402
from openwaam.partscale import ThermalConfig, ThermalModel  # noqa: E402

# ---- frozen inputs (see PREREGISTRATION_REVISION.md) ---------------------------------------
BASE = dict(
    wall_length=0.185, bead_width=0.005, substrate=(0.250, 0.150), substrate_thickness=0.012,
    cad_wall_height=0.050, weld_speed=0.010, rapid_speed=0.050, wire_feed=4.0 / 60, wire_diameter=1.2e-3,
    h_conv=15.0, pool_conductivity_factor=3.0, material="ER70S-6", cooling_after_build=1200.0, monitor_dt=1.0,
)
# process plan per material system (AML, constant over layers and walls)
PLAN = {"M1": dict(current=131.0, voltage=13.4, n_layers=32),
        "M2": dict(current=137.0, voltage=14.1, n_layers=27)}
S_LATERAL = {"M1": 0.005, "M2": 0.0075}       # Tannous et al. 2026
Z_SURFACE = -1e-4                              # inside the top substrate cell at any voxel >= 0.2 mm


def probes_for(msys):
    xm = 0.5 * BASE["wall_length"]
    V = np.array([xm, 0.010, -0.010])
    S = np.array([xm, S_LATERAL[msys], Z_SURFACE])
    off = {"": (0, 0, 0), "_y-2": (0, -0.002, 0), "_y+2": (0, 0.002, 0), "_x-10": (-0.010, 0, 0), "_x+10": (0.010, 0, 0)}
    out = {}
    for name, p in (("V", V), ("S", S)):
        for sfx, o in off.items():
            out[name + sfx] = tuple(p + np.array(o))
    out["V_z+2"] = tuple(V + np.array([0, 0, 0.002]))
    out["V_z-2"] = tuple(V + np.array([0, 0, -0.002]))
    return out


def load_inputs(wall):
    msys = wall.split("_")[0]
    if msys == "M1":
        d = os.path.join(HERE, "data_v2")
        ev = json.load(open(os.path.join(d, f"{wall}_events.json")))
        weld = pd.read_csv(os.path.join(d, f"{wall}_weld.csv.gz"))
    else:
        # M2: nominal timing (variant A) only; initial temperature = mean of TC1-3 in the first 1 s bin
        d = os.path.join(HERE, "..", "..", "..", "..", "datasets", "pioneer_waam", "processed_m2_thermal_observations")
        tc = pd.read_csv(os.path.join(d, f"{wall}_tc_1Hz.csv"), nrows=1)
        ev = {"TC_initial_degC": [float(tc[f"Thermocouple{i}_degC"].iloc[0]) for i in (1, 2, 3)]}
        weld = None
    return msys, ev, weld


def git_rev():
    try:
        r = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True)
        s = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True)
        return r.stdout.strip(), bool(s.stdout.strip())
    except Exception:
        return None, None


def run(wall, variant, eff, hbase, voxel, out, save_fields=False, material=None, k_scale=1.0, tag_extra=""):
    msys, ev, weld = load_inputs(wall)
    plan = PLAN[msys]
    n_layers = plan["n_layers"]
    lh = BASE["cad_wall_height"] / n_layers
    # pioneer_timing's builders read its module-level FROZEN; set the per-material values there
    pt.FROZEN.update(wall_length=BASE["wall_length"], bead_width=BASE["bead_width"], n_layers=n_layers,
                     layer_height=lh, weld_speed=BASE["weld_speed"], rapid_speed=BASE["rapid_speed"],
                     current=plan["current"], voltage=plan["voltage"])
    dwell = float(wall.split("_")[1])
    if msys == "M2" and variant != "A":
        raise SystemExit("M2 runs use nominal timing (variant A) only")
    tr = {"A": lambda: pt.traj_nominal(dwell, n_layers), "B": lambda: pt.traj_measured_starts(ev, n_layers),
          "C": lambda: pt.traj_measured(ev, weld, n_layers), "D": lambda: pt.traj_measured(ev, weld, n_layers, True)}[variant]()
    proc = Process(current=plan["current"], voltage=plan["voltage"], efficiency=eff, wire_feed_speed=BASE["wire_feed"],
                   wire_diameter=BASE["wire_diameter"], travel_speed=BASE["weld_speed"])
    T0 = 273.15 + float(np.mean(ev["TC_initial_degC"]))
    probes = probes_for(msys)
    t_build_end = float(tr.t[np.nonzero(tr.arc[:-1])[0][-1] + 1])
    cfg = ThermalConfig(voxel=voxel, substrate_thickness=BASE["substrate_thickness"], substrate_size=BASE["substrate"],
                        T_ambient=T0, T_substrate=T0, h_conv=BASE["h_conv"], h_base=hbase,
                        pool_conductivity_factor=BASE["pool_conductivity_factor"], monitor_dt=BASE["monitor_dt"],
                        final_cooling=0.0, probes=probes, interpass_temperature=None)
    mat = get_material(material or BASE["material"])
    if k_scale != 1.0:
        import copy
        mat = copy.deepcopy(mat)
        mat.k_solid = mat.k_solid * k_scale
        mat.k_liquid = mat.k_liquid * k_scale
    t_first = float(tr.t[0])
    tr.t = tr.t - t_first
    m = ThermalModel(mat, proc, tr, BASE["bead_width"], lh, cfg)
    tw = time.time()
    m.run(t_end=t_build_end - t_first + BASE["cooling_after_build"], verbose=False)
    wall_clock = time.time() - tw
    t = np.array(m.history["t"]) + t_first
    res = pd.DataFrame({"t": t})
    for k in probes:
        res[k + "_K"] = np.array(m.probe_T[k], dtype=float)
    starts = tr.layer_start_times()
    ends = {}
    arc = tr.arc
    for i in range(len(tr.t) - 1):
        if arc[i] and not arc[i + 1]:
            ends[int(tr.layer[i])] = float(tr.t[i + 1] + t_first)
    rev, dirty = git_rev()
    info = dict(wall=wall, material_system=msys, variant=variant, voxel=voxel, n_layers=n_layers, layer_height=lh,
                efficiency=eff, h_base=hbase, T0_K=T0, material=material or BASE["material"], k_scale=k_scale,
                grid=[m.nx, m.ny, m.nz], dt=m.dt, wall_clock_s=wall_clock,
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                numba_threads=os.environ.get("NUMBA_NUM_THREADS"), cpu=platform.processor() or platform.machine(),
                git_rev=rev, git_dirty=dirty, build_end_s=t_build_end,
                layer_start_s={int(k): float(v + t_first) for k, v in starts.items()}, layer_end_s=ends,
                probe_cells={k: [float(m.centres(a)[i]) for a, i in enumerate(m.probe_idx[k])] for k in probes},
                probes={k: list(v) for k, v in probes.items()}, base=BASE, plan=plan,
                energy_in_J=m.energy_in, energy_lost_J=m.energy_lost)
    os.makedirs(out, exist_ok=True)
    tag = f"{wall}_{variant}_v{voxel*1e3:g}mm_eff{eff:g}_hb{hbase:g}{tag_extra}"
    res.to_csv(os.path.join(out, tag + ".csv"), index=False, float_format="%.3f")
    json.dump(info, open(os.path.join(out, tag + ".json"), "w"), indent=1)
    if save_fields:
        f = m.fields()
        np.savez_compressed(os.path.join(out, tag + "_fields.npz"), **{k: np.asarray(v) for k, v in f.items()})
    print(f"{tag}: {m.nx}x{m.ny}x{m.nz} wall-clock {wall_clock:.0f} s", flush=True)
    return tag


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall", required=True)
    ap.add_argument("--variant", required=True, choices=list("ABCD"))
    ap.add_argument("--eff", type=float, required=True)
    ap.add_argument("--hbase", type=float, required=True)
    ap.add_argument("--voxel", type=float, default=2e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-fields", action="store_true")
    ap.add_argument("--k-scale", type=float, default=1.0)
    ap.add_argument("--tag-extra", default="")
    a = ap.parse_args()
    run(a.wall, a.variant, a.eff, a.hbase, a.voxel, a.out, a.save_fields, k_scale=a.k_scale, tag_extra=a.tag_extra)
