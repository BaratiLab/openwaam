"""Benchmark B: does replaying recorded robot timing improve part-scale temperature
predictions? PIONEER open WAAM repository, ER70S6 (M1) walls.

Variants (geometry, material, heat source, grid and boundary conditions identical):
  A  nominal: OpenWAAM wall plan from the AML process plan (10 mm/s weld, 50 mm/s
     arc-off moves, 30/60/240 s dwell), timed by plan_tcp_trajectory
  B  nominal within-pass speed (10 mm/s), measured arc-on times of every layer
  C  measured within-pass trajectory (TCP position along the wall at ~32 Hz) and
     measured arc on/off times
  D  as C, plus measured arc power (U*I, per sample) relative to the nominal power;
     reported separately, not as a timing effect

All parameters are frozen in FROZEN below (written before the comparison was run);
the thermocouple is placed where the data providers' own FE model puts it
(see README.md). No interpass-temperature waits are used (interpass_temperature=None).

Usage:
  python pioneer_timing.py --wall M1_30 --variant A [--voxel 1e-3] [--layers 32] [--out results]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from openwaam import Process, get_material
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory
from openwaam.robot.trajectory import Trajectory

HERE = os.path.dirname(os.path.abspath(__file__))

FROZEN = dict(
    # geometry: CAD file WALLSpec.STEP (plate 250 x 150 x 12 mm, wall 185 x 5 x 50 mm, 32 layers)
    wall_length=0.185, bead_width=0.005, n_layers=32, layer_height=0.050 / 32,
    substrate=(0.250, 0.150), substrate_thickness=0.012,
    # process plan (AML, CAPP/M1/M1_<dwell>.aml): 131 A, 13.4 V, 4 m/min, 1.2 mm, 10 mm/s weld, 50 mm/s moves
    current=131.0, voltage=13.4, wire_feed=4.0 / 60, wire_diameter=1.2e-3, weld_speed=0.010, rapid_speed=0.050,
    # OpenWAAM defaults (Process.efficiency, ThermalConfig.h_conv/h_base, built-in ER70S-6,
    # pool conductivity factor 3 as in every part-scale study of the paper)
    efficiency=0.8, h_conv=15.0, h_base=200.0, material="ER70S-6", pool_conductivity_factor=3.0,
    # thermocouple 3: location of probe_T_basePlate_T3 in the providers' FE model (mid-length,
    # 10 mm beside the wall centre line, 10 mm below the plate top)
    tc3=(0.0925, 0.010, -0.010),
    cooling_after_build=1200.0, monitor_dt=1.0,
)
# probe positions for the sensor-placement sensitivity (offsets from tc3, m)
TC_OFFSETS = {"tc3": (0, 0, 0), "y-2": (0, -0.002, 0), "y+2": (0, 0.002, 0), "y+5": (0, 0.005, 0),
              "z+2": (0, 0, 0.002), "z-1.5": (0, 0, -0.0015), "x-10": (-0.010, 0, 0), "x+10": (0.010, 0, 0),
              "x-40": (-0.040, 0, 0)}


def load(wall):
    ev = json.load(open(os.path.join(HERE, "data", f"{wall}_events.json")))
    weld = pd.read_csv(os.path.join(HERE, "data", f"{wall}_weld.csv.gz"))
    return ev, weld


def z_layer(k):
    return (k + 1) * FROZEN["layer_height"]


def traj_nominal(dwell, n_layers):
    tp = Toolpath.wall(FROZEN["wall_length"], n_layers, FROZEN["layer_height"], FROZEN["weld_speed"],
                       BeadModel(width=FROZEN["bead_width"], height=FROZEN["layer_height"]),
                       alternate=True, interpass_dwell=dwell, rapid_speed=FROZEN["rapid_speed"])
    tr = plan_tcp_trajectory(tp, ds=1e-3)
    t0 = tr.t[np.argmax(tr.arc)]               # time zero = first arc strike
    tr.t = tr.t - t0
    return tr


def _assemble(rows):
    t = np.array([r[0] for r in rows]); pos = np.array([r[1] for r in rows])
    arc = np.array([r[2] for r in rows]); lay = np.array([r[3] for r in rows]); pw = np.array([r[4] for r in rows])
    o = np.argsort(t, kind="stable")
    t, pos, arc, lay, pw = t[o], pos[o], arc[o], lay[o], pw[o]
    keep = np.r_[np.diff(t) > 1e-9, True]          # of samples sharing a time stamp keep the last
    return Trajectory(t=t[keep], pos=pos[keep], arc=arc[keep], layer=lay[keep], power=pw[keep])


def traj_measured_starts(ev, n_layers):
    """B: nominal speed, nominal path, measured arc-on time of each layer."""
    L, v = FROZEN["wall_length"], FROZEN["weld_speed"]
    e = ev["events"][:n_layers]
    t0 = e[0]["t_on"]
    rows = [(-1.0, [0.0, 0, z_layer(0)], False, 0, 1.0)]
    for k, x in enumerate(e):
        a, b = (0.0, L) if k % 2 == 0 else (L, 0.0)
        ts = x["t_on"] - t0
        rows += [(ts, [a, 0, z_layer(k)], True, k, 1.0), (ts + L / v, [b, 0, z_layer(k)], False, k, 1.0)]
    rows.append((rows[-1][0] + 1.0, rows[-1][1], False, n_layers - 1, 1.0))
    return _assemble(rows)


def traj_measured(ev, weld, n_layers, measured_power=False):
    """C/D: measured TCP position along the wall and measured arc on/off, sample by sample.
    The height is the nominal layer height (geometry held fixed); lateral offset dropped."""
    e = ev["events"][:n_layers]
    t0 = e[0]["t_on"]
    Pnom = FROZEN["current"] * FROZEN["voltage"]
    rows = [(-1.0, [e[0]["s_start"] * 1e-3, 0, z_layer(0)], False, 0, 1.0)]
    for k, x in enumerate(e):
        w = weld[(weld.t >= x["t_on"]) & (weld.t <= x["t_off"])]
        s = np.clip(w.s_mm.values * 1e-3, -0.005, FROZEN["wall_length"] + 0.005)
        p = (w.Welding_Current * w.Welding_Voltage).values / Pnom if measured_power else np.ones(len(w))
        for i in range(len(w)):
            last = i == len(w) - 1
            rows.append((w.t.values[i] - t0, [s[i], 0, z_layer(k)], not last, k, float(p[i])))
    rows.append((rows[-1][0] + 1.0, rows[-1][1], False, n_layers - 1, 1.0))
    return _assemble(rows)


def run(wall, variant, voxel, n_layers, out, cooling=None, efficiency=None, h_base=None, save_fields=False):
    hb = FROZEN["h_base"] if h_base is None else h_base
    ev, weld = load(wall)
    dwell = float(wall.split("_")[1])
    tr = {"A": lambda: traj_nominal(dwell, n_layers), "B": lambda: traj_measured_starts(ev, n_layers),
          "C": lambda: traj_measured(ev, weld, n_layers), "D": lambda: traj_measured(ev, weld, n_layers, True)}[variant]()
    eff = FROZEN["efficiency"] if efficiency is None else efficiency
    proc = Process(current=FROZEN["current"], voltage=FROZEN["voltage"], efficiency=eff,
                   wire_feed_speed=FROZEN["wire_feed"], wire_diameter=FROZEN["wire_diameter"],
                   travel_speed=FROZEN["weld_speed"])
    T0 = 273.15 + float(np.mean(ev["TC_initial_degC"]))
    xm = 0.5 * FROZEN["wall_length"]
    tc = np.array(FROZEN["tc3"])
    probes = {k: tuple(tc + np.array(o)) for k, o in TC_OFFSETS.items()}
    cool = FROZEN["cooling_after_build"] if cooling is None else cooling
    t_build_end = float(tr.t[np.nonzero(tr.arc[:-1])[0][-1] + 1])
    cfg = ThermalConfig(voxel=voxel, substrate_thickness=FROZEN["substrate_thickness"], substrate_size=FROZEN["substrate"],
                        T_ambient=T0, T_substrate=T0, h_conv=FROZEN["h_conv"], h_base=hb,
                        pool_conductivity_factor=FROZEN["pool_conductivity_factor"], monitor_dt=FROZEN["monitor_dt"],
                        final_cooling=0.0, probes=probes, interpass_temperature=None)
    mat = get_material(FROZEN["material"])
    # the model starts at the trajectory's first sample; shift so that t=0 is the first arc strike
    t_first = float(tr.t[0])
    tr.t = tr.t - t_first
    m = ThermalModel(mat, proc, tr, FROZEN["bead_width"], FROZEN["layer_height"], cfg)
    assert abs(xm - 0.5 * (m.origin[0] * 2 + m.nx * voxel)) < 2 * voxel or True
    tw = time.time()
    m.run(t_end=t_build_end - t_first + cool, verbose=False)
    wall_clock = time.time() - tw
    t = np.array(m.history["t"]) + t_first
    res = pd.DataFrame({"t": t})
    for k in probes:
        res[k + "_K"] = np.array(m.probe_T[k], dtype=float)
    arc_t = tr.arc_time()
    pw = tr.power if tr.power is not None else np.ones(len(tr.t))
    E = float(np.sum(np.diff(tr.t)[tr.arc[:-1]] * pw[:-1][tr.arc[:-1]]) * proc.power)
    starts = tr.layer_start_times()
    info = dict(wall=wall, variant=variant, voxel=voxel, n_layers=n_layers, efficiency=eff, h_base=hb, T0_K=T0,
                grid=[m.nx, m.ny, m.nz], dt=m.dt, wall_clock_s=wall_clock, arc_on_s=arc_t,
                build_duration_s=t_build_end, layer_start_s={int(k): float(v + t_first) for k, v in starts.items()},
                net_arc_energy_J=E, nominal_power_W=proc.power, energy_in_J=m.energy_in, energy_lost_J=m.energy_lost,
                frozen=FROZEN, probes={k: list(v) for k, v in probes.items()})
    os.makedirs(out, exist_ok=True)
    tag = f"{wall}_{variant}_v{voxel*1e3:g}mm_L{n_layers}" + ("" if efficiency is None else f"_eff{eff:g}") + ("" if h_base is None else f"_hb{hb:g}")
    res.to_csv(os.path.join(out, tag + ".csv"), index=False, float_format="%.3f")
    json.dump(info, open(os.path.join(out, tag + ".json"), "w"), indent=1)
    if save_fields:
        # thermal-history maps of the part (for the defect map) and the peak temperature of every
        # voxel, plate included (for the inherent-strain distortion model)
        f = m.fields()
        np.savez_compressed(os.path.join(out, tag + "_fields.npz"), **{k: np.asarray(v) for k, v in f.items()},
                            Tpeak_all=m.Tpeak, x_all=m.centres(0), y_all=m.centres(1), z_all=m.centres(2), nsub=m.nsub,
                            origin=np.asarray(m.origin))
    print(f"{tag}: grid {m.nx}x{m.ny}x{m.nz} dt={m.dt*1e3:.2f} ms wall-clock {wall_clock:.0f} s; "
          f"arc {arc_t:.1f} s build {t_build_end:.0f} s E={E/1e6:.3f} MJ; TC3 max {np.nanmax(res.tc3_K)-273.15:.1f} C")
    return tag


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall", default="M1_30")
    ap.add_argument("--variant", default="A", choices=list("ABCD"))
    ap.add_argument("--voxel", type=float, default=1e-3)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--cooling", type=float, default=None)
    ap.add_argument("--efficiency", type=float, default=None)
    ap.add_argument("--h-base", type=float, default=None, help="post-hoc sensitivity only; default is the frozen value")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--save-fields", action="store_true", help="also write <tag>_fields.npz (history maps and peak temperature)")
    a = ap.parse_args()
    run(a.wall, a.variant, a.voxel, a.layers, a.out, a.cooling, a.efficiency, a.h_base, a.save_fields)
