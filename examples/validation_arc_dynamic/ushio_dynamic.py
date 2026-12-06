"""Optional benchmark C: dynamic response of the arc current to a vertical sinusoidal torch
oscillation (Ushio & Mao 1997, Q. J. Japan Weld. Soc. 15(2) 272-280, doi:10.2207/qjjws.15.272).

No numerical data are published; ushio_mao_fig5a_ar20co2.csv was digitised by eye from Fig. 5(a)
(Ar+20%CO2, 1.08 mm peak-to-peak; uncertainty about +-4 A/mm, +-4 deg). This is a vertical
oscillation of the torch, not the lateral weave of the paper's Section 8.1.

OpenWAAM's arc law (cosim.arc_current) is instantaneous and has a fixed arc length, so for any
frequency its gain is the static self-regulation slope |dI/dCTWD| and the current is in antiphase
with the torch height (-180 deg in Ushio & Mao's convention). Nothing here is calibrated.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openwaam.arc import ArcCircuit, DynamicArc
from openwaam.cosim import CouplingConfig, arc_current
from openwaam.process import Process

HERE = os.path.dirname(os.path.abspath(__file__))
CONST = {"Richardson 1994 (built-in)": (2.7e-4, 5.9e-5), "Quintino & Allum 1984": (3.1e-4, 6.71e-5),
         "Fujimura 1987": (3.1e-4, 4.8e-5), "Lesnewich (NISTIR 5037)": (3.67e-4, 4.79e-5)}
WFS = 86.8e-3          # m/s, paper Sect. 2
CTWD = 20e-3           # m, "standard torch height" 20 mm (taken as the CTWD)
ARC = 3e-3             # m, OpenWAAM default arc length


def model_response(f_hz, a, b, amp_pp=1.08e-3):
    """Simulate the co-simulation arc law under a sinusoidal CTWD and extract gain and phase of the
    current fundamental exactly as for a measured signal (DFT at the excitation frequency)."""
    p = Process(current=195.0, wire_feed_speed=WFS, melting_a=a, melting_b=b)
    cpl = CouplingConfig(ctwd_set=CTWD, arc_length=ARC)
    p.current = p.equilibrium_current(CTWD - ARC)          # set point consistent with the wire feed
    n = 4000
    t = np.arange(n) / (n / 5.0) / f_hz                    # five periods
    h = 0.5 * amp_pp * np.sin(2 * np.pi * f_hz * t)
    I = np.array([arc_current(p, cpl, CTWD + x) for x in h])
    ref = np.exp(-2j * np.pi * f_hz * t)
    H, C = (h * ref).mean(), ((I - I.mean()) * ref).mean()
    return abs(C) / abs(H) * 1e-3, float(np.degrees(np.angle(C / H)) % 360 - 360), float(p.current)


DYN = {"dynamic, open arc": ArcCircuit(short_circuit=False),
       "dynamic, dip transfer (averaged)": ArcCircuit(short_circuit=True)}


def dynamic_response(f_hz, circuit, amp_pp=1.08e-3):
    """Version 0.13 dynamic arc (openwaam.arc): circuit and wire-melting dynamics, constants from Ushio & Mao's
    Table 2 (open-arc values the authors did not fit to Fig. 5) and the built-in melting constants. The steady
    state is anchored at 195 A (the middle of the reported 190-200 A) and the 20 mm torch height."""
    p = Process(current=195.0, wire_feed_speed=WFS)
    g, ph = DynamicArc(p, CTWD, 195.0, circuit).frequency_response(f_hz, 0.5 * amp_pp, periods=8, settle=3)
    return g * 1e-3, ph


def main():
    m = pd.read_csv(os.path.join(HERE, "ushio_mao_fig5a_ar20co2.csv"), comment="#")
    dyn = pd.DataFrame([dict(model=k, f_Hz=f, gain_A_per_mm=g, phase_deg=ph)
                        for k, c in DYN.items() for f in m.f_Hz for g, ph in [dynamic_response(f, c)]])
    fine = np.linspace(0.25, 10, 40)
    dyn_fine = pd.DataFrame([dict(model=k, f_Hz=f, gain_A_per_mm=g, phase_deg=ph)
                             for k, c in DYN.items() for f in fine for g, ph in [dynamic_response(f, c)]])
    rows = []
    for name, (a, b) in CONST.items():
        for f in m.f_Hz:
            g, ph, I0 = model_response(f, a, b)
            rows.append(dict(constants=name, f_Hz=f, gain_A_per_mm=g, phase_deg=ph, I_setpoint_A=I0))
    mod = pd.DataFrame(rows)
    ric = mod[mod.constants.str.startswith("Richardson")].set_index("f_Hz")
    comp = m.set_index("f_Hz").join(ric[["gain_A_per_mm", "phase_deg"]])
    comp["gain_ratio_measured_over_model"] = comp.Si_A_per_mm / comp.gain_A_per_mm
    comp["phase_error_deg"] = comp.phase_deg - comp.PHi_deg
    out = dict(model_gain_range_A_per_mm=[float(mod.gain_A_per_mm.min()), float(mod.gain_A_per_mm.max())],
               model_phase_deg=float(mod.phase_deg.mean()), model_setpoint_current_A=mod.groupby("constants").I_setpoint_A.first().to_dict(),
               measured_gain_range_A_per_mm=[float(m.Si_A_per_mm.min()), float(m.Si_A_per_mm.max())],
               measured_phase_range_deg=[float(m.PHi_deg.min()), float(m.PHi_deg.max())],
               gain_ratio_range=[float(comp.gain_ratio_measured_over_model.min()), float(comp.gain_ratio_measured_over_model.max())],
               reported_mean_current_A=[190, 200],
               note="digitised data; vertical oscillation at 20 mm torch height, 5.2 m/min, Ar+20%CO2")
    dsum = {}
    for k in DYN:
        d = dyn[dyn.model == k].set_index("f_Hz")
        r = m.set_index("f_Hz").Si_A_per_mm / d.gain_A_per_mm
        dsum[k] = dict(gain_range_A_per_mm=[float(d.gain_A_per_mm.min()), float(d.gain_A_per_mm.max())],
                       phase_range_deg=[float(d.phase_deg.min()), float(d.phase_deg.max())],
                       gain_ratio_measured_over_model=[float(r.min()), float(r.max())],
                       gain_MAE_A_per_mm=float((d.gain_A_per_mm - m.set_index("f_Hz").Si_A_per_mm).abs().mean()),
                       phase_MAE_deg=float((d.phase_deg - m.set_index("f_Hz").PHi_deg).abs().mean()))
    q = comp
    dsum["quasi-static (cosim.arc_current)"] = dict(gain_MAE_A_per_mm=float((q.gain_A_per_mm - q.Si_A_per_mm).abs().mean()),
                                                    phase_MAE_deg=float((q.phase_deg - q.PHi_deg).abs().mean()))
    out["dynamic_model"] = dsum
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    dyn.to_csv(os.path.join(HERE, "results", "dynamic_response.csv"), index=False, float_format="%.4g")
    mod.to_csv(os.path.join(HERE, "results", "model_response.csv"), index=False, float_format="%.4g")
    comp.to_csv(os.path.join(HERE, "results", "comparison.csv"), float_format="%.4g")
    json.dump(out, open(os.path.join(HERE, "results", "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1)); print(comp.round(2).to_string())

    INK, INK2 = "#191919", "#666666"
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "legend.frameon": False})
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    A, B = ax
    A.errorbar(m.f_Hz, m.Si_A_per_mm, yerr=4, fmt="o", color=INK, ms=5, capsize=2, label="measured (digitised), Ar+20%CO$_2$, 1.08 mm p-p")
    lo, hi = mod.groupby("f_Hz").gain_A_per_mm.min(), mod.groupby("f_Hz").gain_A_per_mm.max()
    A.fill_between(lo.index, lo.values, hi.values, color="#257de0", alpha=0.25, lw=0, label="OpenWAAM quasi-static, four sets of melting constants")
    A.plot(ric.index, ric.gain_A_per_mm, "-", color="#257de0", lw=2, label="OpenWAAM quasi-static, built-in constants")
    for (k, d), col, ls in zip(dyn_fine.groupby("model", sort=False), ("#e0712d", "#7a2fb5"), ("--", "-")):
        A.plot(d.f_Hz, d.gain_A_per_mm, ls, color=col, lw=1.6, label=f"OpenWAAM {k}")
        B.plot(d.f_Hz, d.phase_deg, ls, color=col, lw=1.6, label=f"OpenWAAM {k}")
    A.set(xlabel="torch oscillation frequency (Hz)", ylabel="current gain |$\\Delta I$|/|$\\Delta$CTWD| (A/mm)", ylim=(0, 82),
          title="(a) gain")
    A.legend(fontsize=6.5, loc="upper left")
    B.errorbar(m.f_Hz, m.PHi_deg, yerr=4, fmt="o", color=INK, ms=5, capsize=2, label="measured (digitised)")
    B.plot(ric.index, ric.phase_deg, "-", color="#257de0", lw=2, label="OpenWAAM quasi-static")
    B.set(xlabel="torch oscillation frequency (Hz)", ylabel="phase of current relative to torch height (deg)",
          ylim=(-260, -80), title="(b) phase")
    B.legend(fontsize=6.5, loc="lower left")
    fig.suptitle("Benchmark C: current response to a vertical torch oscillation (Ushio & Mao 1997, Fig. 5a)", fontsize=9.5)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(HERE, "results", f"figure_C.{ext}"), dpi=200)


if __name__ == "__main__":
    main()
