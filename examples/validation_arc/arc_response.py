"""Arc response: compare OpenWAAM's arc assumptions with published wire-melting data.

Up to version 0.7 OpenWAAM had no wire-melting model. Current and wire feed were
separate inputs (150 A with 4.8 m/min in most cases), and in the co-simulation the
current followed the torch height through
    I = I0 + dI_dctwd (CTWD - CTWD_set),   dI_dctwd = -4 A/mm, no delay.
Version 0.8 takes the current from the melting relation below (Process.equilibrium_current).
This script checks both against
  * melting-rate constants measured for 1.2 mm steel wire by three groups
    (as tabulated by Fernandes & Vilarinho, COBEM 2013, Table 1) and the
    Lesnewich values quoted in NISTIR 5037 (1995),
  * 24 measured points (wire feed, mean and RMS current, energised length) for
    1.2 mm ER70S-6, flat position, from Fernandes & Vilarinho, and
  * the two current / wire-feed pairs of Elsokaty et al. (2023).
Melting rate: WFS = a I + b L I^2  (a in m/(s A), b in 1/(s A^2), L in m).
"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openwaam.cosim import CouplingConfig
from openwaam.process import Process

CONST = {  # 1.2 mm mild steel
    "Richardson et al. 1994": (2.7e-4, 5.9e-5),
    "Quintino & Allum 1984": (3.1e-4, 6.71e-5),
    "Fujimura et al. 1987": (3.1e-4, 4.8e-5),
    "Lesnewich (NISTIR 5037)": (3.67e-4, 4.79e-5),
}
# Fernandes & Vilarinho 2013, flat position: WFS m/min, I mean A, I rms A, L mm
FV = {"Ar+25%CO2": [(2.25,107.8,121.9,9.50),(2.25,104.5,114.1,9.40),(2.25,104.3,113.0,9.11),(2.25,105.0,112.9,9.15),
                    (2.86,141.9,152.2,9.59),(2.86,136.0,143.7,9.92),(2.86,136.6,144.4,9.88),(2.86,134.6,144.4,9.95),
                    (3.46,170.3,190.9,9.65),(3.46,163.6,174.7,10.40),(3.46,160.8,168.6,10.64),(3.46,158.7,167.2,10.90)],
      "CO2": [(2.25,110.6,130.6,8.54),(2.25,105.2,116.2,9.30),(2.25,102.6,116.2,7.73),(2.25,90.6,108.1,9.43),
              (2.86,134.8,175.1,7.47),(2.86,143.8,161.6,8.95),(2.86,141.8,152.0,9.41),(2.86,137.1,149.0,9.52),
              (3.46,152.9,191.5,9.91),(3.46,163.0,188.9,9.87),(3.46,153.4,174.4,10.36),(3.46,160.1,172.5,10.90)]}
ELS = [(4.0, 164.0), (4.7, 190.0)]          # Elsokaty et al. 2023: WFS m/min, A (CTWD not reported)

def wfs(a, b, I, L, Irms=None):
    Irms = I if Irms is None else Irms
    return a * I + b * L * Irms ** 2
def current(a, b, v, L):                    # steady current for a wire feed v and extension L
    return (-a + np.sqrt(a * a + 4 * b * L * v)) / (2 * b * L)
def slope(a, b, I, L):                      # dI/dL at constant wire feed, A/m
    return -b * I * I / (a + 2 * b * L * I)

out = {}
# 1. measured points against each set of constants
pts = np.array(FV["Ar+25%CO2"] + FV["CO2"]); v = pts[:, 0] / 60; Im, Ir, L = pts[:, 1], pts[:, 2], pts[:, 3] * 1e-3
out["points"] = {}
for k, (a, b) in CONST.items():
    e = wfs(a, b, Im, L, Ir) / v - 1
    out["points"][k] = dict(mean_err_pct=float(100 * e.mean()), rms_err_pct=float(100 * np.sqrt((e ** 2).mean())),
                            min=float(100 * e.min()), max=float(100 * e.max()))
out["elsokaty_implied_extension_mm"] = {k: [float(1e3 * (w / 60 - a * I) / (b * I * I)) for w, I in ELS] for k, (a, b) in CONST.items()}
# 2. OpenWAAM operating points
cpl = CouplingConfig(); p0 = Process(); OLD_SLOPE = -4000.0; OLD = (150.0, 0.08)
L0 = cpl.ctwd_set - 3e-3                    # extension = CTWD - arc length (3 mm in the melt-pool solver)
ops = {"demonstrations (140 A, 3.6 m/min)": (140.0, 0.060), "cases up to 0.7 (150 A, 4.8 m/min)": OLD,
       f"cases from 0.8 ({p0.current:.0f} A, {p0.wire_feed_speed*60:.1f} m/min)": (p0.current, p0.wire_feed_speed)}
out["operating_points"] = {}
for name, (I, w) in ops.items():
    out["operating_points"][name] = {k: dict(current_at_12mm_A=float(current(a, b, w, L0)), extension_needed_mm=float(1e3 * (w - a * I) / (b * I * I)),
                                             slope_A_per_mm=float(1e-3 * slope(a, b, I, L0))) for k, (a, b) in CONST.items()}
out["old_slope_A_per_mm"] = OLD_SLOPE * 1e-3
from openwaam.cosim import arc_current
pd = Process(current=140.0, wire_feed_speed=0.06)
out["new_slope_A_per_mm_at_140A"] = float(arc_current(pd, cpl, cpl.ctwd_set + 5e-4) - arc_current(pd, cpl, cpl.ctwd_set - 5e-4))
out["extension_m"] = L0
Is = np.linspace(80, 320, 200)
out["current_where_slope_is_minus4"] = {k: float(np.interp(4.0, -1e-3 * slope(a, b, Is, L0), Is)) for k, (a, b) in CONST.items()}
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "arc_response.json", "w"), indent=1)

# figure
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
c = ["#14181F", "#5B6672", "#8A6A5A", "#F2681F"]
A = ax[0]
for g, m in (("Ar+25%CO2", "o"), ("CO2", "s")):
    d = np.array(FV[g]); A.plot(d[:, 1], d[:, 0], m, ms=5, mfc="none", color="k", label=f"measured, {g} (short circuit, L = 7.5-11 mm)")
A.plot([I for _, I in ELS], [w for w, _ in ELS], "D", color="#FFB627", mec="k", ms=7, label="measured, Elsokaty et al. (CTWD not given)")
I = np.linspace(80, 220, 100)
for (k, (a, b)), col in zip(CONST.items(), c):
    A.plot(I, 60 * wfs(a, b, I, 0.010), color=col, lw=1.3, label=f"{k}, L = 10 mm")
A.plot([OLD[0]], [OLD[1] * 60], "X", color="0.6", ms=10, mec="k", label="OpenWAAM cases up to 0.7")
A.plot([140, p0.current], [3.6, p0.wire_feed_speed * 60], "*", color="#F2681F", ms=14, mec="k", label="OpenWAAM inputs, 0.8")
A.set_xlabel("mean current (A)"); A.set_ylabel("wire feed speed (m/min)"); A.set_title("(a) wire feed against current, 1.2 mm steel"); A.set_ylim(1.4, 8.2); A.legend(fontsize=6.3, loc="upper left")
A = ax[1]
I = np.linspace(100, 300, 100)
for (k, (a, b)), col in zip(CONST.items(), c):
    A.plot(I, 1e-3 * slope(a, b, I, L0), color=col, lw=1.4, label=k)
A.axhline(OLD_SLOPE * 1e-3, color="0.5", ls="--", lw=1.6, label="OpenWAAM up to 0.7: constant -4 A/mm")
A.plot(I, [1e-3 * Process(current=i).self_regulation_slope(L0, current=i) for i in I], color="#F2681F", ls=":", lw=3, label="OpenWAAM 0.8")
A.axvline(140, color="0.6", lw=0.8, ls=":")
A.set_xlabel("current (A)"); A.set_ylabel("dI / dCTWD at constant wire feed (A/mm)"); A.set_title("(b) self-regulation slope, extension 12 mm"); A.legend(fontsize=6.8)
A = ax[2]
ct = np.linspace(10, 22, 50)
for (k, (a, b)), col in zip(CONST.items(), c):
    v140 = wfs(a, b, 140.0, L0)
    A.plot(ct, current(a, b, v140, ct * 1e-3 - 3e-3), color=col, lw=1.4, label=k)
A.plot(ct, 140 + OLD_SLOPE * (ct * 1e-3 - cpl.ctwd_set), color="0.5", ls="--", lw=1.6, label="OpenWAAM up to 0.7")
A.plot(ct, [arc_current(pd, cpl, c_ * 1e-3) for c_ in ct], color="#F2681F", ls=":", lw=3, label="OpenWAAM 0.8")
A.set_xlabel("CTWD (mm)"); A.set_ylabel("current (A)"); A.set_title("(c) current against torch height, 140 A at 15 mm"); A.legend(fontsize=6.8)
for a_ in ax: a_.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(sys.argv[2] if len(sys.argv) > 2 else "arc_validation.png", dpi=170)
