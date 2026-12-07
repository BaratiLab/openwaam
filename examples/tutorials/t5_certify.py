"""Tutorial 5. A build record with pass or fail checks, and what the build costs.

    python examples/tutorials/t5_certify.py        (about 3 minutes)
"""
import os

import numpy as np
import matplotlib.pyplot as plt

from common import ACCENT, COOL, INK, MATERIAL, OUT, PROCESS, WARM, hub, save
from openwaam import get_material
from openwaam.certify import AcceptanceCriteria, certify_part, verify_record
from openwaam.cost import WIRE_PRICE, build_cost

# 1. limits: yours to set. Anything left at None is reported but not judged.
limits = AcceptanceCriteria(max_distortion_mm=3.0, max_build_time_s=3 * 3600)

# 2. plan, simulate, map defects, estimate distortion, check, and seal the record
out = os.path.join(OUT, "hub_record")
rec = certify_part(hub(), material=MATERIAL, process=PROCESS, outdir=out, voxel=3e-3, interpass_temperature=473.15, distortion="block",
                   criteria=limits, part_id="HUB-0001", operator="tutorial", verbose=False)
print("verdict:", rec["verdict"])
for c in rec["checks"]:
    if c["id"].startswith("pool_"):
        continue                      # melt-pool checks need a melt-pool run; see docs/certification.md
    print("  %-28s %-14s value %s, limit %s %s" % (c["id"], c["result"], c["value"], c["limit"], c["unit"]))
print("record intact:", verify_record(os.path.join(out, "record.json")))
print("files:", sorted(os.listdir(out)))

# picture: the checks as a table
colour = {"pass": "#15803d", "fail": "#b91c1c", "not evaluated": "#6b7280"}
rows = [(c["description"], "" if c["value"] is None else f"{c['value']:.3g}", "" if c["limit"] is None else f"{c['limit']:.3g}", c["unit"], c["result"]) for c in rec["checks"] if not c["id"].startswith("pool_")]
fig, ax = plt.subplots(figsize=(12, 0.34 * len(rows) + 1.0)); ax.axis("off")
tb = ax.table(cellText=rows, colLabels=["Check", "Value", "Limit", "Unit", "Result"], loc="center", cellLoc="left", colWidths=[0.48, 0.09, 0.09, 0.2, 0.14])
tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.35)
for (r, c), cell in tb.get_celld().items():
    cell.set_edgecolor("#d1d5db")
    if r == 0: cell.set_text_props(weight="bold"); cell.set_facecolor("#f3f4f6")
    elif c == 4: cell.set_text_props(color=colour[rows[r - 1][4]], weight="bold")
ax.set_title(f"Build record HUB-0001: {rec['verdict']}", loc="left")
save(fig, "t5_checks.png")

# 3. cost of this build, and of the same build in other wires
c = rec["evidence"]["cost"]
parts = ["wire", "gas", "electricity", "machine", "labour", "setup"]
cur, plan = c["currency"], rec["plan"]
print("cost %.0f %s (%.0f per kg deposited)" % (c["total"], cur, c["per_kg"]))
print({k: round(c[k], 1) for k in parts})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
vals = [c[k] for k in parts]
ax[0].barh(parts[::-1], vals[::-1], color=[COOL, COOL, COOL, WARM, WARM, ACCENT])
ax[0].set(title=f"What the hub costs in {MATERIAL}: {c['total']:.0f} {cur}", xlabel=cur)
alloys = ["ER70S-6", "316L", "IN718", "Ti-6Al-4V"]
tot = []
for a in alloys:
    m = get_material(a)
    mass = c["wire_mass_kg"] * m.rho / get_material(MATERIAL).rho          # same volume of metal
    tot.append(build_cost(m.name, mass, plan["arc_time_s"], plan["build_time_s"], plan["energy_kWh"])["total"])
ax[1].bar(alloys, tot, color=INK)
ax[1].set(title="Same part and schedule, other wires", ylabel=cur)
save(fig, "t5_cost.png")
