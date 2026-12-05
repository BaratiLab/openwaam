"""Certify a flanged hub: plan, simulate, map possible defects, estimate distortion, check, seal, verify.

Run:  python examples/certification/certify_hub.py     (about 2.5 minutes)
"""
import numpy as np, time, json
from openwaam.solids import VoxelSolid
from openwaam.certify import certify_part, verify_record, compare_with_log
# a flanged hub: a 120 mm flange 12 mm thick carrying a 70 mm hub 48 mm tall with a 30 mm bore
z = np.array([0.0, 0.012, 0.012, 0.060]); ro = np.array([0.060, 0.060, 0.035, 0.035]); ri = np.full(4, 0.015)
part = VoxelSolid.revolve(z, ro, ri, h=1.5e-3, name="flanged hub")
t = time.time()
rec = certify_part(part, material="ER70S-6", outdir="hub", voxel=3e-3, interpass_temperature=473.15, distortion="block",
                   part_id="HUB-0001", operator="Barati Farimani Lab", verbose=False)
print("seconds", round(time.time() - t), rec["verdict"], rec["failed_checks"], rec["not_evaluated"])
for c in rec["checks"]: print(f"  {c['id']:32s} {c['value']} / {c['limit']} {c['unit']}: {c['result']}")
print(json.dumps(rec["evidence"]["defect_map"]["summary"], indent=0)[:700])
print(rec["evidence"]["defect_map"]["regions"][:3])
print(verify_record("hub/record.json"))
import csv
p = rec["process"]
with open("hub/build_log.csv", "w", newline="") as fh:        # an invented log, to show the comparison
    w = csv.writer(fh); w.writerow(["layer", "current_A", "voltage_V", "travel_speed_mm_s", "interpass_temperature_C"])
    for l in rec["layers"]:
        k = l["index"]
        w.writerow([k, p["current_A"] if k != 12 else round(p["current_A"] * 1.2), p["voltage_V"], round(p["travel_speed_mm_s"], 2), 150 if k != 20 else 262])
ab = compare_with_log("hub/record.json", "hub/build_log.csv")
print(ab["as_built"]["verdict"], [(d["layer"], d["quantity"]) for d in ab["as_built"]["deviations"]])
