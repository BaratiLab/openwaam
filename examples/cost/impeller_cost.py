"""Cost of a build, and how it moves with the alloy and with the waiting between layers.

Run:  python examples/cost/impeller_cost.py
The numbers are those of the impeller of the documentation (36 layers, 68.5 m of bead, 3 h 10 min of arc).
"""
from openwaam.cost import CostRates, build_cost, cheapest_within

VOLUME, ARC_S, ARC_KWH = 7.595e-4, 11421.0, 157 * 18 * 11421.0 / 3.6e6       # m3 of wire, s of arc, kWh of arc
BUILD_H = {"IN718": 4.64, "Ti-6Al-4V": 4.45, "316L": 4.39}                   # from the thermal model, 200 C interpass limit
RHO = {"IN718": 8190.0, "Ti-6Al-4V": 4200.0, "316L": 7300.0}                 # densities of the material library

for alloy, h in BUILD_H.items():
    c = build_cost(alloy, VOLUME * RHO[alloy], ARC_S, h * 3600, ARC_KWH)
    print(f"{alloy:10s} {c['total']:6.0f} {c['currency']}  wire {100 * c['shares']['wire']:.0f} %  per kg {c['per_kg']:.0f}")

# your own rates
mine = CostRates(wire_price={"Ti-6Al-4V": 160.0}, machine_rate=45.0, labour_rate=55.0, attendance=0.25, currency="USD")
print(build_cost("Ti-6Al-4V", VOLUME * RHO["Ti-6Al-4V"], ARC_S, 4.45 * 3600, ARC_KWH, mine)["total"])

# closing a search on cost: the cheapest of the settings that score nearly as well as the best
log = [dict(interpass_C=100, score=0.163, cost=707.0), dict(interpass_C=200, score=0.163, cost=613.0), dict(interpass_C=300, score=0.173, cost=583.0)]
print(cheapest_within(log, tolerance=0.02))
