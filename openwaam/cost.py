"""What a build costs: wire, shielding gas, electricity, machine time and operator time.

The model is the usual activity-based one for arc deposition (Martina and Williams 2015; Cunningham
et al. 2017): each activity has a duration or a quantity that the plan and the thermal history supply,
and a rate that the user supplies.

    cost = wire mass x price                       (the deposit, plus a wasted share)
         + gas flow x arc time x gas price
         + (arc energy / source efficiency + idle power x build time) x electricity price
         + build time x machine rate               (the cell: depreciation, maintenance, floor space)
         + build time x attendance x labour rate
         + set-up time x (machine rate + labour rate)

The rates are assumptions, not data. The default wire prices are supplier quotes of 2016 in pounds
(Cunningham et al. 2018, Table 1: Ti-6Al-4V 120, Inconel 718 58, 316L 12 per kg) and, for mild steel and
aluminium, values inside the ranges of Williams et al. 2016. Prices move and differ by supplier, wire
diameter and lot size; every rate should be replaced by your own. Not included: the substrate, heat
treatment, machining to final shape, inspection, and the cost of failed builds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# GBP per kg of 1.2 mm wire. See the module text for where these come from.
WIRE_PRICE = {"Ti-6Al-4V": 120.0, "IN718": 58.0, "316L": 12.0, "ER70S-6": 3.0, "Al-5356": 10.0}


@dataclass
class CostRates:
    """Rates of the cost model. All are assumptions to be replaced by the user's own."""
    wire_price: dict = field(default_factory=dict)   # per kg, by material name; overrides WIRE_PRICE
    wire_waste: float = 0.02                         # share of wire bought that is not deposited (spool ends, starts)
    gas_flow: float = 15.0                           # litres per minute while the arc is on
    gas_price: float = 0.005                         # per litre (5 per cubic metre of argon mix)
    electricity_price: float = 0.20                  # per kWh
    source_efficiency: float = 0.8                   # arc power / mains power of the welding source
    idle_power: float = 500.0                        # W drawn by robot, controller and extraction for the whole build
    machine_rate: float = 30.0                       # per hour of build
    labour_rate: float = 30.0                        # per hour of operator
    attendance: float = 0.5                          # share of the build time an operator is present
    setup_time: float = 0.5                          # hours of set-up and removal, machine and operator
    currency: str = "GBP"

    def price(self, material: str) -> float:
        for table in (self.wire_price, WIRE_PRICE):         # the short key ("316L") or the library's full name ("316L stainless steel")
            for key in sorted(table, key=len, reverse=True):
                if material == key or material.startswith(key + " "):
                    return float(table[key])
        raise KeyError(f"no wire price for {material!r}: give one with CostRates(wire_price={{{material!r}: ...}})")


PARTS = ("wire", "gas", "electricity", "machine", "labour", "setup")


def build_cost(material: str, wire_mass: float, arc_time: float, build_time: float, arc_energy_kwh: float,
               rates: CostRates | None = None) -> dict:
    """Cost of one build.

    wire_mass in kg (deposited), arc_time and build_time in seconds (build time includes the waiting between
    layers), arc_energy_kwh the electrical energy of the arc (voltage x current x arc time).
    Returns the six parts, their total, the share of each, the cost per kg deposited and the rates used.
    """
    r = rates or CostRates()
    h = build_time / 3600.0
    c = dict(
        wire=wire_mass * (1.0 + r.wire_waste) * r.price(material),
        gas=r.gas_flow * arc_time / 60.0 * r.gas_price,
        electricity=(arc_energy_kwh / r.source_efficiency + r.idle_power * h / 1000.0) * r.electricity_price,
        machine=h * r.machine_rate,
        labour=h * r.attendance * r.labour_rate,
        setup=r.setup_time * (r.machine_rate + r.labour_rate),
    )
    total = sum(c.values())
    c.update(total=total, shares={k: c[k] / total for k in PARTS}, per_kg=total / wire_mass if wire_mass > 0 else float("nan"),
             currency=r.currency, material=material, wire_mass_kg=wire_mass, build_h=h, wire_price_per_kg=r.price(material),
             note="rates are assumptions; substrate, heat treatment, machining and inspection are not included")
    return c


def cost_of_build(plan, model, material, rates: CostRates | None = None) -> dict:
    """Cost of a planned and simulated build (a BuildPlan and its ThermalModel after the run)."""
    proc, tp = plan.process, plan.toolpath
    mass = tp.deposited_volume(proc.bead_area) * material.rho
    arc_time = tp.arc_time
    return build_cost(material.name, mass, arc_time, float(model.t - model.cfg.final_cooling),
                      proc.voltage * proc.current * arc_time / 3.6e6, rates)


def cheapest_within(log, tolerance=0.02, score="score", cost="cost"):
    """Of the evaluated settings whose score is within ``tolerance`` of the best score, the cheapest.

    log: dicts with a score (lower is better) and a cost. This is how a search over process settings is turned
    into a choice on cost: the indicators decide which settings are acceptable, the cost decides among them.
    """
    best = min(e[score] for e in log)
    ok = [e for e in log if e[score] <= best + tolerance + 1e-12]
    return min(ok, key=lambda e: (e[cost], e[score]))
