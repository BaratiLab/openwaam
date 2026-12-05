"""Cost of a build: wire, gas, electricity, machine and operator time."""
import pytest

from openwaam.cost import CostRates, WIRE_PRICE, build_cost, cheapest_within

BUILD = dict(wire_mass=3.0, arc_time=3 * 3600.0, build_time=4.5 * 3600.0, arc_energy_kwh=8.0)


def test_the_total_is_the_sum_of_its_parts():
    c = build_cost("316L", **BUILD)
    parts = ("wire", "gas", "electricity", "machine", "labour", "setup")
    assert c["total"] == pytest.approx(sum(c[p] for p in parts))
    assert sum(c["shares"].values()) == pytest.approx(1.0)
    assert c["per_kg"] == pytest.approx(c["total"] / 3.0)
    assert c["currency"] == "GBP"


def test_wire_cost_is_mass_times_price_with_the_wasted_share():
    r = CostRates(wire_waste=0.05)
    c = build_cost("Ti-6Al-4V", rates=r, **BUILD)
    assert c["wire"] == pytest.approx(3.0 * 1.05 * WIRE_PRICE["Ti-6Al-4V"])


def test_wire_dominates_for_titanium_and_time_for_mild_steel():
    ti, st = build_cost("Ti-6Al-4V", **BUILD), build_cost("ER70S-6", **BUILD)
    assert ti["total"] > st["total"]
    assert ti["shares"]["wire"] > 0.5
    assert st["shares"]["machine"] + st["shares"]["labour"] > 0.5


def test_waiting_costs_machine_and_operator_time_only():
    a = build_cost("316L", **BUILD)
    b = build_cost("316L", **dict(BUILD, build_time=6.5 * 3600.0))
    assert b["machine"] > a["machine"] and b["labour"] > a["labour"]
    assert b["wire"] == a["wire"] and b["gas"] == a["gas"]


def test_an_alloy_without_a_price_needs_one():
    with pytest.raises(KeyError, match="wire price"):
        build_cost("CuNi", **BUILD)
    c = build_cost("CuNi", rates=CostRates(wire_price={"CuNi": 25.0}), **BUILD)
    assert c["wire"] == pytest.approx(3.0 * 1.02 * 25.0)


def test_the_cheapest_setting_among_those_nearly_as_good():
    log = [dict(name="a", score=0.163, cost=900.0), dict(name="b", score=0.173, cost=780.0), dict(name="c", score=0.30, cost=600.0)]
    pick = cheapest_within(log, tolerance=0.02)
    assert pick["name"] == "b"
    assert cheapest_within(log, tolerance=0.0)["name"] == "a"


def test_prices_are_found_for_the_library_names_of_the_alloys():
    from openwaam import get_material
    r = CostRates()
    for key in WIRE_PRICE:
        assert r.price(get_material(key).name) == WIRE_PRICE[key]
