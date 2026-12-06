"""Wire melting and the arc's response to torch height."""
import glob
import os

import numpy as np
import pytest
import yaml

from openwaam.process import Process

CASES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "openwaam", "cases", "*.yaml")))


def test_feed_and_current_are_inverse():
    p = Process(wire_feed_speed=0.06)
    current = p.equilibrium_current(extension=0.012)
    assert p.melting_rate(current, 0.012) == pytest.approx(0.06, rel=1e-9)


@pytest.mark.parametrize("feed_m_min, measured_A", [(4.0, 164.0), (4.7, 190.0)])
def test_current_matches_measured_pairs(feed_m_min, measured_A):
    # 1.2 mm ER70S-6, Elsokaty et al. 2023; the extension is not reported, 13 mm assumed
    p = Process(wire_feed_speed=feed_m_min / 60.0)
    assert p.equilibrium_current(0.013) == pytest.approx(measured_A, rel=0.08)


def test_melting_rate_matches_measurements():
    # Fernandes & Vilarinho 2013, flat, Ar+25%CO2: means of four runs per wire feed
    p = Process()
    for feed, mean_A, rms_A, ext in [(2.25, 105.4, 115.5, 9.29e-3), (2.86, 137.3, 146.2, 9.84e-3), (3.46, 163.4, 175.4, 10.4e-3)]:
        assert 60 * p.melting_rate(mean_A, ext, rms_current=rms_A) == pytest.approx(feed, rel=0.10)


def test_slope_is_derivative_of_current():
    p = Process(wire_feed_speed=0.06)
    L, d = 0.012, 1e-5
    fd = (p.equilibrium_current(L + d) - p.equilibrium_current(L - d)) / (2 * d)
    assert p.self_regulation_slope(L) == pytest.approx(fd, rel=1e-4)


def test_slope_at_140_A():
    p = Process(current=140.0)
    slope = p.self_regulation_slope(0.012, current=140.0) * 1e-3       # A/mm
    assert -3.0 < slope < -1.5


def test_constants_scale_with_diameter():
    a, b = Process(wire_diameter=0.8e-3).melting_constants()
    assert a == pytest.approx(5.5e-4, rel=0.2) and b == pytest.approx(35e-5, rel=0.2)   # Richardson et al., 0.8 mm


def test_user_constants_override():
    p = Process(melting_a=3.1e-4, melting_b=4.8e-5)
    assert p.melting_constants() == (3.1e-4, 4.8e-5)


def test_default_process_is_consistent():
    p = Process()
    assert p.current == pytest.approx(p.equilibrium_current(0.012), rel=0.15)


@pytest.mark.parametrize("path", CASES, ids=[os.path.basename(c) for c in CASES])
def test_shipped_cases_are_consistent(path):
    proc = (yaml.safe_load(open(path)) or {}).get("process")
    if not proc or "wire_feed_speed" not in proc:
        pytest.skip("no wire feed in this case")
    p = Process(**{k: v for k, v in proc.items() if k in Process.__dataclass_fields__})
    assert p.current == pytest.approx(p.equilibrium_current(0.012), rel=0.15)


def test_coupling_uses_wire_melting():
    from openwaam.cosim import CouplingConfig, arc_current
    p, cpl = Process(current=140.0, wire_feed_speed=0.06), CouplingConfig()
    assert cpl.dI_dctwd is None
    assert arc_current(p, cpl, cpl.ctwd_set) == pytest.approx(140.0)
    per_mm = arc_current(p, cpl, cpl.ctwd_set + 1e-3) - 140.0
    assert -3.0 < per_mm < -1.5


def test_coupling_still_accepts_a_fixed_slope():
    from openwaam.cosim import CouplingConfig, arc_current
    p, cpl = Process(current=140.0, wire_feed_speed=0.06), CouplingConfig(dI_dctwd=-4000.0)
    assert arc_current(p, cpl, cpl.ctwd_set + 1e-3) == pytest.approx(136.0)


def test_height_sensing_inverts_the_arc_law():
    from openwaam.cosim import CouplingConfig, arc_current, ctwd_from_current
    p, cpl = Process(current=140.0, wire_feed_speed=0.06), CouplingConfig()
    for ctwd in (0.012, 0.015, 0.019):
        assert ctwd_from_current(p, cpl, arc_current(p, cpl, ctwd)) == pytest.approx(ctwd, abs=1e-7)


# ---- dynamic arc (openwaam.arc), 0.13 ----
from openwaam.arc import ArcCircuit, DynamicArc  # noqa: E402


def _ushio():
    return Process(current=195.0, wire_feed_speed=86.8e-3)


def test_dynamic_arc_holds_its_steady_state():
    arc = DynamicArc(_ushio(), 0.020, 195.0)
    r = arc.simulate(np.array([0.0, 0.5]), np.array([0.020, 0.020]))
    assert r.current[-1] == pytest.approx(195.0, abs=0.05)


def test_dynamic_arc_tends_to_self_regulation_slowly_and_to_the_circuit_quickly():
    p, c = _ushio(), ArcCircuit()
    arc = DynamicArc(p, 0.020, 195.0, c)
    g_slow, ph_slow = arc.frequency_response(0.02, periods=3, settle=1)
    g_fast, ph_fast = arc.frequency_response(5.0)
    assert g_slow == pytest.approx(abs(p.self_regulation_slope(arc.Le0, 195.0)), rel=0.15) and ph_slow < -165
    R = c.source_slope + c.cable_resistance + c.arc_resistance + c.wire_resistance(p, arc.Le0)
    assert g_fast == pytest.approx(c.arc_field / R, rel=0.15)
    assert g_fast > 4 * g_slow


def test_dip_transfer_averaging_raises_the_gain():
    p = _ushio()
    g_open, _ = DynamicArc(p, 0.020, 195.0, ArcCircuit()).frequency_response(4.0)
    g_dip, _ = DynamicArc(p, 0.020, 195.0, ArcCircuit(short_circuit=True)).frequency_response(4.0)
    assert g_dip > 1.2 * g_open


def test_dynamic_arc_refuses_an_impossible_set_point():
    with pytest.raises(ValueError):
        DynamicArc(Process(current=60.0, wire_feed_speed=86.8e-3), 0.020)
