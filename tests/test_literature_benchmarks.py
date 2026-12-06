"""Regression tests for the literature benchmarks in examples/validation_holscher_ctwd,
examples/validation_pioneer_timing and examples/validation_arc_dynamic. They use only the
small processed files committed with the examples (no raw archives)."""
import importlib.util
import json
import os

import numpy as np
import pytest

from openwaam.cosim import CouplingConfig, arc_current
from openwaam.process import Process

EX = os.path.join(os.path.dirname(__file__), os.pardir, "examples")


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(EX, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_short_circuit_rule_needs_30_microseconds():
    h = _load("validation_holscher_ctwd/holscher_ctwd.py", "holscher_ctwd")
    dt = 2e-5
    U = np.full(100, 20.0)
    U[10:11] = 5.0          # 20 us dip: not a short circuit
    U[40:43] = 5.0          # 60 us: a short circuit
    m, starts = h.short_circuit_mask(U, dt)
    assert not m[10] and m[40:43].all() and list(starts) == [40]


def test_anchored_law_matches_cosim_arc_current():
    h = _load("validation_holscher_ctwd/holscher_ctwd.py", "holscher_ctwd")
    I_ref = 147.0
    p = Process(current=I_ref, wire_feed_speed=3.4 / 60)
    cpl = CouplingConfig(ctwd_set=h.CTWD_REF * 1e-3, arc_length=h.L_ARC * 1e-3)
    ctwd = np.array([8.0, 15.0, 25.0])
    P, ok = h.predict(ctwd, 3.4, I_ref)
    ref = [arc_current(p, cpl, c * 1e-3) for c in ctwd]
    assert ok.all() and np.allclose(P["revised"], ref, rtol=1e-9)
    assert np.allclose(P["legacy"] - I_ref, -4.0 * (ctwd - 15.0))


@pytest.mark.parametrize("wall", ["M1_30", "M1_60", "M1_240"])
def test_replayed_trajectory_keeps_measured_arc_time(wall):
    pytest.importorskip("pandas")
    if not os.path.exists(os.path.join(EX, "validation_pioneer_timing", "data", f"{wall}_events.json")):
        pytest.skip("processed PIONEER data not present")
    t = _load("validation_pioneer_timing/pioneer_timing.py", "pioneer_timing")
    ev, weld = t.load(wall)
    meas = sum(e["arc_s"] for e in ev["events"])
    for tr in (t.traj_measured(ev, weld, 32), t.traj_measured_starts(ev, 32), t.traj_nominal(float(wall.split("_")[1]), 32)):
        assert abs(tr.arc_time() - meas) / meas < 0.01
        assert np.all(np.diff(tr.t) > 0)
    starts = t.traj_measured(ev, weld, 32).layer_start_times()
    m0 = ev["events"][0]["t_on"]
    assert max(abs(starts[k] - (e["t_on"] - m0)) for k, e in enumerate(ev["events"])) < 0.1


def test_instantaneous_law_has_static_gain_and_antiphase():
    u = _load("validation_arc_dynamic/ushio_dynamic.py", "ushio_dynamic")
    a, b = u.CONST["Richardson 1994 (built-in)"]
    g, ph, I0 = u.model_response(3.0, a, b)
    p = Process(wire_feed_speed=u.WFS)
    assert abs(g + 1e-3 * p.self_regulation_slope(u.CTWD - u.ARC)) < 0.1
    assert abs(ph + 180.0) < 1.0
