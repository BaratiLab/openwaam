"""openwaam.ml: an experimental bead-size estimator trained on published single-bead measurements.

It is a separate section: the simulation code must not depend on it.
"""
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from openwaam.ml import BeadModel, alloy_properties, load_beads, load_sources


def test_the_simulation_package_does_not_load_the_ml_section():
    code = "import openwaam, openwaam.certify, openwaam.workflow, sys; print('openwaam.ml' in sys.modules, 'sklearn' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out[-2:] == ["False", "False"]


def test_the_packaged_beads_are_the_screened_literature_set():
    b = load_beads()
    assert len(b) > 450
    for col in ("source", "alloy", "process", "wire_mm", "wfs_m_min", "ts_mm_s", "width_mm", "height_mm", "deposit_mm2"):
        assert b[col].notna().all(), col
    assert {"stainless", "steel", "titanium", "aluminium", "magnesium"} <= set(b.family)
    # every bead's section agrees with the wire fed per length, which is how the set was screened
    assert b.fill.between(0.45, 1.05).all()
    assert len(load_beads(screened=False)) > len(b)


def test_every_source_has_a_reference():
    src = load_sources().set_index("source")
    for s in load_beads(screened=False).source.unique():
        assert s in src.index, s
        assert str(src.loc[s, "reference"]).startswith(("10.", "http")), s


def test_alloy_properties_refuse_an_alloy_they_do_not_know():
    assert alloy_properties("ER70S-6")["group"] == "carbon / low-alloy steel"
    assert alloy_properties("Ti-6Al-4V (TC4)")["conductivity_W_mK"] < alloy_properties("316L")["conductivity_W_mK"]
    with pytest.raises(ValueError, match="unobtainium"):
        alloy_properties("unobtainium")


def test_three_measured_steel_beads_the_model_never_saw():
    b = load_beads()
    m = BeadModel().fit(b[b.source != "Elsokaty 2023"])
    measured = [(4.0, 11.0, 17.8, 164, 5.0, 1.6), (4.0, 6.0, 17.8, 164, 7.0, 2.2), (4.7, 5.0, 19.0, 190, 9.0, 3.0)]
    for wfs, ts, v, i, w, h in measured:
        p = m.predict("ER70S-6", wire_mm=1.2, wfs_m_min=wfs, ts_mm_s=ts, V=v, I=i)
        assert abs(p["width_mm"] - w) / w < 0.25
        assert abs(p["height_mm"] - h) / h < 0.25
        assert p["in_range"] is True and p["calibrated"] is False


def test_voltage_and_current_may_be_left_out():
    m = BeadModel().fit(load_beads())
    p = m.predict("316L", wire_mm=1.2, wfs_m_min=5.0, ts_mm_s=6.0)
    assert 3.0 < p["width_mm"] < 15.0 and 1.0 < p["height_mm"] < 6.0


def test_a_setting_outside_the_data_is_flagged():
    m = BeadModel().fit(load_beads())
    p = m.predict("ER70S-6", wire_mm=1.2, wfs_m_min=30.0, ts_mm_s=1.0)
    assert p["in_range"] is False


def test_calibration_is_one_factor_per_quantity_from_the_users_own_beads():
    b = load_beads()
    m = BeadModel().fit(b[b.source != "Wu 2020"])
    own = b[b.source == "Wu 2020"].copy()
    cal = own.iloc[:8].copy()
    pred = m.predict_frame(cal)
    cal["width_mm"] = 1.2 * pred.width_mm.values            # a cell whose beads are a fifth wider and a tenth lower than the model says
    cal["height_mm"] = 0.9 * pred.height_mm.values
    factors = m.calibrate(cal)
    assert factors["width"] == pytest.approx(1.2, rel=1e-6) and factors["height"] == pytest.approx(0.9, rel=1e-6)
    after = m.predict_frame(cal)
    assert np.allclose(after.width_mm, cal.width_mm) and np.allclose(after.height_mm, cal.height_mm)
    assert m.predict("Union NiMoCr HSLA solid wire", 1.2, 5.0, 6.0)["calibrated"] is True
    m.calibrate(None)
    assert np.allclose(m.predict_frame(cal).width_mm, pred.width_mm)


def test_calibrating_on_a_new_cells_beads_reduces_its_error():
    b = load_beads()
    m = BeadModel().fit(b[b.source != "Uddin 2026"])
    own = b[b.source == "Uddin 2026"].sample(frac=1.0, random_state=0)
    cal, rest = own.iloc[:10], own.iloc[10:]
    err = lambda: float(np.median(np.abs(m.predict_frame(rest).width_mm.values - rest.width_mm.values) / rest.width_mm.values))
    before = err()
    m.calibrate(cal)
    assert err() < before


def test_a_model_can_be_trained_on_beads_that_all_lack_current():
    own = load_beads()
    own = own[own.source == "Uddin 2026"]                  # voltage given, current never
    assert own.I.isna().all()
    m = BeadModel().fit(own.iloc[:120])
    p = m.predict_frame(own.iloc[120:])
    assert np.isfinite(p.width_mm).all() and np.isfinite(p.height_mm).all()
