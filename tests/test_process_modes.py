import pytest
from openwaam import Process, get_material
from openwaam.server.jobs import JobSpec


def test_power_precedence():
    assert Process().efficiency == .8
    with pytest.warns(UserWarning, match="arc_power_W"):
        assert Process(transfer_mode="cmt").efficiency == .85
    assert Process(transfer_mode="gtaw", efficiency=.7, arc_power_W=1000).power == 700
    assert JobSpec.from_form(dict(transfer_mode="cmt", arc_power_W="1000")).process().power == 850
    with pytest.raises(ValueError):
        Process(transfer_mode="unknown")
    assert "rho" in get_material("Al-5356").provenance
