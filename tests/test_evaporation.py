import numpy as np
import pytest
from openwaam.physics.evaporation import evaporation_flux
from openwaam import get_material, Process
from openwaam.partscale import ThermalModel, ThermalConfig
from openwaam.robot import Toolpath, plan_tcp_trajectory


def test_pool_flux_unchanged():
    for t in [2000., 3100., 3400.]:
        p = 101325. * np.exp(6.1e6 * .0558 / 8.314462 * (1 / 3100. - 1 / t))
        q = 6.1e6 * .82 * p * np.sqrt(.0558 / (2 * np.pi * 8.314462 * t))
        assert evaporation_flux(t, 3100., 6.1e6, .0558, .18) == q


def test_cap_and_balance():
    tp = Toolpath(travel_speed=.008)
    tp.weld([[0, 0, .002], [.02, 0, .002]])
    cfg = ThermalConfig(voxel=.002, substrate_margin=.004, goldak_a=.001)
    m = ThermalModel(get_material("ER70S-6"), Process(current=280), plan_tcp_trajectory(tp), .004, .002, cfg)
    for t in (1., 2.):
        m.run(t_end=t, verbose=False)
        assert m.Tpeak.max() == m.mat.T_boil
        assert min(m.energy_capped_J, m.energy_evaporated_J) > 0
        assert m.energy_in == pytest.approx(m.stored_energy() + m.energy_lost - m._debt, rel=1e-6)
        assert any("2%" in w for w in m.warnings)
