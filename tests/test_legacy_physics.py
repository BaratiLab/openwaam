"""Bitwise 0.15 checkpoints at 2 s, before running multi-hour examples."""
import numba
from openwaam import Process, get_material
from openwaam.partscale import ThermalModel, ThermalConfig
from openwaam.robot import Toolpath, plan_tcp_trajectory, BeadModel


def checkpoints():
    for name, length, layers, dz, dx, plate, temp, I, V, eta, v, wire, feed, width, hbase in [
        ("Ding", .15, 4, .002, .001, (.15,.06), 297.,124.77,20.,.9,.00833,.0008,10,.005,300),
        ("M1_60",.185,32,.05/32,.002,(.25,.15),294.4133332888285,131.,13.4,.8,.01,.0012,4,.005,30),
        ("impeller",.16,36,.0019688073002888146,.003,(.26,.26),300.,157.,18.,.75,.006,.0012,3.6,.005629570187107131,200)]:
        proc = Process(I,V,eta,feed/60,wire,v)
        mat = get_material("Ti-6Al-4V" if name == "impeller" else "ER70S-6")
        if name == "impeller":
            from openwaam.parts import Impeller
            geom = Impeller(height=layers*dz, blade_thickness=width)
            tp = Toolpath.from_contours(geom.layers(dz,width)[:1],dz,v,BeadModel.from_process(proc),bead_width=width)
        else:
            tp = Toolpath.wall(length,layers,dz,v,BeadModel(width=width,height=.003),alternate=False,interpass_dwell=60.)
        cfg = getattr(ThermalConfig, "legacy", ThermalConfig)(voxel=dx, substrate_size=plate,
            substrate_thickness=.012, T_ambient=temp,T_substrate=temp, pool_conductivity_factor=3.,
            h_base=hbase, probes={"V": (.5*length,.01,-.01)})
        m = ThermalModel(mat,proc,plan_tcp_trajectory(tp,ds=.001),width,dz,cfg).run(t_end=2.,verbose=False)
        yield name, (m.summary()["peak_temperature"], m.energy_lost, m.probe_T["V"][-1])


def test_legacy_checkpoints():
    # Pin reduction order. Checked against git archive ec5388d on 1,2,3,4,8 threads.
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        assert dict(checkpoints()) == GOLDEN
    finally:
        numba.set_num_threads(previous)


GOLDEN = {'Ding': (3058.3246290302213, 86.31906402576907, 297.0),
          'M1_60': (2245.100195223626, 27.505388419329428, 294.4133332888285),
          'impeller': (3732.0693384629376, 189.89978617505005, 300.0000557451663)}
