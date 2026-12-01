"""Run the two-way co-simulation and record what the animation needs."""
import numpy as np, sys
from openwaam import Process, get_material
from openwaam.cosim import CouplingConfig, RobotMeltPoolCoSim
from openwaam.meltpool import MeltPoolConfig
from openwaam.robot.kinematics import translate

h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3e-3
t_end = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
out = sys.argv[3] if len(sys.argv) > 3 else "rec.npz"
cfg = MeltPoolConfig(h=h, lx=22.2e-3, ly=12e-3, lz=9e-3, substrate_thickness=3.9e-3,
                     torch_x0=5.1e-3, torch_y0=6e-3, symmetry_y=False)
cs = RobotMeltPoolCoSim(get_material("ER70S-6"), Process(), cfg, length=0.012, weave_amplitude=0.002,
                        weave_frequency=3.0, part_frame=translate(1.0, 0.0, 0.35), coupling=CouplingConfig())
sim = cs.sim
jc = int(cfg.torch_y0 / h)
R = dict(t=[], T=[], a=[], u=[], w=[], H=[], pool=[], tip=[], q=[], ctwd=[], cur=[], dz=[], Tx=[], ax=[])
DT = 0.004
nxt = [0.0]

def rec(c, tip, ctwd, cur, dz):
    if sim.t < nxt[0]:
        return
    nxt[0] += DT
    a = sim.interior(sim.alpha); T = sim.interior(sim.T); v = sim.cell_velocity()
    R["t"].append(sim.t); R["T"].append(T[:, jc, :].astype("f4")); R["a"].append(a[:, jc, :].astype("f4"))
    R["u"].append(v[:, jc, :, 0].astype("f4")); R["w"].append(v[:, jc, :, 2].astype("f4"))
    R["H"].append((a.sum(axis=2) * h - cfg.substrate_thickness).astype("f4"))
    R["pool"].append(sim.liquid_mask().any(axis=2))
    ix = min(max(int((tip[0] + cfg.torch_x0 - 2.5e-3) / h), 0), sim.nx - 1)
    R["Tx"].append(T[ix].astype("f4")); R["ax"].append(a[ix].astype("f4"))
    R["tip"].append(tip); R["q"].append(c.cell.joints()[0]); R["ctwd"].append(ctwd); R["cur"].append(cur); R["dz"].append(dz)
    if len(R["t"]) % 50 == 0:
        np.savez_compressed(out, **{k: np.array(x) for k, x in R.items()}, h=h, plan_q=c.planned.q, plan_t=c.planned.t,
                            plan_pos=c.planned.pos, z_ref=c.z_ref, Ts=sim.mat.T_solidus)
        print("saved", len(R["t"]), "t", sim.t, flush=True)

cs.run(t_end=t_end, verbose=False, on_step=rec)
np.savez_compressed(out, **{k: np.array(x) for k, x in R.items()}, h=h, plan_q=cs.planned.q, plan_t=cs.planned.t,
                    plan_pos=cs.planned.pos, z_ref=cs.z_ref, Ts=sim.mat.T_solidus)
print("done", len(R["t"]), cs.sim.bead_metrics())
cs.close()
