"""Grid dependence of the defect map on a 40 x 40 x 12 mm steel block (docs/certification.md).

One thermal run per voxel size (3, 2, 1.5 mm), then the map with the 0.12 rules (lack of fusion at the
voxel centre, gas entrapment on at 800-2500 K/s) and with the 0.13 defaults (at the shared face, gas
entrapment off). Output: results/defect_grid_block.json.
"""
import json
import os

from openwaam import Process, get_material
from openwaam.defects import DefectCriteria, DefectMapCriteria, defect_map
from openwaam.partscale import ThermalConfig, ThermalModel
from openwaam.robot import BeadModel, Toolpath, plan_tcp_trajectory

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = {"0.12": (DefectCriteria(fusion_at="centre"), DefectMapCriteria(gas_entrapment=(800.0, 2500.0))),
         "0.13": (DefectCriteria(), DefectMapCriteria())}


def main():
    mat, proc = get_material("ER70S-6"), Process()
    bead = BeadModel.from_process(proc)
    layers = max(1, round(12e-3 / bead.layer_height_multibead))
    tp = Toolpath.block(0.040, 0.040, layers, proc.travel_speed, bead)
    traj = plan_tcp_trajectory(tp)
    out = dict(layers=layers, layer_height_mm=bead.layer_height_multibead * 1e3, results={})
    for vox in (3e-3, 2e-3, 1.5e-3):
        m = ThermalModel(mat, proc, traj, bead.width, tp.layer_height, ThermalConfig(voxel=vox))
        m.run(verbose=False)
        f = m.fields()
        r = {}
        for name, (c, mc) in RULES.items():
            s = defect_map(f, c, mc).summary()
            r[name] = dict(lack_of_fusion=s["lack_of_fusion"]["fraction"], porosity=s["porosity"]["fraction"])
        out["results"][f"{vox * 1e3:g} mm"] = r
        print(vox, r, flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "defect_grid_block.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
