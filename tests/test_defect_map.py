"""The defect map: where lack of fusion and porosity are possible, as regions with a place and a size."""
import numpy as np
import pytest

from openwaam.defects import DefectMapCriteria, defect_map


def _fields(n=(12, 12, 8), d=2e-3):
    """A solid block laid layer by layer, sound everywhere."""
    born = np.ones(n, bool)
    k = np.arange(n[2])[None, None, :] * np.ones(n)
    return dict(born=born, layer=k.astype(int), t_act=k * 100.0 + np.arange(n[0])[:, None, None] * 1.0,
                peak_temperature=np.full(n, 2000.0), time_liquid=np.full(n, 3.0), time_above_critical=np.zeros(n),
                reheat_peak=np.full(n, 1900.0), solidification_time=np.full(n, 1.0), cooling_rate=np.full(n, 150.0),
                landing_temperature=np.full(n, 500.0), plate_reheat_peak=np.full(n[:2], 1900.0),
                x=(np.arange(n[0]) + 0.5) * d, y=(np.arange(n[1]) + 0.5) * d, z=(np.arange(n[2]) + 0.5) * d,
                d=np.array([d, d, d]), T_critical=1373.0, T_solidus=1750.0, T_liquidus=1800.0, T_boil=3100.0)


def test_a_sound_block_has_no_regions():
    m = defect_map(_fields())
    assert m.regions == [] and m.kind.max() == 0
    assert m.summary()["lack_of_fusion"]["fraction"] == 0.0 and m.summary()["porosity"]["fraction"] == 0.0


def test_unmelted_metal_inside_the_part_becomes_a_lack_of_fusion_region():
    f = _fields()
    f["reheat_peak"][4:7, 5:7, 2] = 1200.0                    # covered by the next layer but never remelted
    m = defect_map(f)
    lof = [r for r in m.regions if r["type"] == "lack_of_fusion"]
    assert len(lof) == 1 and lof[0]["voxels"] == 6
    assert lof[0]["volume_mm3"] == pytest.approx(6 * 8.0)
    assert lof[0]["centroid_mm"] == pytest.approx([11.0, 12.0, 5.0])
    assert lof[0]["layers"] == [2, 2]
    assert np.all(m.kind[4:7, 5:7, 2] == 1) and (m.kind == 1).sum() == 6


def test_metal_that_froze_too_fast_or_boiled_becomes_a_porosity_region():
    f = _fields()
    f["cooling_rate"][8:10, 2:4, 5] = 5000.0                  # froze before gas could leave
    f["peak_temperature"][1, 9, 6] = 3100.0                   # reached boiling
    m = defect_map(f, map_criteria=DefectMapCriteria(gas_entrapment=(800.0, 2500.0)))   # gas entrapment is opt-in
    por = sorted((r for r in m.regions if r["type"] == "porosity"), key=lambda r: -r["voxels"])
    assert [r["voxels"] for r in por] == [4, 1]
    assert por[0]["cause"] == "gas entrapment" and por[1]["cause"] == "vaporisation"
    assert (m.kind == 2).sum() == 5


def test_poor_fusion_to_the_plate_is_reported_in_the_first_layer():
    f = _fields()
    f["plate_reheat_peak"][2:5, 2:4] = 900.0                  # the plate under the first layer never melted
    m = defect_map(f)
    lof = [r for r in m.regions if r["type"] == "lack_of_fusion"]
    assert len(lof) == 1 and lof[0]["layers"] == [0, 0] and lof[0]["voxels"] == 6 and lof[0]["cause"] == "not fused to the plate"


def test_regions_are_sorted_by_size_and_small_ones_can_be_dropped():
    f = _fields()
    f["reheat_peak"][4:7, 5:7, 2] = 1200.0
    f["reheat_peak"][9, 9, 4] = 1200.0
    assert [r["voxels"] for r in defect_map(f).regions] == [6, 1]
    assert [r["voxels"] for r in defect_map(f, map_criteria=DefectMapCriteria(min_region_voxels=2)).regions] == [6]


def test_map_writes_a_picture_a_table_and_a_volume_file(tmp_path):
    f = _fields()
    f["reheat_peak"][4:7, 5:7, 2] = 1200.0
    f["cooling_rate"][8:10, 2:4, 5] = 5000.0
    m = defect_map(f, map_criteria=DefectMapCriteria(gas_entrapment=(800.0, 2500.0)))
    m.plot(tmp_path / "map.png"); m.regions_csv(tmp_path / "regions.csv"); m.to_vtk(tmp_path / "map.vtk")
    assert (tmp_path / "map.png").stat().st_size > 5000
    rows = (tmp_path / "regions.csv").read_text().strip().splitlines()
    assert rows[0].startswith("id,type,cause") and len(rows) == 3
    assert "defect_kind" in (tmp_path / "map.vtk").read_text(errors="ignore")[:4000]


def test_gas_entrapment_is_off_by_default():
    f = _fields()
    f["cooling_rate"][8:10, 2:4, 5] = 5000.0                  # fast freezing alone is not flagged
    f["peak_temperature"][1, 9, 6] = 3100.0                   # boiling still is
    por = [r for r in defect_map(f).regions if r["type"] == "porosity"]
    assert [r["voxels"] for r in por] == [1] and por[0]["cause"] == "vaporisation"


def test_lack_of_fusion_is_judged_at_the_shared_face_not_half_a_voxel_below_it():
    # one linear temperature profile through the face between layer 2 and the layer above: 1800 K at the
    # face (remelted: the solidus is 1750 K), 400 K/mm. On 2 mm voxels the centres sit 1 mm either side:
    # 1400 K below (reheat peak), 2200 K above (peak). Judged at the centre that is lack of fusion; at the face not.
    from openwaam.defects import DefectCriteria
    for d, below, above in ((2e-3, 1400.0, 2200.0), (1e-3, 1600.0, 2000.0)):
        f = _fields(d=d)
        f["reheat_peak"][:, :, 2] = below
        f["peak_temperature"][:, :, 3] = above
        assert defect_map(f, DefectCriteria(fusion_at="centre")).summary()["lack_of_fusion"]["fraction"] > 0.05
        assert defect_map(f).summary()["lack_of_fusion"]["fraction"] == 0.0


def test_low_occupancy_and_unresolved_wall():
    f = _fields()
    f["phi"] = np.ones_like(f["born"], dtype=float)
    f["reheat_peak"][4, 5, 2] = 100.
    f["phi"][4, 5, 3] = .25
    assert not np.nan_to_num(defect_map(f).lof[4, 5, 2])
    f["born"][:, 2:, :] = False
    f["bead_width"] = .005
    f["bead_direction"] = np.zeros(f["born"].shape+(2,))
    f["bead_direction"][...,0] = 1.
    lof = defect_map(f).summary()["lack_of_fusion"]
    assert lof["status"] == "not resolved" and lof["fraction"] is None
    assert lof["required_voxel_mm"] == 1.25


def test_cold_lap_survives_occupancy_filter():
    from openwaam import Process, get_material
    from openwaam.robot import Toolpath, plan_tcp_trajectory
    from openwaam.partscale import ThermalModel, ThermalConfig
    proc = Process(current=125, voltage=15.)
    tp = Toolpath(travel_speed=proc.travel_speed, layer_height=.002, bead_width=.006)
    for k in range(4):
        z = (k+1)*.002
        tp.weld([[0,0,z],[.018,0,z]], layer=k, power=.4 if k == 2 else 1.)
        tp.dwell(600. if k == 1 else 5., layer=k)
    m = ThermalModel(get_material("ER70S-6"), proc, plan_tcp_trajectory(tp), .006, .002,
                     ThermalConfig(voxel=.0015, substrate_margin=.004, substrate_thickness=.004, final_cooling=0))
    m.run(verbose=False)
    fields = m.fields()
    assert m.d[2] == .001 and np.all((fields["phi"] >= 0) & (fields["phi"] <= 1))
    assert (defect_map(fields).lof[fields["layer"] == 1] >= .5).any()


def test_vaporisation_requires_sustained_boiling_and_local_energy_loss():
    f = _fields()
    f.update(time_at_cap=np.full_like(f["peak_temperature"], .25, dtype=float),
             cap_steps=np.ones_like(f["born"], dtype=int),
             evaporation_fraction=np.full_like(f["peak_temperature"], .30, dtype=float))
    assert not np.any(defect_map(f).kind == 2)
    f["cap_steps"][3:5,4,4] = 4
    f["evaporation_fraction"][4,4,4] = .01
    dm = defect_map(f)
    assert dm.kind[3,4,4] == 2 and dm.kind[4,4,4] == 0
