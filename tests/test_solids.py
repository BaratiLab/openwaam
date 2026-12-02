import numpy as np

from openwaam.solids import VoxelSolid
from openwaam.vision import guess_kind, part_from_images, silhouette

H = 2e-3


def _tube():
    z = np.array([0.0, 0.03])
    return VoxelSolid.revolve(z, np.full(2, 0.04), np.full(2, 0.02), h=H)


def test_planner_fills_slices_and_stays_inside():
    s = _tube()
    c = s.coverage(2e-3, 5.6e-3)
    assert c["covered"] > 0.97 and c["outside"] < 0.12
    layers = s.layers(2e-3, 5.6e-3)
    assert len(layers) == 15 and all(len(l) >= 2 for l in layers)
    r = np.concatenate([np.hypot(l[:, 0], l[:, 1]) for l in layers[3]])
    assert r.min() > 0.02 and r.max() < 0.04


def test_thin_wall_becomes_one_open_bead():
    m = np.zeros((60, 20), bool); m[5:55, 9:11] = True               # 100 mm long, 4 mm thick
    s = VoxelSolid.extrude(m, H, 0.01)
    loops = s.layers(2e-3, 5.6e-3)[2]
    assert len(loops) == 1 and s.feature(0, loops[0]) == "wall"
    assert 0.07 < np.linalg.norm(np.diff(loops[0], axis=0), axis=1).sum() < 0.105
    assert any("thinner" in w for w in s.printability(7.6e-3))


def test_overhang_and_best_build_direction():
    z = np.linspace(0, 0.04, 20)
    cone_up = VoxelSolid.revolve(z, 0.03 - 0.5 * z, h=H)             # narrows upwards: fine
    assert cone_up.analysis()["unsupported_fraction"] == 0.0
    flipped = cone_up.oriented("-z")                                 # widens at 27 deg from vertical... on a 6 mm tip
    tee = np.zeros((40, 10, 30), bool); tee[18:22, :, :] = True; tee[:, :, 24:] = True       # a T: the bar hangs in the air
    t = VoxelSolid(tee, H)
    a = t.analysis()
    assert a["unsupported_fraction"] > 0.4
    best, up, table = t.best_orientation()
    assert up in ("-z", "+y", "-y") and table["-z"][0] == 0.0 and table[up][0] == 0.0     # flipped, or along its extrusion axis
    assert best.analysis()["unsupported_fraction"] == 0.0
    assert flipped.height == cone_up.height


def test_visual_hull_and_mesh_round_trip(tmp_path):
    box = np.ones((30, 20), bool)
    s = VoxelSolid.visual_hull(front=np.ones((30, 25), bool), side=np.ones((20, 25), bool), top=box, h=H, size=0.06)
    truth = VoxelSolid(np.ones((30, 20, 25), bool), H).trimmed()
    assert s.iou(truth) > 0.95
    tube = _tube()
    tube.save_stl(tmp_path / "t.stl")
    back = VoxelSolid.from_stl(tmp_path / "t.stl", h=H)
    assert back.iou(tube) > 0.85


def test_part_from_images_keeps_windows_and_revolves_symmetric_outlines():
    img = np.full((200, 300), 255.0)
    img[40:160, 50:250] = 120.0
    img[80:120, 120:180] = 255.0                                     # a window
    m = silhouette(img)
    assert m.shape == (120, 200) and not m[60, 100] and guess_kind(m) == "extrude"
    s = part_from_images(img, 0.2, kind="auto", height=0.01, voxel=H)
    assert abs(s.size[0] - 0.204) < 0.005 and not s.occ[s.occ.shape[0] // 2, s.occ.shape[1] // 2, 0]
    vase = np.full((220, 200), 255.0)
    for i in range(20, 200):
        w = int(30 + 25 * np.sin(i / 40.0))
        vase[i, 100 - w:100 + w] = 100.0
    assert guess_kind(silhouette(vase)) == "revolve"
    v = part_from_images(vase, 0.18, voxel=H)
    assert abs(v.height - 0.18) < 0.005 and "revolved" in v.source
    mid = v.occ[:, :, v.occ.shape[2] // 2]
    assert abs(mid.sum(0).max() - mid.sum(1).max()) <= 1             # round in plan


def test_frame_of_tubes_bosses_and_holes():
    s = VoxelSolid.frame((0.10, 0.04, 0.03), tubes=[([(0.01, 0.02, 0.01), (0.09, 0.02, 0.01)], 0.006)],
                         bosses=[(0.01, 0.02, 0.0, 0.02, 0.010)], holes=[(0.01, 0.02, 0.004)], h=H)
    v = s.volume()["total"]
    tube = np.pi * 0.006 ** 2 * 0.08
    assert 0.8 * tube < v < 1.6 * tube + np.pi * 0.010 ** 2 * 0.02
    col = s.occ[:, s.occ.shape[1] // 2, :]
    assert not s.occ[np.argmin(np.abs(np.arange(s.occ.shape[0]) * H - 0.012)), s.occ.shape[1] // 2, 2]      # the hole is open
    assert s.analysis()["floating_fraction"] == 0.0 and col.any()
