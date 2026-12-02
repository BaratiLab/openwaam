import sys
import types

import numpy as np
import pytest

from openwaam.reconstruct import image_to_solid, mesh_to_solid, trellis2_local, trellis2_space, voxelize
from openwaam.robot.slicer import save_stl
from openwaam.solids import VoxelSolid

H = 2e-3


def _tube():
    return VoxelSolid.revolve(np.array([0.0, 0.04]), np.full(2, 0.04), np.full(2, 0.02), h=H)


def test_voxelize_survives_missing_faces():
    g = _tube()
    tris = g.mesh()
    rng = np.random.default_rng(0)
    for drop in (0.0, 0.03):
        occ, _ = voxelize(tris[rng.random(len(tris)) >= drop], H)
        s = VoxelSolid(occ, H).trimmed()
        assert s.iou(g) > 0.85 and abs(s.occ.sum() / g.occ.sum() - 1) < 0.06


def test_mesh_to_solid_scales_and_chooses_a_buildable_direction(tmp_path):
    z = np.linspace(0, 0.04, 30)
    cone = VoxelSolid.revolve(z, 0.008 + 1.0 * z, h=H)               # widens upwards at 45 degrees: must be flipped to build
    tris = cone.mesh() * 37.0                                        # arbitrary units, as a generated mesh has
    save_stl(tmp_path / "gen.stl", tris)
    s = mesh_to_solid(tmp_path / "gen.stl", size=0.096, h=H)
    assert abs(max(s.size) - 0.096) < 5 * H                          # one voxel of padding each side
    assert s.analysis()["unsupported_fraction"] < 0.02 < cone.analysis()["unsupported_fraction"]
    assert "not a measurement" in s.source


def test_image_to_solid_accepts_any_backend(tmp_path):
    def fake_model(image, out=None, quality="x"):
        path = out or str(tmp_path / "m.stl")
        save_stl(path, _tube().mesh())
        return path
    s = image_to_solid("photo.png", 0.08, backend=fake_model, h=H, quality="high")
    assert s.source.startswith("fake_model") and s.occ.any()


def test_trellis2_space_calls_the_three_steps_in_order(tmp_path):
    pytest.importorskip("gradio_client")
    glb = tmp_path / "remote.glb"; glb.write_bytes(b"glTF")
    img = tmp_path / "in.png"; img.write_bytes(b"png")
    calls = []
    class Fake:
        def predict(self, *args, api_name=None):
            calls.append((api_name, len(args)))
            return {"/preprocess_image": str(img), "/image_to_3d": "<html>", "/extract_glb": (str(glb), str(glb))}[api_name]
    out = trellis2_space(str(img), out=str(tmp_path / "out.glb"), client=Fake())
    assert calls == [("/preprocess_image", 1), ("/image_to_3d", 15), ("/extract_glb", 2)]     # 15 = image, seed, resolution, 12 sampler settings
    assert open(out, "rb").read() == b"glTF"


def test_trellis2_local_follows_the_models_example(tmp_path, monkeypatch):
    tube = _tube().mesh()
    class Arr:
        def __init__(self, a): self.a = a
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self.a
    class Pipe:
        used = {}
        @classmethod
        def from_pretrained(cls, name):
            cls.used["model"] = name; return cls()
        def cuda(self): Pipe.used["cuda"] = True
        def run(self, image, seed=0, pipeline_type=None):
            Pipe.used.update(seed=seed, pipeline_type=pipeline_type)
            v = tube.reshape(-1, 3)
            return [types.SimpleNamespace(vertices=Arr(v), faces=Arr(np.arange(len(v)).reshape(-1, 3)))]
    pkg, sub = types.ModuleType("trellis2"), types.ModuleType("trellis2.pipelines")
    sub.Trellis2ImageTo3DPipeline = Pipe
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "trellis2", pkg)
    monkeypatch.setitem(sys.modules, "trellis2.pipelines", sub)
    from PIL import Image
    out = trellis2_local(Image.new("RGB", (8, 8)), out=str(tmp_path / "t.stl"), resolution="1024", seed=3)
    assert Pipe.used == dict(model="microsoft/TRELLIS.2-4B", cuda=True, seed=3, pipeline_type="1024_cascade")
    assert mesh_to_solid(out, 0.08, h=H, up="+z").iou(_tube()) > 0.9
