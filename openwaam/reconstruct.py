"""One photo -> a three-dimensional solid, through a learned image-to-3-D model.

The model is TRELLIS.2 (Microsoft, MIT licence, ``microsoft/TRELLIS.2-4B`` on
Hugging Face). It was chosen because it copes with open and lattice-like
shapes, which is what brackets and trusses are, and because its licence allows
any use. It can be run two ways:

``backend="trellis2-local"``  on your own machine. Needs the TRELLIS.2 code
        installed (https://github.com/microsoft/TRELLIS.2, Linux, an NVIDIA GPU
        with 24 GB). The weights are fetched from Hugging Face on first use.
``backend="trellis2-space"``  through a hosted Gradio Space with
        ``gradio_client``; no GPU needed, subject to the Space's queue and quota.

Any other source works too: pass a function ``image -> mesh file`` as the
backend, or give ``mesh_to_solid`` a mesh you already have.

What comes back from such a model is a plausible surface, not a measurement.
It has no scale (give ``size``), its hidden side is invented, and it may have
small holes. ``mesh_to_solid`` therefore fills the mesh by majority vote of
rays in three directions instead of trusting it to be watertight, and the build direction is chosen by the
printability check, not by the model's idea of "up".
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .solids import VoxelSolid

TRELLIS2_MODEL = "microsoft/TRELLIS.2-4B"
TRELLIS2_SPACE = "microsoft/TRELLIS.2"
# defaults of the TRELLIS.2 demo (app.py): guidance strength, guidance rescale, steps, rescale t for each stage
_STAGE_DEFAULTS = (7.5, 0.7, 12, 5.0,      # sparse structure
                   7.5, 0.5, 12, 3.0,      # shape
                   1.0, 0.0, 12, 3.0)      # material


# ------------------------------------------------------------------ meshes
def load_triangles(path):
    """Triangles (N, 3, 3) from an STL, or from GLB / OBJ / PLY with trimesh installed."""
    path = os.fspath(path)
    if path.lower().endswith(".stl"):
        from .robot.slicer import load_stl
        return load_stl(path)
    try:
        import trimesh
    except ImportError as e:
        raise ImportError("reading this mesh format needs trimesh: pip install 'openwaam[reconstruct]'") from e
    m = trimesh.load(path, force="mesh")
    return np.asarray(m.vertices, dtype=float)[np.asarray(m.faces)]


def _crossings_py(tris, lo, h, n0, n1, n2):
    """Count, for every ray along the third axis through a voxel-centre column, the surface crossings below each voxel centre."""
    cnt = np.zeros((n0, n1, n2 + 1), np.int32)
    ex, ey = 1.37e-4 * h, 2.61e-4 * h                    # keep rays off triangle edges
    for t in range(tris.shape[0]):
        x0, y0, z0 = tris[t, 0, 0], tris[t, 0, 1], tris[t, 0, 2]
        x1, y1, z1 = tris[t, 1, 0], tris[t, 1, 1], tris[t, 1, 2]
        x2, y2, z2 = tris[t, 2, 0], tris[t, 2, 1], tris[t, 2, 2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-30:
            continue
        i0 = max(0, int(np.floor((min(x0, x1, x2) - lo[0]) / h - 0.5)))
        i1 = min(n0 - 1, int(np.ceil((max(x0, x1, x2) - lo[0]) / h - 0.5)))
        j0 = max(0, int(np.floor((min(y0, y1, y2) - lo[1]) / h - 0.5)))
        j1 = min(n1 - 1, int(np.ceil((max(y0, y1, y2) - lo[1]) / h - 0.5)))
        for i in range(i0, i1 + 1):
            px = lo[0] + (i + 0.5) * h + ex
            for j in range(j0, j1 + 1):
                py = lo[1] + (j + 0.5) * h + ey
                a = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
                b = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
                c = 1.0 - a - b
                if a < 0.0 or b < 0.0 or c < 0.0:
                    continue
                z = a * z0 + b * z1 + c * z2
                k = int(np.ceil((z - lo[2]) / h - 0.5))
                if k < 0:
                    k = 0
                if k > n2:
                    k = n2
                cnt[i, j, k] += 1
    return cnt


_crossings = None


def voxelize(tris, h):
    """Fill a triangle mesh that may have small holes. Returns occupancy [ix, iy, iz] and the lower corner.

    Rays are cast through every voxel centre along x, y and z; a voxel is
    inside when the rays of at least two directions cross the surface an odd
    number of times below it. A ray that slips through a hole is outvoted by
    the other two directions, so small holes do not empty the part.
    """
    global _crossings
    if _crossings is None:
        from numba import njit
        _crossings = njit(cache=True)(_crossings_py)
    tris = np.ascontiguousarray(tris, dtype=np.float64)
    lo = tris.reshape(-1, 3).min(0) - 1.5 * h
    n = np.ceil((tris.reshape(-1, 3).max(0) + 1.5 * h - lo) / h).astype(int)
    votes = np.zeros(n, np.int8)
    for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        p = list(perm)
        cnt = _crossings(np.ascontiguousarray(tris[:, :, p]), lo[p], h, int(n[p[0]]), int(n[p[1]]), int(n[p[2]]))
        odd = (np.cumsum(cnt, axis=2)[:, :, :-1] % 2).astype(np.int8)
        votes += np.transpose(odd, np.argsort(p))
    return votes >= 2, lo


def mesh_to_solid(mesh, size, h=1.5e-3, up="auto", name="part"):
    """A printable ``VoxelSolid`` from a mesh file or a triangle array.

    size: largest extent of the part in metres (generated meshes have no scale).
    up:   'auto' picks the build direction with the least overhang; or one of
          '+z', '-z', '+x', '-x', '+y', '-y' in the mesh's own axes.
    """
    tris = load_triangles(mesh) if isinstance(mesh, (str, os.PathLike)) else np.asarray(mesh, dtype=float)
    ext = np.ptp(tris.reshape(-1, 3), axis=0)
    tris = tris * (size / ext.max())
    occ, _ = voxelize(tris, h)
    s = VoxelSolid(occ, h, name, "mesh from an image-to-3-D model: a plausible surface, not a measurement").trimmed()
    if up == "auto":
        s, chosen, _ = s.best_orientation()
        s.source += f"; built {chosen} up"
    elif up != "+z":
        s = s.oriented(up)
    return s


# ---------------------------------------------------------------- backends
def trellis2_local(image, out=None, resolution="1024", seed=0, model=TRELLIS2_MODEL, pipeline=None):
    """Run TRELLIS.2 on this machine and write the geometry as an STL. Returns the path.

    Follows the model's own example: ``Trellis2ImageTo3DPipeline.from_pretrained``,
    ``pipeline.run(image)``. Only the geometry is exported (no texture baking).
    Pass a loaded `pipeline` to reuse it across images.
    """
    try:
        import torch  # noqa: F401
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
    except ImportError as e:
        raise ImportError("backend 'trellis2-local' needs the TRELLIS.2 code and its dependencies: "
                          "https://github.com/microsoft/TRELLIS.2 (Linux, NVIDIA GPU with 24 GB)") from e
    from PIL import Image
    from .robot.slicer import save_stl
    if pipeline is None:
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained(model)
        pipeline.cuda()
    img = image if hasattr(image, "convert") else Image.open(image)
    ptype = {"512": "512", "1024": "1024_cascade", "1536": "1536_cascade"}[str(resolution)]
    mesh = pipeline.run(img, seed=seed, pipeline_type=ptype)[0]
    v = mesh.vertices.detach().cpu().numpy()
    f = mesh.faces.detach().cpu().numpy()
    out = out or os.path.join(tempfile.mkdtemp(prefix="openwaam_"), "trellis2.stl")
    save_stl(out, v[f])
    return out


def trellis2_space(image, out=None, resolution="1024", seed=0, space=TRELLIS2_SPACE, token=None,
                   decimation_target=500000, texture_size=1024, client=None):
    """Run TRELLIS.2 in a hosted Gradio Space and download the GLB. Returns the path.

    Calls the Space's three steps in order: preprocess the image (background
    removal), generate, extract the GLB. `space` is the Space id or URL; a
    duplicate of the official demo works the same way. Needs ``gradio_client``.
    """
    try:
        from gradio_client import Client, handle_file
    except ImportError as e:
        raise ImportError("backend 'trellis2-space' needs gradio_client: pip install 'openwaam[reconstruct]'") from e
    import shutil
    from PIL import Image
    if hasattr(image, "save"):
        tmp = os.path.join(tempfile.mkdtemp(prefix="openwaam_"), "input.png")
        image.save(tmp)
        image = tmp
    client = client or Client(space, token=token or os.environ.get("HF_TOKEN"))
    try:
        pre = client.predict(handle_file(os.fspath(image)), api_name="/preprocess_image")
        pre = pre["path"] if isinstance(pre, dict) else pre
        client.predict(handle_file(pre), int(seed), str(resolution), *_STAGE_DEFAULTS, api_name="/image_to_3d")
        res = client.predict(int(decimation_target), int(texture_size), api_name="/extract_glb")
    except Exception as e:
        raise RuntimeError(f"the Space {space!r} did not accept the calls this function makes "
                           f"(/preprocess_image, /image_to_3d, /extract_glb). Its interface may have changed: "
                           f"run gradio_client.Client({space!r}).view_api() to see it. Original error: {e}") from e
    glb = res[0] if isinstance(res, (list, tuple)) else res
    glb = glb["path"] if isinstance(glb, dict) else glb
    out = out or os.path.join(tempfile.mkdtemp(prefix="openwaam_"), "trellis2.glb")
    shutil.copy(glb, out)
    return out


BACKENDS = {"trellis2-local": trellis2_local, "trellis2-space": trellis2_space}


def image_to_solid(image, size, backend="trellis2-space", h=1.5e-3, up="auto", mesh_out=None, **backend_options):
    """Photo -> mesh (learned model) -> ``VoxelSolid`` ready for ``workflow.run_part``.

    backend: 'trellis2-space', 'trellis2-local', or any function
             ``f(image, out=None, **options) -> path of a mesh file``.
    size:    largest extent of the real part, metres.
    """
    fn = BACKENDS[backend] if isinstance(backend, str) else backend
    mesh = fn(image, out=mesh_out, **backend_options)
    s = mesh_to_solid(mesh, size, h=h, up=up)
    s.source = f"{backend if isinstance(backend, str) else getattr(backend, '__name__', 'custom')}: " + s.source
    return s
