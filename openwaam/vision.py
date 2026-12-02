"""Estimate a part from a photograph.

What a single photo can and cannot give
    From the picture: where the part is, how it is tilted towards the camera,
    and how many blades it has (from the angular periodicity of the image
    around the hub, usually within one or two).
    Not from the picture: size (give the diameter), and the hub curve,
    backsweep and lean. Those come from the template wheel unless you
    override them, or supply them from a second view or from a
    vision-language model through ``describe``.

Two routes
    ``impeller_from_image``   a template wheel, with the blade count read from the photo.
    ``part_from_images``      any part, from its silhouette(s): an outline seen
                              from above is extruded, a side view of a round part
                              is revolved, and two or three orthographic views are
                              intersected into a visual hull.

A silhouette only fixes the shape along the directions it was seen from. One
oblique photo of a three-dimensional part does not contain its depth: the
generic route will give a flat part with that outline, and says so. For true
3-D from one photo you need a learned image-to-3-D model or a scan; bring its
mesh in with ``solids.VoxelSolid.from_stl``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .parts import Impeller
from .solids import VoxelSolid


@dataclass
class ImageEstimate:
    part: Impeller
    blade_count: int                 # blades of any kind seen around the hub
    confidence: float                # share of the angular spectrum in the winning harmonic and its neighbours
    view_tilt_deg: float             # angle between the wheel axis and the line of sight
    box: tuple                       # (row0, row1, col0, col1) of the part in the image
    source: dict = field(default_factory=dict)   # which parameters came from where

    def as_dict(self):
        from dataclasses import asdict
        return dict(blade_count=self.blade_count, confidence=self.confidence, view_tilt_deg=self.view_tilt_deg,
                    box=list(map(int, self.box)), source=self.source, part=asdict(self.part))


def _gray(image):
    from PIL import Image
    if isinstance(image, (str, bytes)) or hasattr(image, "read") or hasattr(image, "__fspath__"):
        image = Image.open(image)
    if hasattr(image, "convert"):
        image = np.asarray(image.convert("RGB"), dtype=float)
    a = np.asarray(image, dtype=float)
    return a.mean(axis=2) if a.ndim == 3 else a


def find_parts(image, min_fraction=0.01):
    """Parts on a plain light or dark background. Returns [(box, mask)], reading order."""
    from scipy import ndimage as ndi
    g = _gray(image)
    border = np.r_[g[0], g[-1], g[:, 0], g[:, -1]]
    bg = np.median(border)
    fg = np.abs(g - bg) > 20
    fg = ndi.binary_opening(fg, iterations=2)
    lab, n = ndi.label(fg)
    if n == 0:
        return []
    sizes = ndi.sum(fg, lab, range(1, n + 1))
    objs = ndi.find_objects(lab)
    out = []
    for i in np.nonzero(sizes > min_fraction * g.size)[0]:
        sl = objs[i]
        out.append(((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop), ndi.binary_fill_holes(lab[sl] == i + 1)))
    row_h = np.median([b[1] - b[0] for b, _ in out])
    out.sort(key=lambda o: (round(o[0][0] / row_h), o[0][2]))
    return out


def count_blades(gray, mask, n_min=5, n_max=45):
    """Blade count from the angular periodicity of the image on rings around the centre.
    Returns (count, confidence, tilt in degrees)."""
    from scipy import ndimage as ndi
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    ev, evec = np.linalg.eigh(np.cov(np.c_[xs - cx, ys - cy].T))
    a, b = 2 * np.sqrt(ev[1]), 2 * np.sqrt(ev[0])           # the rim projects to an ellipse
    ang = np.arctan2(evec[1, 1], evec[0, 1])
    nth = 720
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    sm = ndi.gaussian_filter(gray, 1.0)
    spec = np.zeros(nth // 2 + 1)
    for rho in np.linspace(0.5, 0.88, 14):
        u, v = rho * a * np.cos(th), rho * b * np.sin(th)
        x = cx + u * np.cos(ang) - v * np.sin(ang)
        y = cy + u * np.sin(ang) + v * np.cos(ang)
        s = ndi.map_coordinates(sm, [y, x], order=1, mode="nearest")
        s = s - ndi.uniform_filter1d(s, nth // 8, mode="wrap")
        spec += np.abs(np.fft.rfft(s * np.hanning(nth))) ** 2
    k = np.arange(len(spec))
    band = (k >= n_min) & (k <= n_max)
    n = int(k[band][np.argmax(spec[band])])
    conf = float(spec[max(n - 1, n_min):n + 2].sum() / spec[band].sum())
    return n, conf, float(np.degrees(np.arccos(min(b / a, 1.0))))


def impeller_from_image(image, diameter, index=0, template: Impeller | None = None, describe=None, **overrides):
    """Impeller estimated from a photo.

    diameter:  outer diameter in metres (a photo has no scale).
    index:     which part to use if the image shows several (reading order).
    describe:  optional function(cropped PIL image) -> dict of Impeller fields,
               for example a call to a vision-language model. Its values
               replace the template's; explicit keyword overrides win over both.
    """
    from PIL import Image
    g = _gray(image)
    parts = find_parts(g)
    if not parts:
        raise ValueError("no part found against the background")
    box, mask = parts[min(index, len(parts) - 1)]
    crop = g[box[0]:box[1], box[2]:box[3]]
    n, conf, tilt = count_blades(crop, mask)
    src = {"radius": "given diameter", "blade count": "image"}
    kw = {}
    if n >= 12 and n % 2 == 0:
        kw.update(n_blades=n // 2, n_splitters=n // 2)        # long and short blades alternate on most wheels of this size
        src["blade split"] = "assumed half full blades, half splitters"
    else:
        kw.update(n_blades=n, n_splitters=0)
    if describe is not None:
        d = dict(describe(Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))))
        kw.update(d)
        src.update({k: "describe()" for k in d})
    kw.update(overrides)
    src.update({k: "override" for k in overrides})
    part = (template or Impeller()).scaled(diameter, **kw)
    src["hub curve, backsweep, lean"] = "template" if not ({"backsweep", "lean", "hub_exponent"} & set(kw)) else "mixed"
    return ImageEstimate(part, n, conf, tilt, box, src)


# ------------------------------------------------------------ generic route
def silhouette(image, index=None, min_hole=0.002, threshold=20.0):
    """Mask of the part in a photo on a plain background (True = part), cropped to it.

    Holes larger than `min_hole` of the image are kept (bolt holes, windows of a
    truss); smaller ones are glare and are filled. index=None takes everything
    that is not background, an integer takes that part in reading order.
    Returns mask[row, col].
    """
    from scipy import ndimage as ndi
    g = _gray(image)
    border = np.r_[g[0], g[-1], g[:, 0], g[:, -1]]
    fg = np.abs(g - np.median(border)) > threshold
    fg = ndi.binary_closing(ndi.binary_opening(fg, iterations=1), iterations=2)
    if index is not None:
        lab, n = ndi.label(fg)
        sizes = ndi.sum(fg, lab, range(1, n + 1))
        big = [i + 1 for i in np.nonzero(sizes > 0.01 * g.size)[0]]
        objs = ndi.find_objects(lab)
        row_h = np.median([objs[i - 1][0].stop - objs[i - 1][0].start for i in big])
        big.sort(key=lambda i: (round(objs[i - 1][0].start / row_h), objs[i - 1][1].start))
        fg = lab == big[min(index, len(big) - 1)]
    holes, n = ndi.label(~fg)
    if n:
        sizes = ndi.sum(~fg, holes, range(1, n + 1))
        edge = np.unique(np.r_[holes[0], holes[-1], holes[:, 0], holes[:, -1]])
        small = [i + 1 for i in np.nonzero(sizes < min_hole * g.size)[0] if i + 1 not in edge]
        fg = fg | np.isin(holes, small)
    idx = np.argwhere(fg)
    if not len(idx):
        raise ValueError("no part found against the background")
    return fg[idx[:, 0].min():idx[:, 0].max() + 1, idx[:, 1].min():idx[:, 1].max() + 1]


def mirror_symmetry(mask):
    """0..1: how well the silhouette mirrors about its vertical centre line."""
    cols = np.nonzero(mask.any(0))[0]
    m = mask[:, cols[0]:cols[-1] + 1]
    f = m[:, ::-1]
    return float((m & f).sum() / max((m | f).sum(), 1))


def guess_kind(mask):
    """'revolve' if the outline mirrors about a vertical axis and has no windows, else 'extrude'."""
    from scipy import ndimage as ndi
    holes, n = ndi.label(~np.pad(mask, 1))
    return "revolve" if (mirror_symmetry(mask) > 0.93 and n <= 1) else "extrude"


def part_from_images(images, size, kind="auto", height=None, bore=0.0, wall=None, voxel=1.5e-3, index=None, name=None):
    """A printable solid from one or more photos of a part on a plain background.

    images: one image (path, PIL image or array), or a dict with any of the keys
            'front', 'side', 'top' for a visual hull.
    size:   largest extent of the part in the image plane, metres ('front' or
            'top' width for a hull).
    kind:   'extrude'  the photo looks straight down on a flat part; give `height`
            'revolve'  the photo is a side view of a round part with a vertical axis;
                       `bore` is the radius of a through hole, or `wall` the thickness of a
                       thin-walled shell (neither is visible from the side)
            'hull'     images is a dict of views
            'auto'     hull for a dict, otherwise revolve when the outline is mirror
                       symmetric without windows, else extrude
    Returns a ``VoxelSolid`` whose ``source`` says how it was made.
    """
    if isinstance(images, dict):
        m = {k: silhouette(v, index) for k, v in images.items()}
        # image rows run downwards, z runs upwards; columns are x (front, top) or y (side)
        views = {k: (v[::-1].T if k in ("front", "side") else v[::-1].T) for k, v in m.items()}
        s = VoxelSolid.visual_hull(views.get("front"), views.get("side"), views.get("top"), h=voxel, size=size,
                                   name=name or "part")
        return s
    m = silhouette(images, index)
    if kind == "auto":
        kind = guess_kind(m)
    if kind == "revolve":
        px = size / max(m.shape)
        rows = np.nonzero(m.any(1))[0]
        cols = np.nonzero(m.any(0))[0]
        c = 0.5 * (cols[0] + cols[-1])
        r = np.array([0.5 * (np.ptp(np.nonzero(m[i])[0]) + 1) if m[i].any() else 0.0 for i in rows]) * px
        z = (rows[-1] - rows + 0.5) * px
        o = np.argsort(z)
        if wall:
            s = VoxelSolid.shell_of_revolution(z[o], r[o], wall, h=voxel, name=name or "part")
            s.source = "side view revolved about its centre line, as a shell of the given wall thickness"
            return s
        s = VoxelSolid.revolve(z[o], r[o], bore if bore else None, h=voxel, name=name or "part")
        s.source = "side view revolved about its centre line" + ("" if bore else "; any bore is invisible from the side")
        return s
    if kind == "extrude":
        if height is None:
            raise ValueError("an extruded part needs its height")
        px = size / max(m.shape)
        s = VoxelSolid.extrude(m[::-1].T, px, height, h=voxel, name=name or "part")
        s.source = "outline extruded to the given height: only correct if the photo looks straight down on a flat part"
        return s
    raise ValueError(f"unknown kind {kind!r}")
