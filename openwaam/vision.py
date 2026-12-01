"""Estimate a part from a photograph.

What a single photo can and cannot give
    From the picture: where the part is, how it is tilted towards the camera,
    and how many blades it has (from the angular periodicity of the image
    around the hub, usually within one or two).
    Not from the picture: size (give the diameter), and the hub curve,
    backsweep and lean. Those come from the template wheel unless you
    override them, or supply them from a second view or from a
    vision-language model through ``describe``.

Only ``Impeller`` is supported as a part family.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .parts import Impeller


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
