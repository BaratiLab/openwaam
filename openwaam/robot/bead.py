"""Bead geometry model used to turn process parameters into path spacing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..process import Process


@dataclass
class BeadModel:
    """Parabolic single-bead cross-section, area = 2/3 * width * height."""
    width: float
    height: float

    @classmethod
    def from_process(cls, process: Process, aspect_ratio: float = 3.5) -> "BeadModel":
        """Bead from mass conservation plus an assumed width/height ratio.

        The ratio depends on heat input, wetting and interpass temperature;
        3-4 is typical for steel GMAW beads on plate. Replace it with a
        measured or simulated value (see ``from_meltpool``) when you can.
        """
        area = process.bead_area
        height = np.sqrt(1.5 * area / aspect_ratio)
        return cls(width=aspect_ratio * height, height=height)

    @classmethod
    def from_meltpool(cls, metrics: dict) -> "BeadModel":
        """Bead from MeltPoolSim.bead_metrics()."""
        return cls(width=float(metrics["width"]), height=float(metrics["height"]))

    @property
    def area(self) -> float:
        return 2.0 / 3.0 * self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    def profile(self, y):
        y = np.asarray(y, dtype=float)
        return np.clip(self.height * (1.0 - (2.0 * y / self.width) ** 2), 0.0, None)

    @property
    def step_over(self) -> float:
        """Centre distance between adjacent beads for a flat layer: 0.738 w,
        the tangent overlapping model of Ding et al. (2015)."""
        return 0.738 * self.width

    @property
    def layer_height_multibead(self) -> float:
        """Layer height of a flat multi-bead layer (area / step-over)."""
        return self.area / self.step_over

    def layer_height_wall(self, wall_width: float | None = None, interlayer_temperature: float | None = None,
                          reference_temperature: float | None = None, T_solidus: float | None = None) -> float:
        """Layer height of a single-bead wall. After the first layer the bead
        sits on a wall of its own width, so the cross-section is closer to a
        rectangle with a rounded top: area / (0.9 * width).

        Interlayer temperature (0.13, optional). A hotter wall spreads the same metal wider and lower.
        If ``interlayer_temperature`` is given, the width (``wall_width`` or the bead's own) is taken to
        hold at ``reference_temperature`` and is scaled by ``interlayer_width_factor``; both temperatures
        in K, with the alloy's ``T_solidus``. Without it the result is unchanged from earlier versions."""
        w = wall_width or self.width
        if interlayer_temperature is not None:
            if reference_temperature is None or T_solidus is None:
                raise ValueError("an interlayer temperature needs reference_temperature (where the width holds) and T_solidus")
            w = w * interlayer_width_factor(interlayer_temperature, reference_temperature, T_solidus)
        return self.area / (0.9 * w)


def interlayer_width_factor(T: float, T_ref: float, T_solidus: float) -> float:
    """Width of a wall bead laid on metal at T relative to one laid on metal at T_ref (K).

    Rosenthal's moving point source on a thick body gives a pool width proportional to
    (T_solidus - T0)^(-1/2), with T0 the temperature of the metal ahead of the arc; the bead
    spreads to about the pool width. The exponent is the analytic one and is not fitted. On the
    PIONEER walls (ER70S-6, dwell 0-240 s, model landing temperature 195-699 C) the scaled layer
    height, anchored on one wall, follows the other five within 0.03 mm
    (examples/validation_pioneer_extra/layer_height_interlayer.py); not checked on other alloys."""
    if not T < T_solidus or not T_ref < T_solidus:
        raise ValueError("temperatures must be below the solidus")
    return float(np.sqrt((T_solidus - T_ref) / (T_solidus - T)))
