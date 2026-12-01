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

    def layer_height_wall(self, wall_width: float | None = None) -> float:
        """Layer height of a single-bead wall. After the first layer the bead
        sits on a wall of its own width, so the cross-section is closer to a
        rectangle with a rounded top: area / (0.9 * width)."""
        w = wall_width or self.width
        return self.area / (0.9 * w)
