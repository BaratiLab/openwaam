"""Welding process parameters shared by every model in the package."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Process:
    """Welding parameters. SI units: A, V, m/s, m."""
    current: float = 150.0          # A
    voltage: float = 20.0           # V
    efficiency: float = 0.8         # arc thermal efficiency
    wire_feed_speed: float = 0.08   # m/s  (4.8 m/min)
    wire_diameter: float = 1.2e-3   # m
    travel_speed: float = 8.0e-3    # m/s
    deposition_efficiency: float = 0.98  # fraction of fed wire that ends up in the bead

    @property
    def power(self) -> float:
        """Net arc power delivered to the workpiece, W."""
        return self.efficiency * self.voltage * self.current

    @property
    def volume_rate(self) -> float:
        """Deposited metal volume per second, m3/s."""
        return (np.pi * self.wire_diameter ** 2 / 4.0 * self.wire_feed_speed
                * self.deposition_efficiency)

    @property
    def bead_area(self) -> float:
        """Bead cross-section area from mass conservation, m2."""
        return self.volume_rate / self.travel_speed

    @property
    def heat_input(self) -> float:
        """Net line energy, J/m."""
        return self.power / self.travel_speed
