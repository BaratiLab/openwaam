"""Welding process parameters shared by every model in the package."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import warnings
import numpy as np

# (nominal, engineering range) for planning. Ranges are assumptions, not CIs.
# [1] DuPont & Marder, Weld J 74 (1995), 406s–416s, A36 calorimetry.
# [2] Pépe et al., Sci Technol Weld Join 16 (2011), 412–417.
ARC_EFFICIENCY = {
    "gmaw": (.80, (.75, .90)),           # retain OpenWAAM default, [1] measured .84
    "gtaw": (.67, (.60, .75)),           # [1]
    "paw": (.47, (.40, .55)),            # [1]
    "cmt": (.85, (.80, .90)),            # [2] controlled dip
    "short_circuit": (.85, (.78, .90)),  # [2] controlled dip proxy
    "gmaw_pulsed": (.80, (.75, .85)),    # estimate, [2] slightly below controlled dip
}


# Wire melting, WFS = a I + b L I^2 (Lesnewich; Halmoy): a is melting by the arc at the wire tip,
# b L I^2 is resistive heating of the wire between contact tip and arc (the electrode extension L).
# Reference: 1.2 mm mild-steel wire in an argon-rich gas, Richardson et al. (1994), as tabulated by
# Fernandes & Vilarinho (COBEM 2013). Of four published sets this one fits measured short-circuit
# points best (docs/validation.md). Other diameters are scaled, a with 1/d^2 and b with 1/d^4.
MELTING_REFERENCE = dict(diameter=1.2e-3, a=2.7e-4, b=5.9e-5)     # m, m/(s A), 1/(s A^2)


@dataclass
class Process:
    """Welding parameters. SI units: A, V, m/s, m."""
    # The default current, voltage and wire feed are a measured set for 1.2 mm ER70S-6 wire
    # (Elsokaty et al. 2023). Current and wire feed are not independent: see equilibrium_current.
    current: float = 164.0          # A
    voltage: float = 17.8           # V
    efficiency: Optional[float] = None         # arc thermal efficiency
    wire_feed_speed: float = 4.0 / 60.0   # m/s  (4.0 m/min)
    wire_diameter: float = 1.2e-3   # m
    travel_speed: float = 8.0e-3    # m/s
    deposition_efficiency: float = 0.98  # fraction of fed wire that ends up in the bead
    melting_a: Optional[float] = None    # m/(s A); None: steel reference scaled to the wire diameter
    melting_b: Optional[float] = None    # 1/(s A^2); for wires other than steel both must be given

    transfer_mode: str = "gmaw"
    arc_power_W: Optional[float] = None  # waveform mean electrical power before efficiency

    def __post_init__(self):
        if self.transfer_mode not in ARC_EFFICIENCY:
            raise ValueError(f"transfer_mode must be one of {tuple(ARC_EFFICIENCY)}")
        if self.efficiency is None:
            self.efficiency = ARC_EFFICIENCY[self.transfer_mode][0]
        if self.arc_power_W is not None:
            if not np.isfinite(self.arc_power_W) or self.arc_power_W < 0:
                raise ValueError("arc_power_W must be finite and nonnegative")
        elif self.transfer_mode in ("gmaw_pulsed", "cmt"):
            warnings.warn("Mean voltage times mean current may misstate waveform power. "
                          "Supply arc_power_W = mean(V(t) I(t)).", stacklevel=2)

    @property
    def gross_power(self):
        return self.voltage * self.current if self.arc_power_W is None else self.arc_power_W

    @property
    def power(self) -> float:
        """Net arc power delivered to the workpiece, W."""
        if self.arc_power_W is not None:
            return self.efficiency * self.arc_power_W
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

    # ---- wire melting: how current, wire feed and torch height hang together ----
    def melting_constants(self):
        """(a, b) of WFS = a I + b L I^2 for this wire. The built-in values are for steel."""
        if (self.melting_a is None) != (self.melting_b is None):
            raise ValueError("Supply both melting_a and melting_b for non-reference wire. "
                             "ER5356 and ER4043 have no built-in coefficients.")
        r = MELTING_REFERENCE["diameter"] / self.wire_diameter
        a = MELTING_REFERENCE["a"] * r ** 2 if self.melting_a is None else self.melting_a
        b = MELTING_REFERENCE["b"] * r ** 4 if self.melting_b is None else self.melting_b
        return a, b

    def melting_rate(self, current, extension, rms_current=None):
        """Wire feed speed (m/s) that a current melts off at an electrode extension (m).
        The resistive term takes the RMS current where it differs from the mean (short circuit, pulse)."""
        a, b = self.melting_constants()
        rms = current if rms_current is None else rms_current
        return a * current + b * extension * rms ** 2

    def equilibrium_current(self, extension, wire_feed_speed=None):
        """Current (A) a constant-voltage source settles at for this wire feed and extension."""
        a, b = self.melting_constants()
        v = self.wire_feed_speed if wire_feed_speed is None else wire_feed_speed
        if b * extension <= 0:
            return v / a
        return (-a + np.sqrt(a * a + 4 * b * extension * v)) / (2 * b * extension)

    def extension_for_current(self, current, wire_feed_speed=None):
        """Electrode extension (m) at which this wire feed draws the given current."""
        a, b = self.melting_constants()
        v = self.wire_feed_speed if wire_feed_speed is None else wire_feed_speed
        return (v - a * current) / (b * current ** 2)

    def self_regulation_slope(self, extension, current=None):
        """dI/dL at constant wire feed, A/m (negative). With a constant arc length this is dI/dCTWD."""
        a, b = self.melting_constants()
        I = self.equilibrium_current(extension) if current is None else current
        return -b * I * I / (a + 2 * b * extension * I)
