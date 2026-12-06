"""Dynamic response of a constant-voltage arc to a changing torch height.

``cosim.arc_current`` is quasi-static: the arc length is fixed and the electrode extension follows
the torch at once, so the current is the wire-melting equilibrium (``Process.equilibrium_current``).
That is right for slow changes (a ramp over seconds) and wrong for fast ones: a sudden step in
contact-tip-to-work distance (CTWD) first lengthens the arc, because the electrode extension can
only change as fast as the wire melts, and the current jumps by roughly E_a / R_circuit per mm
(tens of A/mm) before self-regulation brings it back to the equilibrium slope (a few A/mm).

``ArcCircuit`` is the usual lumped model of that (e.g. Ushio and Mao 1997, eqs. 7-11):

    CTWD = L_e + L_a
    L dI/dt = U_s - (K_s + R_c + R_e(L_e)) I - U_arc          power source, cables, wire extension
    U_arc   = u_a0 + R_a I + E_a L_a                         during arcing
    dL_e/dt = v_wire - (a I + b L_e I^2)                     wire melting (Process.melting_constants)

For short-circuit (dip) transfer an averaged form is available: the arc is out for a fraction
D = f_s T_sc of the time, and the short-circuit frequency rises as the arc shortens,
f_s = f_s0 - K_f (L_a - L_a0). The arc voltage is then (1 - D) U_arc plus the bridge resistance.

The default constants are the open-arc values listed by Ushio and Mao (1997, Table 2), which the
authors took from open-arc welding and did not fit to their measurements, with two exceptions
stated on the fields: the sign of the arc resistance and the resistivity of the hot wire.
The source voltage is not a parameter: it is set so that the steady state sits at the given
current and CTWD, exactly as ``cosim.arc_current`` anchors its curve at the process current.

At low frequency the response tends to the quasi-static self-regulation slope; at high frequency it
tends to -E_a / (circuit resistance). It does not model droplet detachment, pulsing or
the source's own control loop.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .process import Process


@njit(cache=True)
def _integrate(C, dt, I, Le, Us, v, a, b, kc, r_wire, L, u0, Ra, Ea, sc, f0, Kf, Tsc, Rd, La0):
    n = C.shape[0]
    Is = np.empty(n)
    Les = np.empty(n)
    for k in range(n):
        Is[k] = I
        Les[k] = Le
        La = max(C[k] - Le, 0.0)
        D = 0.0
        if sc:
            D = min(max((f0 - Kf * (La - La0)) * Tsc, 0.0), 0.9)
        U = (kc + r_wire * Le) * I + (1.0 - D) * (u0 + Ra * I + Ea * La) + D * 0.25 * Rd * I
        dI = (Us - U) / L
        dLe = v - (a * I + b * Le * I * I)
        I = max(I + dI * dt, 1.0)
        Le = min(max(Le + dLe * dt, 1e-4), C[k])
    return Is, Les


@dataclass
class ArcCircuit:
    """Lumped electrical and wire-melting constants. SI units."""
    arc_field: float = 700.0             # E_a, V/m (0.7 V/mm, Ushio & Mao 1997 Table 2)
    arc_voltage0: float = 10.0           # u_a0, V (Table 2)
    arc_resistance: float = 0.025        # R_a, ohm (Table 2 magnitude). Ushio & Mao write -R_a I; with that
    #                                      sign the circuit below has a negative total resistance and is
    #                                      unstable, so the conventional rising arc characteristic is used
    source_slope: float = 0.002          # K_s, V/A (Table 2; the paper's source is quoted at 0.18 V/100 A)
    cable_resistance: float = 0.004      # R_c, ohm (Table 2)
    inductance: float = 0.3e-3           # L, H (Table 2; 0.26 mH set on the source)
    wire_resistivity: float = 0.6e-6     # ohm m, mean over the hot extension of a steel wire. Assumed
    #                                      (room temperature 0.15e-6, about 1.1e-6 near 900 C); not in Table 2
    short_circuit: bool = False          # averaged dip-transfer form
    sc_frequency: float = 60.0           # f_s0, Hz (Table 2)
    sc_frequency_slope: float = 1.0e4    # K_f, Hz/m (10 Hz/mm, Table 2)
    sc_duration: float = 2.5e-3          # T_sc, s (Table 2)
    bridge_resistance: float = 0.025     # R_d, ohm (Table 2); averaged over a short circuit as R_d / 4

    def wire_resistance(self, process: Process, extension):
        return self.wire_resistivity * extension / (np.pi * process.wire_diameter ** 2 / 4.0)


@dataclass
class ArcResponse:
    t: np.ndarray
    ctwd: np.ndarray
    current: np.ndarray
    extension: np.ndarray
    arc_length: np.ndarray
    source_voltage: float


class DynamicArc:
    """Time-domain arc current for a CTWD history, anchored at (current, ctwd_set)."""

    def __init__(self, process: Process, ctwd_set: float, current: float | None = None,
                 circuit: ArcCircuit | None = None):
        self.p = process
        self.c = circuit or ArcCircuit()
        self.I0 = float(process.current if current is None else current)
        self.ctwd_set = float(ctwd_set)
        self.Le0 = float(process.extension_for_current(self.I0))
        self.La0 = self.ctwd_set - self.Le0
        if not 0.0 < self.Le0 < self.ctwd_set:
            raise ValueError(f"no steady state: {self.I0:.0f} A needs an extension of {self.Le0 * 1e3:.1f} mm "
                             f"at this wire feed, outside 0..{self.ctwd_set * 1e3:.1f} mm")
        self.Us = self._load_voltage(self.I0, self.Le0, self.La0)

    def _duty(self, La):
        c = self.c
        if not c.short_circuit:
            return 0.0
        return float(np.clip((c.sc_frequency - c.sc_frequency_slope * (La - self.La0)) * c.sc_duration, 0.0, 0.9))

    def _load_voltage(self, I, Le, La):
        c = self.c
        La = max(La, 0.0)
        D = self._duty(La)
        u_arc = c.arc_voltage0 + c.arc_resistance * I + c.arc_field * La
        return ((c.source_slope + c.cable_resistance + c.wire_resistance(self.p, Le)) * I
                + (1.0 - D) * u_arc + D * 0.25 * c.bridge_resistance * I)

    def simulate(self, t, ctwd, dt: float = 2e-5) -> ArcResponse:
        """Integrate from the steady state over the times ``t`` (s) with CTWD values ``ctwd`` (m),
        linearly interpolated. Returns the current at the times ``t``."""
        t = np.asarray(t, float)
        ctwd = np.asarray(ctwd, float)
        p, c = self.p, self.c
        a, b = p.melting_constants()
        v = p.wire_feed_speed
        n = int(np.ceil((t[-1] - t[0]) / dt)) + 1
        tt = t[0] + dt * np.arange(n)
        C = np.interp(tt, t, ctwd)
        r_wire = c.wire_resistivity / (np.pi * p.wire_diameter ** 2 / 4.0)
        Is, Les = _integrate(C, dt, self.I0, self.Le0, self.Us, v, a, b, c.source_slope + c.cable_resistance,
                             r_wire, c.inductance, c.arc_voltage0, c.arc_resistance, c.arc_field,
                             bool(c.short_circuit), c.sc_frequency, c.sc_frequency_slope, c.sc_duration,
                             c.bridge_resistance, self.La0)
        I_t = np.interp(t, tt, Is)
        Le_t = np.interp(t, tt, Les)
        return ArcResponse(t, ctwd, I_t, Le_t, ctwd - Le_t, self.Us)

    def frequency_response(self, frequency: float, amplitude: float = 0.5e-3, periods: int = 6,
                           settle: int = 2, dt: float = 2e-5):
        """Gain (A/m) and phase (deg, current relative to CTWD; -180 is antiphase) of the current
        fundamental under a sinusoidal CTWD, by a DFT at the excitation frequency."""
        T = periods / frequency
        t = np.arange(0.0, T, dt)
        h = amplitude * np.sin(2 * np.pi * frequency * t)
        r = self.simulate(t, self.ctwd_set + h, dt=dt)
        m = t >= settle / frequency
        ref = np.exp(-2j * np.pi * frequency * t[m])
        H = (h[m] * ref).mean()
        Cc = ((r.current[m] - r.current[m].mean()) * ref).mean()
        return float(abs(Cc) / abs(H)), float(np.degrees(np.angle(Cc / H)) % 360 - 360)
