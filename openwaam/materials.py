"""Material property database.

Values are representative literature figures for the alloy families, rounded,
and intended as starting points. Check them against data for your own wire and
heat before using results quantitatively. All units SI (K, kg, m, s).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Material:
    """Thermophysical and mechanical properties of one alloy. SI units."""
    name: str
    rho: float            # density, kg/m3 (single value used for solid and liquid)
    cp_solid: float       # J/kg/K
    cp_liquid: float      # J/kg/K
    k_solid: float        # W/m/K
    k_liquid: float       # W/m/K
    T_solidus: float      # K
    T_liquidus: float     # K
    latent_fusion: float  # J/kg
    viscosity: float      # Pa s (liquid)
    surface_tension: float     # N/m at liquidus
    dsigma_dT: float      # N/m/K
    expansion: float      # volumetric thermal expansion of the liquid, 1/K
    T_boil: float         # K
    latent_vapor: float   # J/kg
    molar_mass: float     # kg/mol
    emissivity: float
    # solid mechanics (room temperature)
    youngs: float         # Pa
    poisson: float
    cte: float            # linear thermal expansion, 1/K
    yield_stress: float   # Pa

    provenance: dict = field(default_factory=dict, compare=False, hash=False)

    def with_(self, **kw) -> "Material":
        return replace(self, **kw)

    # -- enthalpy helpers (specific enthalpy, reference h(0 K) = 0) ----------
    @property
    def cp_mushy(self) -> float:
        return 0.5 * (self.cp_solid + self.cp_liquid) + self.latent_fusion / (
            self.T_liquidus - self.T_solidus)

    def enthalpy(self, T):
        T = np.asarray(T, dtype=float)
        hs = self.cp_solid * self.T_solidus
        hl = hs + self.cp_mushy * (self.T_liquidus - self.T_solidus)
        return np.where(
            T <= self.T_solidus, self.cp_solid * T,
            np.where(T >= self.T_liquidus, hl + self.cp_liquid * (T - self.T_liquidus),
                     hs + self.cp_mushy * (T - self.T_solidus)))

    def thermal_array(self) -> np.ndarray:
        """Packed parameters for the compiled kernels."""
        return np.array([self.rho, self.cp_solid, self.cp_liquid, self.T_solidus,
                         self.T_liquidus, self.latent_fusion, self.k_solid,
                         self.k_liquid], dtype=np.float64)


MATERIALS: dict[str, Material] = {
    "IN718": Material(
        name="IN718", rho=8190.0, cp_solid=560.0, cp_liquid=720.0, k_solid=21.0, k_liquid=30.0,
        T_solidus=1533.0, T_liquidus=1609.0, latent_fusion=2.1e5, viscosity=7.0e-3,
        surface_tension=1.82, dsigma_dT=-3.7e-4, expansion=1.2e-4, T_boil=3190.0,
        latent_vapor=6.4e6, molar_mass=0.0595, emissivity=0.4, youngs=200e9, poisson=0.29,
        cte=14e-6, yield_stress=600e6),
    "ER70S-6": Material(
        name="ER70S-6 mild steel", rho=7200.0, cp_solid=650.0, cp_liquid=800.0,
        k_solid=30.0, k_liquid=35.0, T_solidus=1750.0, T_liquidus=1800.0,
        latent_fusion=2.7e5, viscosity=6.0e-3, surface_tension=1.2,
        dsigma_dT=-3.5e-4, expansion=1.0e-4, T_boil=3100.0, latent_vapor=6.1e6,
        molar_mass=0.0558, emissivity=0.4, youngs=200e9, poisson=0.30,
        cte=1.3e-5, yield_stress=400e6),
    "316L": Material(
        name="316L stainless steel", rho=7300.0, cp_solid=600.0, cp_liquid=775.0,
        k_solid=25.0, k_liquid=30.0, T_solidus=1658.0, T_liquidus=1723.0,
        latent_fusion=2.7e5, viscosity=6.0e-3, surface_tension=1.5,
        dsigma_dT=-4.0e-4, expansion=1.0e-4, T_boil=3090.0, latent_vapor=6.1e6,
        molar_mass=0.0558, emissivity=0.4, youngs=193e9, poisson=0.30,
        cte=1.7e-5, yield_stress=300e6),
    "Ti-6Al-4V": Material(
        name="Ti-6Al-4V", rho=4200.0, cp_solid=670.0, cp_liquid=830.0,
        k_solid=15.0, k_liquid=30.0, T_solidus=1878.0, T_liquidus=1928.0,
        latent_fusion=2.86e5, viscosity=4.0e-3, surface_tension=1.5,
        dsigma_dT=-2.6e-4, expansion=8.0e-5, T_boil=3560.0, latent_vapor=9.8e6,
        molar_mass=0.0446, emissivity=0.4, youngs=110e9, poisson=0.34,
        cte=9.0e-6, yield_stress=880e6),
    "Al-5356": Material(
        name="Al-5356 (Al-Mg)", rho=2500.0, cp_solid=1000.0, cp_liquid=1150.0,
        k_solid=120.0, k_liquid=90.0, T_solidus=847.0, T_liquidus=908.0,
        latent_fusion=3.9e5, viscosity=1.2e-3, surface_tension=0.87,
        dsigma_dT=-1.5e-4, expansion=1.2e-4, T_boil=2700.0, latent_vapor=1.07e7,
        molar_mass=0.027, emissivity=0.2, youngs=70e9, poisson=0.33,
        cte=2.4e-5, yield_stress=130e6),
}


# Handbook comparison references. Retain effective high-temperature inputs
# separately from the room-temperature benchmarks in the audit.
for _key, _ref in {
    "IN718": "Special Metals INCONEL 718, SMC-045, physical constants",
    "Al-5356": "Chen et al. 2021, doi:10.3390/ma14051061, Fig. 3",
    "Ti-6Al-4V": "TIMET TIMETAL 6-4 technical data sheet",
}.items():
    _props = {k: _ref + " (comparison, rounded model value)"
              for k in ("rho", "T_solidus", "T_liquidus")}
    _props.update({k: _ref + " (solid reference only, effective two-phase model estimate)"
                   for k in ("k_solid", "k_liquid", "cp_solid", "cp_liquid")})
    for _liquid in ("cp_liquid", "k_liquid"):
        _props[_liquid] = "OpenWAAM liquid estimate, unverified"
    if _key == "Al-5356":
        for _value in ("T_solidus", "T_liquidus", "rho"):
            _props[_value] = "OpenWAAM Al-Mg estimate, unverified"
    if _key == "Ti-6Al-4V":
        _props["T_solidus"] = "OpenWAAM Ti alloy estimate, unverified"
    _props["emissivity"] = "OpenWAAM surface assumption, depends on oxidation"
    MATERIALS[_key] = replace(MATERIALS[_key], provenance=_props)


def get_material(name: str) -> Material:
    """Look up a built-in alloy by name (see ``openwaam.MATERIALS``)."""
    try:
        return MATERIALS[name]
    except KeyError:
        raise KeyError(f"unknown material {name!r}; available: {sorted(MATERIALS)}") from None
