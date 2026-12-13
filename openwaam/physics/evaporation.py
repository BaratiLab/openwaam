"""Langmuir evaporation with Clausius–Clapeyron saturation at one atmosphere."""
import numpy as np
from numba import njit


@njit(cache=True)
def evaporation_flux(T, T_boil, L_vap, M, beta=0.18):
    """W/m². Return fraction after Anisimov (1968), matching the pool model."""
    Rg = 8.314462
    psat = 101325.0 * np.exp(L_vap * M / Rg * (1.0 / T_boil - 1.0 / T))
    return L_vap * (0.82 if beta == 0.18 else 1.0 - beta) * psat * np.sqrt(M / (2.0 * np.pi * Rg * T))
