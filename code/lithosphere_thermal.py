"""Lithosphere thermal bookkeeping (gap fill part 1; PARAM_AUDIT 12.9; Earth check topography/diag/lithosphere_thermal_earth_check.py).
The thickness-median curve of terrain.py is the equilibrium state (E-1129-D11: no event record +30 m, craton 0 m).
A tectonic event leaves the lithosphere thinned by beta (temperature T1 already at depth a / beta); afterwards it cools
as McKenzie's (1978) plate: 1-D conduction between T = 0 at the surface and T = T1 at depth a. Land uplift =
alpha * integral_0^a (T - T_eq) dz (compensation by air, ratio 1).
  rift            beta = crust thickness before / after (uniform stretching)
  arc, collision  beta = a / L_ARC_M (back-arc lithosphere thinned by mantle-wedge flow; orogens inherit it)
"""
import numpy as np

A_M, T1_C, ALPHA, KAPPA = 125e3, 1333.0, 3.28e-5, 8e-7
L_ARC_M = 60e3
N_TERMS, DZ_M = 100, 250.0
MYR_S = 1e6 * 365.25 * 86400


def tau_myr():
    return A_M ** 2 / (np.pi ** 2 * KAPPA) / MYR_S


def uplift_m(beta, t_myr):
    """Thermal uplift (m) t_myr after the lithosphere was thinned by beta (arrays broadcast; beta <= 1 or t NaN -> 0)."""
    beta, t = np.broadcast_arrays(np.asarray(beta, float), np.asarray(t_myr, float))
    z = np.arange(DZ_M / 2, A_M, DZ_M)
    n = np.arange(1, N_TERMS + 1)
    S = np.sin(np.outer(n, z) * np.pi / A_M)                       # (n, z)
    integ = A_M / (n * np.pi) * (1 - np.cos(n * np.pi))             # integral_0^a sin(n pi z / a) dz
    bq = np.unique(np.round(np.where(np.isfinite(beta) & (beta > 1), beta, 1.0), 3))
    tab = {}
    for b in bq:
        d0 = T1_C * (np.minimum(z * b / A_M, 1.0) - z / A_M)         # initial anomaly
        tab[b] = 2 / A_M * (S * d0).sum(1) * DZ_M * integ           # per-mode contribution at t = 0
    out = np.zeros(beta.shape)
    ok = np.isfinite(beta) & (beta > 1) & np.isfinite(t)
    tt = np.maximum(t[ok], 0.0)
    bb = np.round(beta[ok], 3)
    dec = np.exp(-np.outer(tt, n ** 2) / tau_myr())                 # (cells, n)
    coef = np.array([tab[b] for b in bb]) if len(bb) else np.zeros((0, N_TERMS))
    out[ok] = ALPHA * (dec * coef).sum(1)
    return out


def exact_t0_m(beta):
    return ALPHA * T1_C * A_M * (1 - 1 / np.asarray(beta, float)) / 2
