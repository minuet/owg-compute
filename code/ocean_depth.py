"""Ocean-floor depth relations (RULES.md A12), copied here from tectonics/ocean_depth_check.py (HANDOFF_DOWNSTREAM
section 3: shared code the downstream layers need goes to common/). Neither depends on gravity, so both carry over to
the planet. Numbers: PARAM_AUDIT A12 rows (GDH1, GlobSed, densities)."""
import numpy as np


def gdh1(age):
    """Basement depth (m) from age (Myr), Stein & Stein 1992 GDH1."""
    a = np.asarray(age, float)
    return np.where(a < 20, 2600 + 365 * np.sqrt(np.maximum(a, 0)), 5651 - 2473 * np.exp(-0.0278 * a))


def sediment_thickness(age, lat):
    """Straume et al. 2019 (GlobSed) world-ocean analytical model, eq. 2 with Table 4 coefficients:
    Z = sqrt(age) * (53.02 - 2.46*|lat| + 0.045*lat^2) metres. Fitted on open-ocean data (thickness < 1.3 km)."""
    phi = np.abs(lat)
    return np.sqrt(np.maximum(age, 0)) * (53.02 - 2.46 * phi + 0.045 * phi ** 2)


def sediment_shallowing(z, rho_m=3300.0, rho_s=2000.0, rho_w=1030.0):
    """Isostatically loaded sediment of thickness z raises the seafloor by z*(rho_m-rho_s)/(rho_m-rho_w)."""
    return z * (rho_m - rho_s) / (rho_m - rho_w)
