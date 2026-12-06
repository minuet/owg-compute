"""Large-scale terrain from a plate-history delivery (PIPELINE step 3; RULES.md A12, A20, A21; HANDOFF_DOWNSTREAM step 2).
Replaces planet_terrain.build_terrain, which belonged to the abandoned force model: that model delivered no crustal
thickness, so build_terrain made one up from the tectonic setting (margin profiles, orogen decay, rift thinning) and
pasted Earth's measured distributions on top (continental residuals, island-arc and hotspot quantiles, shelf widths).
In the new scheme the plate layer keeps the books on crustal thickness (common/FORMAT.md 5.2), so here every height
comes from a delivered quantity through a physical relation; what the delivery lacks stays empty and is reported
(CLAUDE.md: no pasting of statistics; FORMAT.md 1.3: nothing filled in).

Grid: the delivery's crust_type grid at time t (no grid of its own). Height h relative to the present-day sea of the
reference relations, by the crust type at the cell:
  ocean (code named 大洋...)   -(GDH1(age) - sediment shallowing(min(GlobSed thickness(age, lat), SED_MAX_M)))
                               (RULES A12; common/ocean_depth.py)
  other crust types           Earth's median elevation for the crustal thickness (CRUST1.0 curve,
                               results/topography/crust_elevation_curve.json, RULES A21; Airy isostasy depends on density
                               ratios only, so it carries over to the planet)
  trenches                    ocean cells of the subducting plate (plate_id grid) within TRENCH_W_KM of a trench sample
                               (subduction table) deepened by TRENCH_DEEP_M * (1 - d / TRENCH_W_KM)
  everything                  + dynamic_topography when delivered
Sea level: today the level that leaves `ocean_fraction` of the surface under water (a planet setting, SETTINGS.md;
RULES A20). At time t the long-term change of topography/sea_level.py (GDH1 curve, results/topography/sea_level_<delivery>.json)
is applied as in topography/vertical_motion.py: continents - S(t), ocean floor - (d0 - D(t)).
Not here (other layers or still missing): erosion and deposition (shelves, coastal plains, sediment fill of closed
basins: hydro and later surface processes), hotspot swells and plateaus (need the plume table), the thermal state of
rifted lithosphere (rift flanks, post-rift subsidence).

Output results/topography/terrain_<delivery>/terrain_<t>Ma.nc (elev_m relative to the sea of t, crust code) and
summary.json (components missing at each time, sea-level shift, hypsometry). Numbers: PARAM_AUDIT 12.7.
Earth check: topography/diag/terrain_earth_check.py (E-1129-D07).

Usage: .venv/bin/python planet-history-sim/topography/terrain.py <ocean_fraction> [delivery folder] [t_ma ...]   (default 0 Ma)
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from scipy.spatial import cKDTree
from owg_paths import res
from handoff import Delivery, Missing
from sphere import xyz, lookup
from ocean_depth import gdh1, sediment_thickness, sediment_shallowing

SED_MAX_M = 1300.0       # GlobSed analytical model fitted on open-ocean sediment < 1.3 km (Straume et al. 2019; PARAM_AUDIT 12.7)
TRENCH_DEEP_M = 3500.0   # trenches 3-4 km below the adjacent floor (Kearey, Klepeis & Vine 2009; PARAM_AUDIT 12.7)
TRENCH_W_KM = 80.0       # trench 50-100 km wide (same source); deepening over this distance from the axis
CURVE = json.loads((res("topography") / "crust_elevation_curve.json").read_text())["thickness_km_vs_median_elevation_m"]


def elevation_from_thickness(th_m):
    """Earth median elevation (m) for crustal thickness th (m); outside the curve the end values (np.interp)."""
    t = np.array([c[0] for c in CURVE], float); e = np.array([c[1] for c in CURVE], float)
    return np.interp(np.asarray(th_m, float) / 1e3, t, e)


def area_weights(lat, nlon):
    return np.cos(np.radians(lat))[:, None] * np.ones((1, nlon))


def hypsometry(elev, w, lat):
    """Area-weighted terrain statistics (same quantities as results/topography/earth_hypsometry.json)."""
    ok = np.isfinite(elev)
    land, ocean = ok & (elev > 0), ok & (elev <= 0)
    noant = land & (lat[:, None] * np.ones_like(elev) > -60)
    s = lambda m: float(w[m].sum())
    f = lambda m, base: s(m & base) / max(s(base), 1e-12)
    mean = lambda m: float((w[m] * elev[m]).sum() / max(s(m), 1e-12))
    return {"land_frac_of_surface": s(land) / s(ok), "land_mean_m": mean(land), "land_mean_excl_antarctica_m": mean(noant),
            "land_above_1000m_frac_excl_antarctica": f(elev > 1000, noant),
            "land_above_2000m_frac_excl_antarctica": f(elev > 2000, noant),
            "ocean_mean_depth_m": -mean(ocean), "shelf_0_200m_frac_of_ocean": f(elev > -200, ocean),
            "ocean_shallower_1000m_frac": f(elev > -1000, ocean), "cells_with_height_frac": s(ok) / float(w.sum())}


def raw_heights(d, t):
    """Heights (m) relative to the reference sea before any sea-level change, on the crust_type grid at t; and a report."""
    lon, lat, code = d.grid("crust_type", t)
    LO, LA = np.meshgrid(lon, lat)
    x = xyz(LO.ravel(), LA.ravel())
    code = code.ravel().astype(int)
    oc_codes = [k for k, v in d.crust_type_codes.items() if v.startswith("大洋")]
    ocean = np.isin(code, oc_codes)
    h = np.full(len(x), np.nan)
    rep = {"t_ma": t}
    if d.has("seafloor_age", t):
        age = lookup(*d.grid("seafloor_age", t), x[ocean])
        sed = np.minimum(sediment_thickness(age, LA.ravel()[ocean]), SED_MAX_M)
        h[ocean] = -(gdh1(age) - sediment_shallowing(sed))
        rep["ocean_cells_without_age"] = int((~np.isfinite(age)).sum())
    else:
        rep["seafloor_age"] = "missing"
    if d.has("crust_thickness", t):
        h[~ocean] = elevation_from_thickness(lookup(*d.grid("crust_thickness", t), x[~ocean]))
    else:
        rep["crust_thickness"] = "missing"
    # trenches: ocean cells of the subducting plate near a trench sample
    try:
        rows = [r for r in d.table("subduction") if float(r["time_ma"]) == t]
    except Missing as e:
        rows = []; rep["subduction"] = str(e)
    if rows and d.has("plate_id", t):
        tx = xyz(np.array([float(r["lon"]) for r in rows]), np.array([float(r["lat"]) for r in rows]))
        sub = np.array([int(r["subducting_plate_id"]) for r in rows])
        R = d.radius_m / 1e3
        dist, k = cKDTree(tx).query(x, distance_upper_bound=2 * math.sin(TRENCH_W_KM / R / 2))
        near = np.isfinite(dist)
        pid = lookup(*d.grid("plate_id", t), x[near]).astype(int)
        hit = np.flatnonzero(near)[(pid == sub[k[near]]) & ocean[near]]
        dkm = 2 * np.arcsin(dist[hit] / 2) * R
        h[hit] -= TRENCH_DEEP_M * (1 - dkm / TRENCH_W_KM)
        rep["trench_cells"] = int(len(hit))
    elif not rows:
        rep.setdefault("subduction", "no trench samples at this time")
    if d.has("dynamic_topography", t):
        h += lookup(*d.grid("dynamic_topography", t), x)
    else:
        rep["dynamic_topography"] = "missing"
    return lon, lat, code.reshape(len(lat), len(lon)), h.reshape(len(lat), len(lon)), ocean.reshape(len(lat), len(lon)), rep


def present_shift(h, w, ocean_fraction):
    """Sea level (m, in the reference heights) that leaves ocean_fraction of the surface under water.
    The fraction is taken of the cells that have a height; the share without one is reported with it."""
    ok = np.isfinite(h)
    hv, wv = h[ok], w[ok]
    o = np.argsort(hv); cw = np.cumsum(wv[o]) / wv.sum()
    return float(hv[o][np.searchsorted(cw, ocean_fraction)]), float(1 - wv.sum() / w.sum())


def main():
    frac = float(sys.argv[1])
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else res("tectonics") / "earth_standin"
    times = [float(a) for a in sys.argv[3:]] or [0.0]
    d = Delivery(folder)
    t0 = time.time()
    out = res("topography") / f"terrain_{folder.name}"
    out.mkdir(parents=True, exist_ok=True)
    lon, lat, code0, h0, oc0, rep0 = raw_heights(d, 0.0)
    w0 = area_weights(lat, len(lon))
    shift0, miss0 = present_shift(h0, w0, frac)
    slf = res("topography") / f"sea_level_{folder.name}.json"
    curve = json.loads(slf.read_text())["curves"]["GDH1"] if slf.exists() else []
    tl = np.array([r["t_ma"] for r in curve]); d0 = curve[0]["mean_depth_m"] if curve else np.nan
    summ = {"delivery": folder.name, "ocean_fraction": frac, "present_sea_level_in_reference_m": round(shift0, 1),
            "share_without_height_at_0ma": round(miss0, 4),
            "sea_level_curve": str(slf.name) if curve else "missing", "times": []}
    import netCDF4
    for t in times:
        lon, lat, code, h, oc, rep = (lon, lat, code0, h0, oc0, rep0) if t == 0.0 else raw_heights(d, t)
        if len(tl) and tl[0] <= t <= tl[-1]:
            S = float(np.interp(t, tl, [r["sea_level_m"] for r in curve]))
            D = float(np.interp(t, tl, [r["mean_depth_m"] for r in curve]))
        else:
            S = D = np.nan; rep["sea_level_change"] = "missing (outside the long-term sea-level curve)"
        elev = np.where(oc, h - (d0 - D), h - S) - shift0
        w = area_weights(lat, len(lon))
        rep["sea_level_change_m"] = None if np.isnan(S) else round(S, 1)
        rep["hypsometry"] = {k: round(v, 4) for k, v in hypsometry(elev, w, lat).items()}
        summ["times"].append(rep)
        with netCDF4.Dataset(out / f"terrain_{t:.2f}Ma.nc", "w") as f:
            f.createDimension("lat", len(lat)); f.createDimension("lon", len(lon))
            for name, val, u in [("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")]:
                v = f.createVariable(name, "f8", (name,)); v[:] = val; v.units = u
            v = f.createVariable("elev_m", "f4", ("lat", "lon"), zlib=True, fill_value=np.float32(np.nan))
            v[:] = elev; v.units = "m"; v.description = "height above the sea of time t (negative = below); NaN = component missing"
            v = f.createVariable("crust_type", "i1", ("lat", "lon"), zlib=True); v[:] = code; v.units = "1"
            f.delivery = folder.name; f.time_ma = t; f.ocean_fraction = frac; f.radius_m = d.radius_m
        print(f"{t:.0f} Ma {time.time() - t0:.0f} s", json.dumps({k: v for k, v in rep.items() if k != "hypsometry"}, ensure_ascii=False))
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ["times"][0]["hypsometry"]), f"-> {out}  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
