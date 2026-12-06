"""Read the terrain of topography/terrain.py (results/topography/terrain_<delivery>/terrain_<t>Ma.nc) for the surface programs
(climate screening, look, fit, migration, preview), so they all take a terrain name instead of the force model's seed
folders (HANDOFF_DOWNSTREAM step 2).

    T = load("earth_standin")            # or a path to a terrain_<name> folder; t defaults to 0 Ma
    e = on_cells(T, lat_deg, lon_deg)    # height at the grid node nearest to each cell centre (no new information)
    r = rift_xyz(T)                      # active rift samples at t (geology volcano list), unit vectors, or None
Cells whose height is missing in the terrain (a component the delivery lacks, e.g. holes in the seafloor-age grid) are
oceanic or continental crust without a height; on_cells keeps them NaN and callers decide (and report) how they count.
"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from owg_paths import res
from sphere import xyz, lookup


def folder(name):
    p = Path(name)
    return p if p.is_dir() else res("topography") / f"terrain_{name}"


def load(name, t=0.0):
    import netCDF4
    src = folder(name)
    with netCDF4.Dataset(src / f"terrain_{float(t):.2f}Ma.nc") as f:
        return {"dir": src, "name": f.delivery, "t": float(t), "lon": np.asarray(f["lon"][:]), "lat": np.asarray(f["lat"][:]),
                "elev": np.ma.filled(f["elev_m"][:], np.nan).astype(float), "crust": np.asarray(f["crust_type"][:]),
                "radius_km": float(f.radius_m) / 1e3}


def on_cells(T, lat_deg, lon_deg, var="elev"):
    """T[var] at the node nearest to each (lat, lon) cell centre; lat_deg (H,), lon_deg (W,) -> (H, W)."""
    LO, LA = np.meshgrid(lon_deg, lat_deg)
    return lookup(T["lon"], T["lat"], T[var], xyz(LO.ravel(), LA.ravel())).reshape(len(lat_deg), len(lon_deg))


def rift_xyz(T):
    """Active continental rift samples at time t from the geology volcano list (results/topography/volcanoes_<name>/rift.csv)."""
    f = res("topography") / f"volcanoes_{T['name']}" / "rift.csv"
    if not f.exists():
        return None
    rows = [r for r in csv.DictReader(open(f)) if float(r["time_ma"]) == T["t"]]
    return xyz(np.array([float(r["lon"]) for r in rows]), np.array([float(r["lat"]) for r in rows])) if rows else np.zeros((0, 3))
