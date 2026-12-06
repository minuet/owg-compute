"""Rock-forming record of every spot of today's surface (LANDFORM_INPUTS L1; HANDOFF_DOWNSTREAM step 3, lithology).
What the plate history decides about rocks is where and when igneous and metamorphic rocks were made; which of them
are at the surface today also depends on erosion and sediment cover (surface layer, needs vertical motion and climate),
so this program records formation, not exposure:
  arc        an arc front (topography/volcanoes arc.csv) within BELT_KM at time t: arc volcanic and plutonic rocks
  rift       a continental rift sample (volcanoes rift.csv) within BELT_KM: rift volcanics, rift basins
  collision  a closing continental boundary (both sides continental, closing faster than CONV_M_YR, as the event list)
             within SIDE_KM: regional metamorphism, crustal melting
  craton     inside a delivered craton outline today: old crystalline basement
For each type: the youngest and the oldest snapshot with the record and the number of snapshots. Points and their
positions at each snapshot are those of topography/vertical_motion.py (today's grid carried back with the static polygons),
so both programs describe the same spots. Large igneous provinces and hotspot tracks need their outlines / plume table
(stand-in lacks both) and are not recorded yet.
Output results/landform/lithology_<delivery>/record.nc. Numbers: PARAM_AUDIT 12.6. Earth check against GLiM:
landform/diag/lithology_earth_check.py (E-1129-D06).

Usage: .venv/bin/python planet-history-sim/landform/lithology.py [delivery folder]   (after volcanoes.py and vertical_motion.py)
"""
import csv, json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import pygplates
import netCDF4
from scipy.spatial import cKDTree
from owg_paths import res
from handoff import Delivery
import volcanoes as V

BELT_KM = 162.0          # half the width of Earth's arc-volcano band (5-95 %: 67-392 km from the trench), PARAM_AUDIT 12.4
SIDE_KM = V.SIDE_KM      # collision samples probe 100 km to each side (PARAM_AUDIT 12.1/12.2)
CONV_M_YR = 0.005        # closing threshold of a collision sample, as the event list (PARAM_AUDIT 11.6, 12.2)
TYPES = ["arc", "rift", "collision"]


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else res("tectonics") / "earth_standin"
    d = Delivery(folder)
    R = d.radius_m / 1e3
    t0 = time.time()
    h = netCDF4.Dataset(res("topography") / f"vertical_motion_{folder.name}/history.nc")
    times = [float(t) for t in h["time"][:]]
    lat1, lon1 = np.asarray(h["lat"][:]), np.asarray(h["lon"][:])
    shape = (len(lat1), len(lon1))
    vol = res("topography") / f"volcanoes_{folder.name}"
    rows = {k: list(csv.DictReader(open(vol / f"{k}.csv"))) for k in ("arc", "rift")}
    by_t = {k: {} for k in rows}
    for k, rr in rows.items():
        for r in rr:
            by_t[k].setdefault(float(r["time_ma"]), []).append((float(r["lon"]), float(r["lat"])))
    rot = pygplates.RotationModel(str(d.path("rotations")))
    topo = [pygplates.FeatureCollection(str(f)) for f in d.path("topologies")]
    young = {k: np.full(shape[0] * shape[1], np.nan) for k in TYPES}
    old = {k: np.full(shape[0] * shape[1], np.nan) for k in TYPES}
    count = {k: np.zeros(shape[0] * shape[1], np.int16) for k in TYPES}
    chord = lambda km: 2 * math.sin(km / R / 2)
    for i, t in enumerate(times):
        lt, la = np.asarray(h["lon_t"][i]).ravel(), np.asarray(h["lat_t"][i]).ravel()
        ok = np.flatnonzero(np.isfinite(lt))
        if not len(ok):
            continue
        tree = cKDTree(V.xyz(lt[ok], la[ok]))
        b = V.continental_boundary_samples(d, t, rot=rot, topo=topo)
        src = {"arc": (np.array(by_t["arc"].get(t, [])), BELT_KM), "rift": (np.array(by_t["rift"].get(t, [])), BELT_KM),
               "collision": (b["x"][b["opening"] < -CONV_M_YR], SIDE_KM)}
        for k, (pts, km) in src.items():
            if not len(pts):
                continue
            x = pts if pts.shape[1] == 3 else V.xyz(pts[:, 0], pts[:, 1])
            hit = np.unique(np.concatenate([np.array(n, int) for n in tree.query_ball_point(x, chord(km))] + [np.zeros(0, int)]))
            j = ok[hit]
            young[k][j] = np.where(np.isnan(young[k][j]), t, np.minimum(young[k][j], t))
            old[k][j] = np.where(np.isnan(old[k][j]), t, np.maximum(old[k][j], t))
            count[k][j] += 1
        if i % 40 == 0:
            print(f"{t:.0f} Ma {time.time() - t0:.0f} s", flush=True)
    # craton outline today
    x0 = V.xyz(*[a.ravel() for a in np.meshgrid(lon1, lat1)])
    craton = np.zeros(len(x0), np.int8)
    if d.has("cratons"):
        part = pygplates.PlatePartitioner(pygplates.FeatureCollection(str(d.path("cratons"))), rot, 0.0)
        craton = np.array([part.partition_point(pygplates.PointOnSphere(*p)) is not None for p in x0], np.int8)
    out = res("landform") / f"lithology_{folder.name}"
    out.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(out / "record.nc", "w") as f:
        f.createDimension("lat", shape[0]); f.createDimension("lon", shape[1])
        for name, val, u in [("lat", lat1, "degrees_north"), ("lon", lon1, "degrees_east")]:
            v = f.createVariable(name, "f8", (name,)); v[:] = val; v.units = u
        for k in TYPES:
            for nm, val, typ in [(f"{k}_youngest_ma", young[k], "f4"), (f"{k}_oldest_ma", old[k], "f4"), (f"{k}_snapshots", count[k], "i2")]:
                v = f.createVariable(nm, typ, ("lat", "lon"), zlib=True, **({"fill_value": np.float32(np.nan)} if typ == "f4" else {}))
                v[:] = val.reshape(shape); v.units = "Ma" if typ == "f4" else "1"
        v = f.createVariable("craton_today", "i1", ("lat", "lon")); v[:] = craton.reshape(shape); v.units = "1"
        f.delivery = folder.name
        f.not_recorded = "large igneous provinces, hotspot tracks (need outlines / plume table); exposure and sediment cover (surface layer)"
    summ = {"delivery": folder.name, "points": int(len(x0)),
            "points_with_record": {k: int(np.isfinite(young[k]).sum()) for k in TYPES}, "craton_points": int(craton.sum()),
            "not_recorded": ["lip", "hotspot", "sediment type", "exposure"]}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False), f"-> {out}  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
