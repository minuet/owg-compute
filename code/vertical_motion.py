"""Vertical-motion history (LANDFORM_INPUTS L2 and section 3 item 2; HANDOFF_DOWNSTREAM step 3): for every spot of
today's surface, its height relative to the sea of each snapshot, so that canyons, terraces, raised shorelines and
exhumed granites can be traced to when and how much a place went up or down.

Points: today's surface on a regular PTS_DEG grid (cell centres). Each point is carried back in time with its plate
(static polygons at 0 Ma, the GPlates way of reconstructing present-day points; the plate_id grid at 0 Ma if the delivery
has no static polygons). A point exists at time t when its static polygon exists then and, for ocean floor today,
when the floor is at least t old (younger floor did not exist yet).

Height relative to the sea of time t, by the crust it sits on (the crust_type grid at the reconstructed position):
  ocean floor   -(depth(age at t) + d0 - d(t)), age at t = age today - t; depth(age) = GDH1 (Stein & Stein 1992, as
                topography/sea_level.py). d0, d(t): mean ocean depth today and at t (topography/sea_level.sea_level_curve);
                with the water volume and ocean area fixed the mean water depth stays d0, so the whole floor is d0 - d(t)
                deeper below the sea than the age alone says. Basement depth: sediments are not included.
  continent     e(thickness at t) - S(t): e = Earth's median elevation for a crustal thickness (CRUST1.0 curve,
                results/topography/crust_elevation_curve.json, E-1121 audit; Airy isostasy depends only on density ratios so
                it carries over to the planet); S(t) = long-term sea-level change (topography/sea_level.py, GDH1 curve).
  both          + dynamic topography at t when delivered.
A component the delivery lacks at t (crust_thickness, seafloor_age, dynamic_topography) leaves the height empty (NaN)
and is reported in summary.json; nothing is filled in.
Not included (later layers): erosion and exhumation (surface layer), sediment loading, flexure, transient thermal
state of rifted or heated lithosphere (rift-flank uplift, post-rift thermal subsidence; needs the thickness history).

Output results/topography/vertical_motion_<delivery>/history.nc: dims time, lat, lon (today's grid); variables lon_t,
lat_t (position at t), crust (code at t), elev_rel_sea_m; per time sea_level_m; plus uplift_rate_now_m_per_myr
(between the two youngest snapshots that both have a height). summary.json: what was available at which times.
Numbers: PARAM_AUDIT 12.5. Earth check: topography/diag/vertical_motion_earth_check.py (E-1129-D05).

Usage: .venv/bin/python planet-history-sim/topography/vertical_motion.py [delivery folder]
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import pygplates
from owg_paths import res
from handoff import Delivery
import volcanoes as V
from sea_level import gdh1, sea_level_curve

PTS_DEG = 1.0            # point spacing: the coarsest delivered grid (crust_thickness, 1 deg) (PARAM_AUDIT 12.5)
CURVE = json.loads((res("topography") / "crust_elevation_curve.json").read_text())["thickness_km_vs_median_elevation_m"]


def cont_elevation(th_m):
    """Earth median elevation (m) for crustal thickness th (m); outside the curve's range the end values (np.interp)."""
    t = np.array([c[0] for c in CURVE], float); e = np.array([c[1] for c in CURVE], float)
    return np.interp(th_m / 1e3, t, e)


def rotate(rot, t, pid, x):
    """Rotate today's points x of plate pid to their position at time t."""
    e = rot.get_rotation(float(t), int(pid))
    if e.represents_identity_rotation():
        return x
    pole, ang = e.get_euler_pole_and_angle()
    k = np.array(pole.to_xyz())
    return x * math.cos(ang) + np.cross(k, x) * math.sin(ang) + np.outer(x @ k, k) * (1 - math.cos(ang))


def plates_today(d, rot, x):
    """(plate id, oldest time the point's polygon exists) for every point; static polygons if delivered."""
    if d.has("static_polygons"):
        part = pygplates.PlatePartitioner(pygplates.FeatureCollection(str(d.path("static_polygons"))), rot, 0.0)
        pid = np.zeros(len(x), int); t_old = np.full(len(x), np.inf)
        for k, p in enumerate(x):
            f = part.partition_point(pygplates.PointOnSphere(*p))
            if f is not None:
                pid[k] = f.get_feature().get_reconstruction_plate_id()
                t_old[k] = float(f.get_feature().get_valid_time()[0])      # distant past = inf
        return pid, t_old, "static_polygons"
    lon, lat, z = d.grid("plate_id", 0.0)
    return V.lookup(lon, lat, z, x).astype(int), np.full(len(x), np.inf), "plate_id grid at 0 Ma"


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else res("tectonics") / "earth_standin"
    d = Delivery(folder)
    t0 = time.time()
    rot = pygplates.RotationModel(str(d.path("rotations")))
    lat1 = np.arange(90 - PTS_DEG / 2, -90, -PTS_DEG); lon1 = np.arange(-180 + PTS_DEG / 2, 180, PTS_DEG)
    LO, LA = np.meshgrid(lon1, lat1)
    x0 = V.xyz(LO.ravel(), LA.ravel())
    pid, t_old, pid_src = plates_today(d, rot, x0)
    print(f"plates {time.time() - t0:.0f} s ({pid_src})", flush=True)
    cont_codes = [int(k) for k, v in d.crust_type_codes.items() if v.startswith("大陆")]
    age0 = V.lookup(*d.grid("seafloor_age", 0.0), x0) if d.has("seafloor_age", 0.0) else np.full(len(x0), np.nan)
    sl = {r["t_ma"]: r for r in sea_level_curve(d)["GDH1"]} if d.has("seafloor_age", 0.0) else {}
    d0 = sl[0.0]["mean_depth_m"] if sl else np.nan
    times = sorted(d.snapshot_times)
    tl = np.array(sorted(sl)); S_of = lambda t: np.interp(t, tl, [sl[u]["sea_level_m"] for u in tl]) if len(tl) and tl[0] <= t <= tl[-1] else np.nan
    D_of = lambda t: np.interp(t, tl, [sl[u]["mean_depth_m"] for u in tl]) if len(tl) and tl[0] <= t <= tl[-1] else np.nan
    n, nt = len(x0), len(times)
    lon_t = np.full((nt, n), np.nan, np.float32); lat_t = lon_t.copy(); elev = lon_t.copy()
    crust = np.full((nt, n), -1, np.int8)
    avail = []
    for i, t in enumerate(times):
        xt = np.full((n, 3), np.nan)
        live = t <= t_old
        for p in np.unique(pid[live]):
            m = live & (pid == p)
            xt[m] = rotate(rot, t, p, x0[m])
        ok = np.isfinite(xt[:, 0])
        plo, pla = V.lonlat(xt[ok])
        lon_t[i, ok], lat_t[i, ok] = plo, pla
        c = V.lookup(*d.grid("crust_type", t), xt[ok]).astype(int)
        crust[i, ok] = c
        iscont = np.zeros(n, bool); iscont[ok] = np.isin(c, cont_codes)
        e = np.full(n, np.nan)
        a = age0 - t
        oc = ok & ~iscont & np.isfinite(a) & (a >= 0)
        S, D = S_of(t), D_of(t)
        e[oc] = -(gdh1(a[oc]) + d0 - D)
        have_th = d.has("crust_thickness", t)
        if have_th:
            th = V.lookup(*d.grid("crust_thickness", t), xt[iscont])
            e[iscont] = cont_elevation(th) - S
        have_dt = d.has("dynamic_topography", t)
        if have_dt:
            e[ok] += V.lookup(*d.grid("dynamic_topography", t), xt[ok])
        elev[i] = e
        avail.append({"t_ma": t, "points": int(ok.sum()), "ocean_with_height": int(np.isfinite(e[oc]).sum()),
                      "continent": int(iscont.sum()), "continent_with_height": int(np.isfinite(e[iscont]).sum()),
                      "sea_level": bool(np.isfinite(S)), "crust_thickness": have_th, "dynamic_topography": have_dt})
        if i % 40 == 0:
            print(f"{t:.0f} Ma {time.time() - t0:.0f} s", flush=True)
    # present uplift rate: two youngest snapshots that both have a height
    rate = np.full(n, np.nan, np.float32)
    for k in range(n):
        j = np.flatnonzero(np.isfinite(elev[:, k]))[:2]
        if len(j) == 2 and j[0] == 0:
            rate[k] = (elev[0, k] - elev[j[1], k]) / (times[j[1]] - times[0])
    out = res("topography") / f"vertical_motion_{folder.name}"
    out.mkdir(parents=True, exist_ok=True)
    import netCDF4
    with netCDF4.Dataset(out / "history.nc", "w") as f:
        f.createDimension("time", nt); f.createDimension("lat", len(lat1)); f.createDimension("lon", len(lon1))
        for name, val, dims, u in [("time", np.array(times), ("time",), "Ma"), ("lat", lat1, ("lat",), "degrees_north"),
                                   ("lon", lon1, ("lon",), "degrees_east")]:
            v = f.createVariable(name, "f8", dims); v[:] = val; v.units = u
        sh = (nt, len(lat1), len(lon1))
        for name, val, u, desc in [("lon_t", lon_t, "degrees_east", "position at time t of today's point"),
                                   ("lat_t", lat_t, "degrees_north", "idem"),
                                   ("elev_rel_sea_m", elev, "m", "height above the sea of time t (negative = below); NaN = no data")]:
            v = f.createVariable(name, "f4", ("time", "lat", "lon"), zlib=True, fill_value=np.float32(np.nan))
            v[:] = val.reshape(sh); v.units = u; v.description = desc
        v = f.createVariable("crust", "i1", ("time", "lat", "lon"), zlib=True); v[:] = crust.reshape(sh)
        v.units = "1"; v.description = "crust_type code at time t (manifest crust_type_codes); -1 = point does not exist"
        v = f.createVariable("sea_level_m", "f8", ("time",)); v[:] = [S_of(t) for t in times]; v.units = "m"
        v = f.createVariable("uplift_rate_now_m_per_myr", "f4", ("lat", "lon"), fill_value=np.float32(np.nan))
        v[:] = rate.reshape(sh[1:]); v.units = "m/Myr"
        f.delivery = folder.name; f.plate_assignment = pid_src
    summ = {"delivery": folder.name, "points": n, "pts_deg": PTS_DEG, "plate_assignment": pid_src,
            "continent_heights_at": [a["t_ma"] for a in avail if a["continent_with_height"]],
            "ocean_heights_at": [a["t_ma"] for a in avail if a["ocean_with_height"]],
            "uplift_rate_points": int(np.isfinite(rate).sum()),
            "missing": {k: d.manifest["items"][k]["status"] for k in ("crust_thickness", "seafloor_age", "dynamic_topography")
                        if k in d.manifest["items"]},
            "per_time": avail}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_time"}, ensure_ascii=False)[:800])
    print(f"-> {out}  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
