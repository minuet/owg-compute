"""Earth stand-in plate history in the hand-off format (common/FORMAT.md; HANDOFF_DOWNSTREAM.md step 1).
Converts the Müller et al. 2022 1000 Ma model (Merdith et al. 2021 + mantle reference frame, v1.2.2) into
results/tectonics/earth_standin/, so the geology and surface layers can be built and Earth-checked before the planet's
own plate history exists. Earth's geography is only a test input here, never planet geography (CLAUDE.md).
Numbers are registered in docs/PARAM_AUDIT.md 12.1.

Usage: .venv/bin/python planet-history-sim/common/earth_standin.py [t_max_ma]   (default 1000; a small value = smoke test)
"""
import csv, json, math, os, sys, time
from datetime import date
from pathlib import Path
import numpy as np
import netCDF4
import pygplates
from owg_paths import ROOT, res

MODEL = ROOT / "reference/earth/plate-model"
ROTATION = MODEL / "Optimisation/1000_0_rotfile_MantleOptimised.rot"   # mantle frame (reference/earth/README.md)
TOPOLOGY_FILES = ["250-0_plate_boundaries.gpml", "410-250_plate_boundaries.gpml", "1000-410-Topologies.gpml",
                  "1000-410-Convergence.gpml", "1000-410-Divergence.gpml", "1000-410-Transforms.gpml",
                  "TopologyBuildingBlocks.gpml"]                       # same set as tectonics/plate_checks.py
EXTRA = {"continents.gpml": MODEL / "Continents/continents.gpml", "cratons.gpml": MODEL / "Cratons/cratons.gpml",
         "static_polygons.gpml": MODEL / "Static_Polygons/static_polygons_Merdith_etal.gpml"}
R_EARTH_M = 6371000.0          # pyGPlates' Earth radius (pygplates.Earth.mean_radius_in_kms = 6371.009) rounded as in plate_checks.R_KM
T_MODEL_MA = 1000              # oldest time of the Müller 2022 topologies
SNAP_MYR = 5                   # snapshot interval (PARAM_AUDIT 12.1)
GRID_DEG = 0.5                 # grid spacing, same lattice as the existing Earth age grids (PARAM_AUDIT 12.1)
TESS_DEG = 0.5                 # trench sample spacing, as earth_mantle_flow_check.TESS_DEG (PARAM_AUDIT 12.1)
VEL_DT_MYR = 1.0               # stage interval for plate velocities, GPlates' default (PARAM_AUDIT 12.1)
NO_PLATE = -1                  # plate_id where no plate polygon covers the point (format convention)
CODES = {"0": "大洋（大陆多边形以外）", "1": "大陆（Müller 2022 大陆多边形以内）"}
OUT = res("tectonics") / "earth_standin"


def link(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(os.path.relpath(src, dst.parent))


def write_grid(path, name, data, lon, lat, units, long_name, t, fill=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as f:
        f.Conventions = "CF-1.8"; f.time_ma = float(t); f.source = "common/earth_standin.py"
        f.createDimension("lat", len(lat)); f.createDimension("lon", len(lon))
        v = f.createVariable("lat", "f8", ("lat",)); v[:] = lat; v.units = "degrees_north"
        v = f.createVariable("lon", "f8", ("lon",)); v[:] = lon; v.units = "degrees_east"
        v = f.createVariable(name, data.dtype, ("lat", "lon"), zlib=True, fill_value=fill)
        v[:] = data; v.units = units; v.long_name = long_name


def partition(partitioner, mp, lat, lon):
    """Plate ID of every node of the lat-lon grid (mp = the nodes as one MultiPointOnSphere, row-major).
    One batched pyGPlates call; checked against per-point partition_point: identical on all nodes (smoke test 2026-11-29)."""
    out = np.full((len(lat), len(lon)), NO_PLATE, np.int32)
    inside = []
    partitioner.partition_geometry(mp, inside)
    for rg, geoms in inside:
        pid = rg.get_feature().get_reconstruction_plate_id()
        for g in geoms:
            ll = np.array(g.to_lat_lon_list())
            i = np.rint((ll[:, 0] - lat[0]) / GRID_DEG).astype(int); j = np.rint((ll[:, 1] - lon[0]) / GRID_DEG).astype(int)
            out[i, j] = pid
            out[i[j == 0], -1] = pid; out[i[j == len(lon) - 1], 0] = pid       # lon -180 and 180 are the same node
    for r in (0, -1):                                                         # a pole row is one point repeated
        v = out[r][out[r] != NO_PLATE]
        if len(v):
            out[r] = v[0]
    return out


def plate_velocity(rot, t, pid, xyz):
    """Velocity (m/yr) of plate pid at points xyz (unit vectors) at time t, from the stage rotation t+dt -> t."""
    t_from = float(t) + VEL_DT_MYR if float(t) + VEL_DT_MYR <= T_MODEL_MA else float(t) - VEL_DT_MYR   # no rotations before T_MODEL_MA
    e = rot.get_rotation(float(t), int(pid), t_from)
    if e.represents_identity_rotation():
        return np.zeros_like(xyz)
    pole, ang = e.get_euler_pole_and_angle()
    w = np.array(pole.to_xyz()) * ang / ((t_from - float(t)) * 1e6)   # rad/yr (sign flips for the backward stage)
    return np.cross(w, xyz) * R_EARTH_M


def subduction_rows(rot, topo, t):
    rows = []
    rt, ss = [], []
    pygplates.resolve_topologies(topo, rot, rt, float(t), ss)
    for s in ss:
        if s.get_feature().get_feature_type() != pygplates.FeatureType.gpml_subduction_zone:
            continue
        seg_id = s.get_feature().get_feature_id().get_string()
        for sub in s.get_shared_sub_segments():
            r = sub.get_overriding_and_subducting_plates(True)
            if r is None:
                continue
            ov, su, pol = r
            ov, su = int(ov.get_feature().get_reconstruction_plate_id()), int(su.get_feature().get_reconstruction_plate_id())
            pts = np.array([q.to_xyz() for q in sub.get_resolved_geometry().to_tessellated(math.radians(TESS_DEG)).get_points()])
            if len(pts) < 2:
                continue
            a, b = pts[:-1], pts[1:]
            mid = a + b; mid /= np.linalg.norm(mid, axis=1, keepdims=True)
            ds = np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1, 1)) * R_EARTH_M
            tan = b - a; tan -= np.einsum("ij,ij->i", tan, mid)[:, None] * mid
            ok = (ds > 0) & (np.linalg.norm(tan, axis=1) > 0)
            mid, ds, tan = mid[ok], ds[ok], tan[ok] / np.linalg.norm(tan[ok], axis=1, keepdims=True)
            left = np.cross(mid, tan)                      # points to the left of the line direction
            n = left if pol == "Left" else -left   # toward the overriding plate
            dv = plate_velocity(rot, t, su, mid) - plate_velocity(rot, t, ov, mid)
            conv = np.einsum("ij,ij->i", dv, n); par = np.einsum("ij,ij->i", dv, tan)
            lat = np.degrees(np.arcsin(np.clip(mid[:, 2], -1, 1))); lon = np.degrees(np.arctan2(mid[:, 1], mid[:, 0]))
            for k in range(len(mid)):
                rows.append([t, seg_id, round(lon[k], 4), round(lat[k], 4), su, ov, f"{conv[k]:.5f}", f"{par[k]:.5f}", "",
                             round(ds[k], 1)])
    return rows


def main():
    t_max = int(sys.argv[1]) if len(sys.argv) > 1 else T_MODEL_MA
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. plate history proper: links to the model files (FORMAT 5.1)
    link(OUT / "plates/rotations.rot", ROTATION)
    for f in TOPOLOGY_FILES:
        link(OUT / "plates/topologies" / f, MODEL / "Topologies" / f)
    for k, v in EXTRA.items():
        link(OUT / "plates" / k, v)
    rot = pygplates.RotationModel(str(ROTATION))
    topo = [pygplates.FeatureCollection(str(MODEL / "Topologies" / f)) for f in TOPOLOGY_FILES]
    conts = pygplates.FeatureCollection(str(EXTRA["continents.gpml"]))

    # 2. grids every SNAP_MYR: plate_id, crust_type (continent / ocean only)
    lat = np.arange(-90.0, 90.0 + 1e-9, GRID_DEG); lon = np.arange(-180.0, 180.0 + 1e-9, GRID_DEG)
    mp = pygplates.MultiPointOnSphere([(a, b) for a in lat for b in lon])
    times = list(range(0, t_max + 1, SNAP_MYR))
    for t in times:
        pid = partition(pygplates.PlatePartitioner(topo, rot, float(t)), mp, lat, lon)
        write_grid(OUT / f"grids/plate_id/plate_id_{t:.2f}Ma.nc", "plate_id", pid, lon, lat, "1", "plate ID (Müller 2022 topologies)", t, NO_PLATE)
        ct = (partition(pygplates.PlatePartitioner(conts, rot, float(t)), mp, lat, lon) != NO_PLATE).astype(np.int8)
        write_grid(OUT / f"grids/crust_type/crust_type_{t:.2f}Ma.nc", "crust_type", ct, lon, lat, "1", "crust type code (manifest)", t)
        if t % 100 == 0:
            print(f"grids {t} Ma  {time.time() - t0:.0f} s", flush=True)

    # 3. seafloor age: existing GPlately grids (tectonics/earth_grid_checks.py; EVIDENCE.md, the entry citing earth_age_grids), renamed to the format
    age_times = []
    for p in sorted((res("tectonics") / "earth_age_grids").glob("earth_SEAFLOOR_AGE_grid_*_Ma.nc"), key=lambda q: float(q.name.split("_")[-2])):
        t = float(p.name.split("_")[-2])
        if t > t_max:
            continue
        with netCDF4.Dataset(p) as f:
            z = np.ma.filled(f["z"][:].astype(np.float32), np.nan); la = f["lat"][:]; lo = f["lon"][:]
        write_grid(OUT / f"grids/seafloor_age/seafloor_age_{t:.2f}Ma.nc", "seafloor_age", z, lo, la, "Myr", "seafloor age", t, np.float32(np.nan))
        age_times.append(t)

    # 4. crust thickness at 0 Ma only: CRUST1.0 (Laske et al. 2013), top of sediments to Moho, 1 deg cells from 89.5 N
    th = np.load(res("topography") / "crust1_thickness.npz")["thickness_km"][::-1].astype(np.float32) * 1000.0
    write_grid(OUT / "grids/crust_thickness/crust_thickness_0.00Ma.nc", "crust_thickness", th,
               np.arange(-179.5, 180, 1.0), np.arange(-89.5, 90, 1.0), "m", "crustal thickness, CRUST1.0 (present only)", 0.0)

    # 5. subduction samples every SNAP_MYR
    n_sub = 0
    (OUT / "tables").mkdir(exist_ok=True)
    with open(OUT / "tables/subduction.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_ma", "segment_id", "lon", "lat", "subducting_plate_id", "overriding_plate_id",
                    "conv_rate_m_per_yr", "parallel_rate_m_per_yr", "subducting_age_myr", "sample_length_m"])
        for t in times:
            rows = subduction_rows(rot, topo, t); w.writerows(rows); n_sub += len(rows)
    print(f"subduction rows {n_sub}  {time.time() - t0:.0f} s", flush=True)

    # 6. manifest
    snap = [float(t) for t in times]
    man = {
        "format_version": "1", "name": "earth_standin",
        "producer": "common/earth_standin.py; Müller et al. 2022 v1.2.2 (Merdith et al. 2021 + mantle frame)",
        "created": str(date.today()), "planet_radius_m": R_EARTH_M,
        "time_start_ma": float(t_max), "time_end_ma": 0.0, "snapshot_times_ma": snap,
        "reference_frame": {"anchor_plate_id": 0, "frame": "mantle (MantleOptimised rotation file)", "true_polar_wander": "缺"},
        "crust_type_codes": CODES,
        "items": {
            "rotations": {"status": "有", "files": "plates/rotations.rot", "source": str(ROTATION.relative_to(ROOT))},
            "topologies": {"status": "有", "files": "plates/topologies/*.gpml", "times_ma": f"{T_MODEL_MA}~0"},
            "continents": {"status": "有", "files": "plates/continents.gpml"},
            "cratons": {"status": "有", "files": "plates/cratons.gpml"},
            "static_polygons": {"status": "有", "files": "plates/static_polygons.gpml"},
            "plate_id": {"status": "有", "files": "grids/plate_id/plate_id_{t:.2f}Ma.nc", "times_ma": snap,
                         "resolution": f"{GRID_DEG} deg", "note": f"{NO_PLATE} = 无板块覆盖"},
            "crust_type": {"status": "有", "files": "grids/crust_type/crust_type_{t:.2f}Ma.nc", "times_ma": snap,
                           "resolution": f"{GRID_DEG} deg", "note": "只分大陆、大洋；岛弧、洋底高原替身缺。大陆多边形越早越不全：大陆占地表 0 Ma 41%、500 Ma 25%、1000 Ma 17%，减少的部分是模型缺轮廓，不是真实的大陆增长（E-1129-D01）"},
            "seafloor_age": {"status": "有", "files": "grids/seafloor_age/seafloor_age_{t:.2f}Ma.nc", "times_ma": age_times,
                             "resolution": "0.5 deg", "source": "GPlately SeafloorGrid（tectonics/earth_grid_checks.py，EVIDENCE 第 163 行一条）",
                             "note": "只有列出的时刻；更早替身缺。0 Ma 有约 0.2% 的有年龄面积大于 200 Myr，集中在南极大陆边缘，是年龄图生成时的边缘残留（E-1129-D01）"},
            "crust_thickness": {"status": "有", "files": "grids/crust_thickness/crust_thickness_{t:.2f}Ma.nc", "times_ma": [0.0],
                                "resolution": "1 deg（格心 ±0.5）", "source": "CRUST1.0（Laske 等 2013）沉积顶到莫霍面",
                                "note": "过去时刻替身缺"},
            "crust_age": {"status": "替身缺"},
            "dynamic_topography": {"status": "替身缺"},
            "stress": {"status": "替身缺", "note": "只有现今（世界应力图），未转入"},
            "events": {"status": "替身缺", "note": "待从拓扑提取（交接第 1 步后半）"},
            "plumes": {"status": "替身缺"},
            "subduction": {"status": "有", "files": "tables/subduction.csv", "times_ma": snap, "resolution": f"{TESS_DEG} deg 沿海沟",
                           "note": "subducting_age_myr 未填，可由 seafloor_age 读"},
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"done {time.time() - t0:.0f} s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
