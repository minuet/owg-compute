"""Volcano list (LANDFORM_INPUTS L4, PLATE_PLAN layer 5; HANDOFF_DOWNSTREAM step 3).
At every snapshot of the delivery, where volcanism is going on, recorded on the plate that carries it, so that the list
gives each volcanic zone's type, age span and present position (extinct ones included):
  arc      volcanic front ARC_KM from every converging trench sample of the subduction table, on the overriding plate
           (ARC_KM = Earth-measured median trench-volcano distance, geology/diag/volcano_earth_check.py)
  rift     plate-boundary samples with continental crust on both sides that are opening (rate > RIFT_OPEN_M_YR) and are not
           subduction zones (geology/diag/rift_opening_threshold.py)
  hotspot  the delivered plumes (tables/plumes.csv, mantle frame) at every snapshot of their life, on the plate above them
  lip      large igneous provinces of the delivered event list (type lip)
Each row: time, position then, plate, position today (rotated with that plate) and whether the rock can still be there
today (continental crust today, or ocean floor today at least as old as the volcano). Not decided here: individual
volcano positions and types (stratovolcano, shield ...) -- that is terrain work; Earth densities are given in the
Earth check for it. Input only through common/handoff.py. Numbers: PARAM_AUDIT.md 12.4. Evidence: E-1129-D04.
Usage: .venv/bin/python planet-history-sim/geology/volcanoes.py [delivery folder] -> results/geology/volcanoes_<name>/
"""
import csv, json, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import pygplates
from owg_paths import res
from handoff import Delivery, Missing

TESS_DEG = 0.5           # boundary sampling, as common/earth_standin.TESS_DEG (PARAM_AUDIT 12.1 / 12.4)
SIDE_KM = 100.0          # probe across a boundary, as earth_standin_events.SIDE_KM (PARAM_AUDIT 12.2)
VEL_DT_MYR = 1.0         # stage-rotation interval for velocities, as earth_standin.VEL_DT_MYR (PARAM_AUDIT 12.1)
ARC_KM = 213.0           # trench -> volcanic front, Earth median (GVP subduction volcanoes on the overriding plate; PARAM_AUDIT 12.4)
RIFT_OPEN_M_YR = 0.0     # any opening; Youden optimum on the model's ContinentalRift labels (PARAM_AUDIT 12.4)


def xyz(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def lonlat(x):
    x = np.asarray(x, float)
    return np.degrees(np.arctan2(x[..., 1], x[..., 0])), np.degrees(np.arcsin(np.clip(x[..., 2], -1, 1)))


def lookup(lon, lat, z, x):
    """Value of the regular lat-lon grid z[lat, lon] at the node nearest to each unit vector x."""
    plo, pla = lonlat(x)
    dlo, dla = lon[1] - lon[0], lat[1] - lat[0]
    j = np.rint(((plo - lon[0]) % 360.0) / dlo).astype(int) % len(lon)
    i = np.clip(np.rint((pla - lat[0]) / dla).astype(int), 0, len(lat) - 1)
    return z[i, j]


def plate_velocity(rot, t, pid, x, radius_m, t_oldest):
    """Velocity (m/yr) of plate pid at unit vectors x at time t (stage rotation t+dt -> t; backward at the oldest time)."""
    t_from = float(t) + VEL_DT_MYR if float(t) + VEL_DT_MYR <= t_oldest else float(t) - VEL_DT_MYR
    e = rot.get_rotation(float(t), int(pid), t_from)
    if e.represents_identity_rotation():
        return np.zeros_like(x)
    pole, ang = e.get_euler_pole_and_angle()
    return np.cross(np.array(pole.to_xyz()) * ang / ((t_from - float(t)) * 1e6), x) * radius_m


def trench_samples(d, t, rows=None):
    """Converging trench samples of the delivered subduction table at t: unit vectors, overriding / subducting plate,
    convergence rate (m/yr), represented trench length (m)."""
    rows = [r for r in (rows if rows is not None else d.table("subduction"))
            if float(r["time_ma"]) == float(t) and float(r["conv_rate_m_per_yr"]) > 0]
    f = lambda k, typ=float: np.array([typ(r[k]) for r in rows])
    return {"x": xyz(f("lon"), f("lat")).reshape(-1, 3), "over": f("overriding_plate_id", int), "sub": f("subducting_plate_id", int),
            "conv": f("conv_rate_m_per_yr"), "length_m": f("sample_length_m")}


def continental_boundary_samples(d, t, rot=None, topo=None):
    """Every plate-boundary sample at t with continental crust on both sides (SIDE_KM across, delivered crust_type grid):
    unit vectors, the two plates, opening rate (m/yr; negative = closing), length (m), boundary feature type."""
    rot = rot or pygplates.RotationModel(str(d.path("rotations")))
    topo = topo or [pygplates.FeatureCollection(str(f)) for f in d.path("topologies")]
    cont = [k for k, v in d.crust_type_codes.items() if v.startswith("大陆")]   # FORMAT 4: name first, explanation may follow
    clon, clat, ct = d.grid("crust_type", t)
    plon, plat, pid = d.grid("plate_id", t)
    R = d.radius_m
    rt, ss = [], []
    pygplates.resolve_topologies(topo, rot, rt, float(t), ss)
    X, L, A, B, F = [], [], [], [], []
    for s in ss:
        ftype = str(s.get_feature().get_feature_type())
        for sub in s.get_shared_sub_segments():
            p = np.array([q.to_xyz() for q in sub.get_resolved_geometry().to_tessellated(math.radians(TESS_DEG)).get_points()])
            if len(p) < 2:
                continue
            m = p[:-1] + p[1:]; m /= np.linalg.norm(m, axis=1, keepdims=True)
            tan = p[1:] - p[:-1]; tan -= np.einsum("ij,ij->i", tan, m)[:, None] * m
            ok = np.linalg.norm(tan, axis=1) > 0
            m, tan = m[ok], tan[ok] / np.linalg.norm(tan[ok], axis=1, keepdims=True)
            n = np.cross(m, tan)
            a = SIDE_KM * 1e3 / R
            ql, qr = math.cos(a) * m + math.sin(a) * n, math.cos(a) * m - math.sin(a) * n
            both = np.isin(lookup(clon, clat, ct, ql), cont) & np.isin(lookup(clon, clat, ct, qr), cont)
            pl, pr = lookup(plon, plat, pid, ql), lookup(plon, plat, pid, qr)
            keep = both & (pl != pr) & (pl >= 0) & (pr >= 0)
            ln = np.arccos(np.clip(np.einsum("ij,ij->i", p[:-1][ok], p[1:][ok]), -1, 1)) * R
            X.append(np.c_[m[keep], -n[keep]]); L.append(ln[keep]); A.append(pl[keep]); B.append(pr[keep]); F += [ftype] * int(keep.sum())
    X = np.concatenate(X) if X else np.zeros((0, 6)); L = np.concatenate(L) if L else np.zeros(0)
    A = np.concatenate(A) if A else np.zeros(0, int); B = np.concatenate(B) if B else np.zeros(0, int)
    op = np.zeros(len(X))
    t_oldest = float(d.manifest["time_start_ma"])
    for a_, b_ in {(int(a_), int(b_)) for a_, b_ in zip(A, B)}:
        k = (A == a_) & (B == b_)
        dv = plate_velocity(rot, t, b_, X[k, :3], R, t_oldest) - plate_velocity(rot, t, a_, X[k, :3], R, t_oldest)
        op[k] = np.einsum("ij,ij->i", dv, X[k, 3:])               # right plate moving away from the left one
    return {"x": X[:, :3], "plates": np.c_[np.minimum(A, B), np.maximum(A, B)], "opening": op, "length_m": L, "type": np.array(F)}


def rift_samples(d, t, threshold_m_yr, **kw):
    """Continental boundary samples opening faster than threshold_m_yr."""
    b = continental_boundary_samples(d, t, **kw)
    k = (b["opening"] > threshold_m_yr) & (b["type"] != "gpml:SubductionZone")
    return {key: v[k] for key, v in b.items()}


def offset(x, n, km, R):
    a = km * 1e3 / R
    return math.cos(a) * x + math.sin(a) * n


def arc_front(d, rows, plon, plat, pid):
    """Volcanic-front points of one snapshot's subduction rows (converging only), ARC_KM toward the overriding plate.
    The side is the one whose delivered plate_id is the overriding plate; samples where neither side is are dropped."""
    seg = defaultdict(list)
    for r in rows:
        if float(r["conv_rate_m_per_yr"]) > 0:
            seg[r["segment_id"]].append(r)
    out, dropped = [], 0
    for rs in seg.values():
        if len(rs) < 2:
            dropped += len(rs); continue
        x = xyz(np.array([float(r["lon"]) for r in rs]), np.array([float(r["lat"]) for r in rs]))
        tan = np.gradient(x, axis=0); tan -= np.einsum("ij,ij->i", tan, x)[:, None] * x
        good = np.linalg.norm(tan, axis=1) > 0
        n = np.zeros_like(x); n[good] = np.cross(x[good], tan[good] / np.linalg.norm(tan[good], axis=1, keepdims=True))
        ov = np.array([int(r["overriding_plate_id"]) for r in rs])
        a, b = offset(x, n, ARC_KM, d.radius_m), offset(x, -n, ARC_KM, d.radius_m)
        ia, ib = lookup(plon, plat, pid, a) == ov, lookup(plon, plat, pid, b) == ov
        for k, r in enumerate(rs):
            if not good[k] or ia[k] == ib[k]:
                dropped += 1; continue
            out.append((a[k] if ia[k] else b[k], ov[k], float(r["conv_rate_m_per_yr"]), float(r["sample_length_m"])))
    return out, dropped


def to_present(rot, t, pid, x):
    """Rotate points of plate pid from time t to today."""
    e = rot.get_rotation(0.0, int(pid), float(t))
    if e.represents_identity_rotation():
        return x
    pole, ang = e.get_euler_pole_and_angle()
    k = np.array(pole.to_xyz())
    return x * math.cos(ang) + np.cross(k, x) * math.sin(ang) + np.outer(x @ k, k) * (1 - math.cos(ang))


class Today:
    """Can rock formed at time t at present position x still be at the surface? continental crust today -> yes;
    ocean floor today at least t old -> yes; younger ocean floor -> no (the original floor has gone); no age -> unknown."""
    def __init__(self, d):
        self.ct = d.grid("crust_type", 0.0)
        self.cont = [k for k, v in d.crust_type_codes.items() if v.startswith("大陆")]
        self.age = d.grid("seafloor_age", 0.0) if d.has("seafloor_age", 0.0) else None

    def survives(self, t, x):
        c = np.isin(lookup(*self.ct, x), self.cont)
        out = np.where(c, "yes", "unknown").astype(object)
        if self.age is not None:
            a = lookup(*self.age, x)
            out[~c & np.isfinite(a) & (a >= t)] = "yes"
            out[~c & np.isfinite(a) & (a < t)] = "no"
        return out


HOTSPOT_COLS = ["plume_id", "time_ma", "lon", "lat", "plate_id", "lon_today", "lat_today", "survives_today", "crust_type"]


def hotspot_rows(d, rot, plumes, times, today):
    """Every plume at every snapshot of its life: the plate above it and where that spot of the plate is today."""
    rows = []
    for pl in plumes:
        x = xyz(float(pl["lon"]), float(pl["lat"]))[None]
        t_end = float(pl["t_end_ma"]) if pl["t_end_ma"] else 0.0
        for t in times:
            if not t_end <= t <= float(pl["t_start_ma"]):
                continue
            p = int(lookup(*d.grid("plate_id", t), x)[0])
            if p < 0:
                continue
            x0 = to_present(rot, t, p, x)
            rows.append([pl["plume_id"], t, *np.round(np.c_[lonlat(x)], 3)[0], p, *np.round(np.c_[lonlat(x0)], 3)[0],
                         today.survives(t, x0)[0], d.crust_type_codes.get(int(lookup(*d.grid("crust_type", t), x)[0]), "")])
    return rows


def write(path, cols, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols); w.writerows(rows)


def main():
    t0 = time.time()
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else res("tectonics") / "earth_standin"
    d = Delivery(folder)
    out = res("geology") / f"volcanoes_{folder.name}"
    out.mkdir(parents=True, exist_ok=True)
    rot = pygplates.RotationModel(str(d.path("rotations")))
    topo = [pygplates.FeatureCollection(str(f)) for f in d.path("topologies")]
    today = Today(d)
    times = sorted(d.snapshot_times)
    summary = {"delivery": folder.name, "arc_km": ARC_KM, "rift_open_m_per_yr": RIFT_OPEN_M_YR, "missing": {}}
    ll = lambda x: np.round(np.c_[lonlat(x)], 3)

    # arcs
    by_t = defaultdict(list)
    for r in d.table("subduction"):
        by_t[float(r["time_ma"])].append(r)
    rows, dropped, n_all = [], 0, 0
    for t in times:
        plon, plat, pid = d.grid("plate_id", t)
        pts, dr = arc_front(d, by_t.get(t, []), plon, plat, pid)
        dropped += dr; n_all += len(pts) + dr
        if not pts:
            continue
        x = np.array([p[0] for p in pts]); ov = np.array([p[1] for p in pts])
        x0 = np.zeros_like(x)
        for p in set(ov.tolist()):
            x0[ov == p] = to_present(rot, t, p, x[ov == p])
        sv = today.survives(t, x0)
        for k, p in enumerate(pts):
            rows.append([t, *ll(x[k])[0], p[1], *ll(x0[k])[0], sv[k], round(p[2], 5), round(p[3], 1)])
    write(out / "arc.csv", ["time_ma", "lon", "lat", "plate_id", "lon_today", "lat_today", "survives_today",
                            "conv_rate_m_per_yr", "sample_length_m"], rows)
    summary["arc"] = {"rows": len(rows), "trench_samples_dropped_no_overriding_side": dropped, "trench_samples": n_all}
    print(f"arc {len(rows)} rows, dropped {dropped}/{n_all}  {time.time() - t0:.0f} s", flush=True)

    # continental rifts
    rows = []
    for t in times:
        b = rift_samples(d, t, RIFT_OPEN_M_YR, rot=rot, topo=topo)
        x0 = np.zeros_like(b["x"])
        for a_ in set(b["plates"][:, 0].tolist()):           # rock on the rift flanks: carried with the lower-numbered plate
            k = b["plates"][:, 0] == a_
            x0[k] = to_present(rot, t, a_, b["x"][k])
        sv = today.survives(t, x0)
        for k in range(len(b["x"])):
            rows.append([t, *ll(b["x"][k])[0], f"{b['plates'][k, 0]};{b['plates'][k, 1]}", *ll(x0[k])[0], sv[k],
                         round(float(b["opening"][k]), 5), round(float(b["length_m"][k]), 1), b["type"][k]])
    write(out / "rift.csv", ["time_ma", "lon", "lat", "plate_ids", "lon_today", "lat_today", "survives_today",
                             "opening_m_per_yr", "sample_length_m", "boundary_type"], rows)
    summary["rift"] = {"rows": len(rows), "today_position_plate": "the lower-numbered of the two plates (one flank)"}
    print(f"rift {len(rows)} rows  {time.time() - t0:.0f} s", flush=True)

    # hotspots
    try:
        plumes = d.table("plumes")
        rows = hotspot_rows(d, rot, plumes, times, today)
        write(out / "hotspot.csv", HOTSPOT_COLS, rows)
        summary["hotspot"] = {"rows": len(rows), "plumes": len(plumes)}
    except Missing as e:
        summary["missing"]["hotspot"] = str(e)
    # large igneous provinces
    lips = [e for e in d.table("events") if e["type"] == "lip"]
    if lips:
        write(out / "lip.csv", list(lips[0].keys()), [list(e.values()) for e in lips])
    else:
        summary["missing"]["lip"] = "no event of type lip in the delivered event list (" + d.item("events").get("note", "") + ")"
    summary["seconds"] = round(time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
