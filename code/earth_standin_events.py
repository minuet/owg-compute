"""Event list of the Earth stand-in (common/FORMAT.md 5.3; HANDOFF_DOWNSTREAM.md step 1, second half).
Events are read off the Müller et al. 2022 topologies at the stand-in snapshots (every SNAP_MYR) and written to
results/tectonics/earth_standin/tables/events.csv; the manifest entry is updated. Numbers: PARAM_AUDIT.md 12.2.

Event types (all from the model's own geometry, the same definitions at every age):
  subduction_init  new trench: the definition of the archived checks (E-1107-03, E-1114-07, tectonics/diag/szi_age_polarity.py):
                   converging trench samples farther than NEW_PT_KM from the previous snapshot's trench carried with the
                   overriding plate; a plate pair's new samples with median distance > NEW_EVENT_KM make one event.
                   Instantaneous: t_end_ma = t_start_ma = first snapshot with the new trench.
  rift             continental divergence: boundary samples with continental crust on both sides (SIDE_KM across) opening
                   faster than RIFT_OPEN_M_YR and not a subduction-zone line (as topography/volcanoes.rift_samples, E-1129-D04);
                   one event per plate pair and run of consecutive snapshots. It ends when the sides
                   are no longer both continental (normally breakup: ocean floor between them) or opening stops.
  collision        continental convergence: as rift, closing faster than CONV_M_YR.
  plate_birth / plate_death   a plate ID first / last present in the stand-in plate_id grids.
Usage: .venv/bin/python planet-history-sim/common/earth_standin_events.py   (after earth_standin.py; a few minutes)
"""
import csv, json, math, time
from collections import defaultdict
import numpy as np
import pygplates
from scipy.spatial import cKDTree
from owg_paths import res
from handoff import Delivery
import earth_standin as S

SIDE_KM = 100.0          # probe across a boundary, as earth_mantle_flow_check.SIDE_KM (PARAM_AUDIT 12.2)
CONV_M_YR = 0.005        # 0.5 cm/yr closing threshold, Earth-derived (PARAM_AUDIT 11.6 CONVERGING_CM_YR)
RIFT_OPEN_M_YR = 0.0     # continental rift opening threshold, Earth-derived on continental boundaries (PARAM_AUDIT 12.4)
NEW_PT_KM = 130.0        # new-trench definition of E-1107-03 (PARAM_AUDIT 11.16)
NEW_EVENT_KM = 500.0     # idem
R_KM = S.R_EARTH_M / 1e3
COLS = ["event_id", "type", "t_start_ma", "t_end_ma", "plate_ids", "lon", "lat", "opening_m", "convergence_m",
        "thickening_m", "length_m", "parent_event_id", "decided_by"]


def offset(x, n, km):
    a = km / R_KM
    return math.cos(a) * x + math.sin(a) * n


def lonlat(v):
    v = v / np.linalg.norm(v)
    return round(math.degrees(math.atan2(v[1], v[0])), 3), round(math.degrees(math.asin(max(-1.0, min(1.0, v[2])))), 3)


def boundary_samples(rot, topo, conts, t):
    """Every plate-boundary sample at t with both sides continental: (x, length_m, plate_a, plate_b, opening rate m/yr, feature type)."""
    rt, ss = [], []
    pygplates.resolve_topologies(topo, rot, rt, float(t), ss)
    part = pygplates.PlatePartitioner(topo, rot, float(t))
    cpart = pygplates.PlatePartitioner(conts, rot, float(t))
    out = []
    for s in ss:
        ftype = str(s.get_feature().get_feature_type())
        for sub in s.get_shared_sub_segments():
            pts = np.array([q.to_xyz() for q in sub.get_resolved_geometry().to_tessellated(math.radians(S.TESS_DEG)).get_points()])
            for a, b in zip(pts[:-1], pts[1:]):
                x = a + b; x /= np.linalg.norm(x)
                tan = b - a; tan -= (tan @ x) * x
                if np.linalg.norm(tan) == 0:
                    continue
                n = np.cross(x, tan / np.linalg.norm(tan))           # left of the line
                ql, qr = offset(x, n, SIDE_KM), offset(x, -n, SIDE_KM)
                if cpart.partition_point(pygplates.PointOnSphere(*ql)) is None or cpart.partition_point(pygplates.PointOnSphere(*qr)) is None:
                    continue
                fl, fr = part.partition_point(pygplates.PointOnSphere(*ql)), part.partition_point(pygplates.PointOnSphere(*qr))
                if fl is None or fr is None:
                    continue
                pl, pr = fl.get_feature().get_reconstruction_plate_id(), fr.get_feature().get_reconstruction_plate_id()
                if pl == pr:
                    continue
                dv = S.plate_velocity(rot, t, pr, x[None])[0] - S.plate_velocity(rot, t, pl, x[None])[0]
                opening = float(dv @ -n)                               # right plate moving away from the left one
                out.append((x, math.acos(np.clip(a @ b, -1, 1)) * S.R_EARTH_M, min(pl, pr), max(pl, pr), opening, ftype))
    return out


def episodes(per_t, times, kind):
    """per_t[t][(a, b)] = list of (x, len, rate); runs of consecutive snapshots per plate pair -> event dicts."""
    ev = []
    pairs = {p for t in times for p in per_t[t]}
    for p in pairs:
        run = []
        for t in times + [None]:                                       # times run old -> young
            if t is not None and p in per_t[t]:
                run.append(t); continue
            if run:
                s = per_t[run[0]][p]
                x0 = sum(l * x for x, l, r in s)
                amount, length = 0.0, 0.0
                for tt in run:
                    ss = per_t[tt][p]; L = sum(l for _, l, _ in ss)
                    amount += abs(sum(l * r for _, l, r in ss) / L) * S.SNAP_MYR * 1e6   # mean rate x one snapshot interval
                    length = max(length, L)
                lon, lat = lonlat(x0)
                ev.append({"type": kind, "t_start_ma": run[0], "t_end_ma": "" if run[-1] == 0 else run[-1],
                           "plate_ids": f"{p[0]};{p[1]}", "lon": lon, "lat": lat,
                           "opening_m": round(amount) if kind == "rift" else "", "convergence_m": round(amount) if kind == "collision" else "",
                           "length_m": round(length)})
                run = []
    return ev


def main():
    t0 = time.time()
    d = Delivery(res("tectonics") / "earth_standin")
    times = sorted(d.snapshot_times, reverse=True)                     # old -> young
    rot = pygplates.RotationModel(str(d.path("rotations")))
    topo = [pygplates.FeatureCollection(str(f)) for f in d.path("topologies")]
    conts = pygplates.FeatureCollection(str(d.path("continents")))
    events = []

    # 1. plate births and deaths from the plate_id grids
    seen = {}
    for t in times:
        for p in np.unique(d.grid("plate_id", t)[2]):
            if p >= 0:
                seen.setdefault(int(p), []).append(t)
    for p, ts in seen.items():
        if ts[0] < times[0]:
            events.append({"type": "plate_birth", "t_start_ma": ts[0], "t_end_ma": ts[0], "plate_ids": str(p)})
        if ts[-1] > 0:
            events.append({"type": "plate_death", "t_start_ma": ts[-1], "t_end_ma": ts[-1], "plate_ids": str(p)})

    # 2. new trenches from the delivered subduction table (converging samples only, as E-1107-03)
    by_t = defaultdict(list)
    for r in d.table("subduction"):
        if float(r["conv_rate_m_per_yr"]) > 0:
            lo, la = math.radians(float(r["lon"])), math.radians(float(r["lat"]))
            by_t[float(r["time_ma"])].append((math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la),
                                              int(r["subducting_plate_id"]), int(r["overriding_plate_id"]), float(r["sample_length_m"])))
    for prev_t, t in zip(times[:-1], times[1:]):
        prev, cur = np.array(by_t[prev_t]), np.array(by_t[t])
        if not len(prev) or not len(cur):
            continue
        moved = np.array([(rot.get_rotation(t, int(o), prev_t) * pygplates.PointOnSphere(*x)).to_xyz() for x, o in zip(prev[:, :3], prev[:, 4])])
        dist = 2 * np.arcsin(np.clip(cKDTree(moved).query(cur[:, :3])[0] / 2, 0, 1)) * R_KM
        pk = cur[:, 3:5].astype(int)
        for pq in {tuple(r) for r in pk[dist > NEW_PT_KM]}:
            m = (dist > NEW_PT_KM) & (pk == pq).all(axis=1)
            if np.median(dist[m]) > NEW_EVENT_KM:
                lon, lat = lonlat(cur[m, :3].sum(0))
                events.append({"type": "subduction_init", "t_start_ma": t, "t_end_ma": t, "plate_ids": f"{pq[0]};{pq[1]}",
                               "lon": lon, "lat": lat, "length_m": round(float(cur[m, 5].sum()))})
    print(f"plates and trenches {time.time() - t0:.0f} s", flush=True)

    # 3. continental rifts and collisions
    rift, coll = {t: defaultdict(list) for t in times}, {t: defaultdict(list) for t in times}
    for t in times:
        for x, L, a, b, op, ftype in boundary_samples(rot, topo, conts, t):
            if op > RIFT_OPEN_M_YR and ftype != "gpml:SubductionZone":
                rift[t][(a, b)].append((x, L, op))
            elif op < -CONV_M_YR:
                coll[t][(a, b)].append((x, L, op))
        if t % 100 == 0:
            print(f"boundaries {t:.0f} Ma  {time.time() - t0:.0f} s", flush=True)
    events += episodes(rift, times, "rift") + episodes(coll, times, "collision")

    events.sort(key=lambda e: (-float(e["t_start_ma"]), e["type"], e["plate_ids"]))
    out = d.root / "tables/events.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        for k, e in enumerate(events):
            w.writerow({**{c: "" for c in COLS}, **e, "event_id": f"E{k + 1:05d}",
                        "decided_by": "Müller 2022 拓扑（地球重建），common/earth_standin_events.py"})
    man = json.loads((d.root / "manifest.json").read_text())
    man["items"]["events"] = {"status": "有", "files": "tables/events.csv", "times_ma": f"{times[0]:.0f}~0",
                              "source": "common/earth_standin_events.py（定义见程序开头；E-1129-D02）",
                              "note": "类型：subduction_init、rift、collision、plate_birth、plate_death；大火成岩省、俯冲结束替身缺；"
                                      "events.geojson 未做；length_m 为本替身加的列（事件期间最长的边界长度）；"
                                      "opening_m/convergence_m 按每个快照的平均速率乘快照间隔累加"}
    (d.root / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    from collections import Counter
    print(Counter(e["type"] for e in events), f"done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
