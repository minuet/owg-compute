"""Conjugate margins (RULES.md A18 "conjugate margins fit back together"; the evidence Wegener used): pairs of today's
coasts that were the two sides of one continental rift and drifted apart (South America and Africa on Earth).
Finding them from coast shapes alone does not work on Earth (fit_earth_check.py), so they come from the plate history.

Rewritten 2026-11-29 for the hand-off format (E-1129-D09); the force-model version used particle records and closed the
two sides with a best-fit rotation. Here, for every rift event of the delivery (events table, plate pair a;b, start and
end): all rift samples of that pair during the event (geology volcano list rift.csv, every snapshot) are carried to today
once with plate a and once with plate b (the delivery's rotations). The two sets are the two margins. They close exactly
by construction (same samples, rigid plates), so the old misfit test is not needed. For each pair reported:
  side lengths today (km, farthest-point span), gap between the sides today (km, nearest points), the landmass each side
  is on (terrain of topography/terrain.py, nearest piece, share of land), intact = share of side samples with no collision
  record younger than the end of the rift (geology lithology record), and the share of side samples on continental crust
  today (information only: the samples sit on the continent-ocean boundary, where a 0.5-degree lookup lands on either
  side, so it cannot tell a consumed margin from a surviving one).
A pair has drifted apart when the rift has ended (the boundary stopped being continental on both sides, i.e. it became an
ocean or stopped) and its two sides are on different landmasses today. A18 counts as met when at least one pair has. No length, gap or intact
thresholds: the force-model version used 1000 km, 500 km and 70 % without a derivation (PARAM_AUDIT 12.7); the numbers are
listed for the user to judge with the preview.

Usage: .venv/bin/python planet-history-sim/requirements_check/conjugate_check.py [terrain name]   (default earth_standin; needs
topography/volcanoes.py and landform/lithology.py on the same delivery; writes conjugates.json into the terrain folder)
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import netCDF4
import pygplates
import look_check as L
import terrain_io as TIO
from handoff import Delivery
from owg_paths import res
from sphere import xyz, lonlat, lookup


def to_present(rot, t, pid, x):
    """Unit vectors x at time t on plate pid -> today's position."""
    e = rot.get_rotation(float(t), int(pid)).get_inverse()
    return np.array([(e * pygplates.PointOnSphere(*p)).to_xyz() for p in x])


def span_km(p, R):
    a = p[np.argmax(np.linalg.norm(p - p[0], axis=1))]
    b = p[np.argmax(np.linalg.norm(p - a, axis=1))]
    return float(2 * np.arcsin(min(np.linalg.norm(a - b) / 2, 1)) * R)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "earth_standin"
    T = TIO.load(name)
    R = T["radius_km"]
    d = Delivery(res("tectonics") / T["name"])
    rot = pygplates.RotationModel(str(d.path("rotations")))
    # landmasses today on the look_check raster; every point goes to the nearest piece (margins can be under the shelf)
    L.R = R; L.CELL = (np.pi * R / L.H) ** 2 * np.cos(L.LA)
    land = TIO.on_cells(T, np.degrees(L.LAT), np.degrees(L.LON)) > 0
    ar, lab, ids = L.pieces(land)
    share = dict(zip(ids.tolist(), (ar / ar.sum()).tolist()))
    near = lab[tuple(ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True))]
    piece = lambda x: near[np.clip(((90 - lonlat(x)[1]) * 4).astype(int), 0, L.H - 1), ((lonlat(x)[0] + 180) * 4).astype(int) % L.W]
    # survival (as topography/volcanoes.Today.survives) and collision record today
    cont = [k for k, v in d.crust_type_codes.items() if v.startswith("大陆")]
    ct = d.grid("crust_type", 0.0)
    lit = netCDF4.Dataset(res("landform") / f"lithology_{T['name']}/record.nc")
    coll = (np.asarray(lit["lon"][:]), np.asarray(lit["lat"][:]), np.ma.filled(lit["collision_youngest_ma"][:], np.nan))
    rows = defaultdict(list)
    for r in csv.DictReader(open(res("topography") / f"volcanoes_{T['name']}/rift.csv")):
        rows[frozenset(r["plate_ids"].split(";"))].append((float(r["time_ma"]), float(r["lon"]), float(r["lat"])))
    out = []
    for e in csv.DictReader(open(d.path("events"))):
        if e["type"] != "rift":
            continue
        a, b = e["plate_ids"].split(";")
        t0, t1 = float(e["t_start_ma"]), float(e["t_end_ma"]) if e["t_end_ma"] else 0.0
        s = [r for r in rows[frozenset((a, b))] if t1 <= r[0] <= t0]
        if len(s) < 2:
            continue
        side = {}
        for pid in (a, b):
            x0 = np.vstack([to_present(rot, t, pid, xyz(np.array([q[1] for q in s if q[0] == t]), np.array([q[2] for q in s if q[0] == t])))
                            for t in sorted({q[0] for q in s})])
            cy = lookup(*coll, x0)
            pc = piece(x0)
            main_piece = int(np.bincount(pc).argmax())
            side[pid] = {"x": x0, "on_continental_crust": round(float(np.isin(lookup(*ct, x0), cont).mean()), 2),
                         "piece": main_piece, "land_share": round(share.get(main_piece, 0.0), 3),
                         "intact": round(float((~(cy < t1)).mean()), 2), "length_km": round(span_km(x0, R))}
        A, B = side[a], side[b]
        gap = float(2 * np.arcsin(min(cKDTree(A["x"]).query(B["x"])[0].min() / 2, 1)) * R)
        apart = bool(e["t_end_ma"]) and bool(A["piece"] and B["piece"] and A["piece"] != B["piece"])
        out.append({"event_id": e["event_id"], "plates": f"{a};{b}", "rift_start_ma": t0, "rift_end_ma": t1, "samples": len(s),
                    "gap_km": round(gap), "drifted_apart": apart,
                    **{f"{k}_{n}": v[k] for n, v in (("A", A), ("B", B)) for k in ("length_km", "land_share", "intact", "on_continental_crust")}})
    out.sort(key=lambda r: (not r["drifted_apart"], -min(r["length_km_A"], r["length_km_B"])))
    res_ = {"terrain": name, "pairs_apart": sum(r["drifted_apart"] for r in out), "A18_met": any(r["drifted_apart"] for r in out),
            "pairs": out}
    (T["dir"] / "conjugates.json").write_text(json.dumps(res_, ensure_ascii=False, indent=1))
    print(f"{name}: rift events {len(out)}, drifted apart {res_['pairs_apart']}")
    for r in out[:15]:
        print(" ", json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
