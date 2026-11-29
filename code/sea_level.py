"""Long-term (tectonic) sea level from ocean-basin volume (LANDFORM_INPUTS L6, PLATE_PLAN layer 5; HANDOFF_DOWNSTREAM step 3).
Method (Pitman 1978; the same idea as Müller et al. 2008, Science 319:1357): younger ocean floor is shallower, so the
basins hold less water and sea level rises. At every time with a seafloor-age grid:
    mean ocean depth d(t) = area-weighted mean of depth(age) over the cells that have an age
    sea-level change   S(t) = (d(0) - d(t)) * (rho_m - rho_w) / rho_m
The factor is the isostatic response: the extra water column pushes the ocean floor down by rho_w / rho_m of its height.
depth(age): GDH1 (Stein & Stein 1992) and, as the textbook alternative, Parsons & Sclater 1977; both are reported so the
result shows how much the choice matters. Not included: change of ocean area, sediments, large igneous provinces,
dynamic topography (Müller 2008 includes sediments and LIPs).
Input only through common/handoff.py, so the same code runs on the Earth stand-in and on the planet's delivery.
Numbers: PARAM_AUDIT.md 12.3. Earth check (E-1129-D03): S(80 Ma) within Müller 2008's 85-270 m (best estimate 170 m).

Usage: .venv/bin/python planet-history-sim/geology/sea_level.py [delivery folder]   (default: results/tectonics/earth_standin)
       -> results/geology/sea_level_<delivery name>.json
"""
import json, sys
from pathlib import Path
import numpy as np
from owg_paths import res
from handoff import Delivery

RHO_M = 3300.0           # mantle density, kg/m3 (Turcotte & Schubert; as PARAM_AUDIT 11.12 Buck table 2)
RHO_W = 1030.0           # sea water density, kg/m3 (textbook)
MULLER2008_80MA = (85.0, 170.0, 270.0)   # m above present at ~80 Ma: low, best, high (Müller et al. 2008 abstract)


def gdh1(age):
    """Ocean depth (m) from age (Myr), Stein & Stein 1992 GDH1 (as tectonics/ocean_depth_check.gdh1)."""
    a = np.asarray(age, float)
    return np.where(a < 20, 2600 + 365 * np.sqrt(np.maximum(a, 0)), 5651 - 2473 * np.exp(-0.0278 * a))


def parsons_sclater(age):
    """Ocean depth (m) from age (Myr), Parsons & Sclater 1977 (as tectonics/ocean_depth_check.parsons_sclater)."""
    a = np.asarray(age, float)
    return np.where(a < 70, 2500 + 350 * np.sqrt(np.maximum(a, 0)), 6400 - 3200 * np.exp(-a / 62.8))


RELATIONS = {"GDH1": gdh1, "Parsons-Sclater": parsons_sclater}


def mean_depth(lat, age, relation):
    w = np.cos(np.radians(lat))[:, None] * np.ones((1, age.shape[1]))
    ok = np.isfinite(age)
    return float((w[ok] * relation(age[ok])).sum() / w[ok].sum()), float(w[ok].sum() / w.sum())


def sea_level_curve(d):
    """{relation: [(t, sea-level change m, mean depth m, aged share of surface)]} for every delivered seafloor-age time."""
    times = sorted(d.times("seafloor_age"))
    if 0.0 not in times:
        raise SystemExit("seafloor_age at 0 Ma is missing: the curve is relative to the present")
    out = {}
    for name, rel in RELATIONS.items():
        rows = []
        for t in times:
            _, lat, age = d.grid("seafloor_age", t)
            rows.append([t, *mean_depth(lat, age, rel)])
        d0 = rows[0][1]
        out[name] = [{"t_ma": t, "sea_level_m": round((d0 - dm) * (RHO_M - RHO_W) / RHO_M, 1), "mean_depth_m": round(dm, 1),
                      "aged_share_of_surface": round(sh, 4)} for t, dm, sh in rows]
    return out


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else res("tectonics") / "earth_standin"
    d = Delivery(folder)
    curve = sea_level_curve(d)
    out = {"delivery": str(folder.name), "method": "Pitman 1978 ocean-basin volume, isostatic factor (rho_m-rho_w)/rho_m",
           "rho_m": RHO_M, "rho_w": RHO_W, "curves": curve}
    if d.manifest["name"] == "earth_standin":
        lo, best, hi = MULLER2008_80MA
        chk = {}
        for name, rows in curve.items():
            s80 = next((r["sea_level_m"] for r in rows if r["t_ma"] == 80.0), None)
            peak = max(rows, key=lambda r: r["sea_level_m"])
            chk[name] = {"sea_level_80ma_m": s80, "pass": s80 is not None and lo <= s80 <= hi,
                         "peak_m": peak["sea_level_m"], "peak_t_ma": peak["t_ma"]}
        out["earth_check"] = {"reference": "Müller et al. 2008 Science 319:1357: ~80 Ma, 170 m (85-270 m)", "result": chk}
    p = res("geology") / f"sea_level_{folder.name}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for name, rows in curve.items():
        print(name, " ".join(f"{r['t_ma']:.0f}:{r['sea_level_m']:.0f}" for r in rows))
    if "earth_check" in out:
        print(json.dumps(out["earth_check"]["result"], ensure_ascii=False))
    print("->", p)


if __name__ == "__main__":
    main()
