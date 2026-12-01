"""Checks and verdicts of tectonics/aspect_arcay.py (PARAM_AUDIT 11.21).
  check                     - the rheology formulas against Arcay's own numbers: the bottom viscosity 3.94e20 Pa s of
                              Table S1 and the brittle-ductile transition (BDT) temperatures of supplement Fig. S2
                              (half-space geotherms here; the temperature at the BDT depends on the rheology only)
  profiles DEPTH_AVG OUT    - plate geotherms from the cooling run (horizontal means every 0.5 Myr) into OUT (json),
                              with the depths of 600 C (Fig. S2 BDT) and 1250 C (Table 1 zTT) compared to Arcay's
  verdict DIR               - polarity: a plate subducts once some of its crust (field > 0.5) lies below zTT + one
                              crustal thickness (55 km for the N2 runs) on the point grid around the fault; YOUNG, OLD,
                              BOTH (same output), UNDECIDED; with the mean resulting force Fres (Table S2 compares)
Usage: python arcay_eval.py check | profiles FILE OUT | verdict DIR"""
import glob, json, math, os, sys
import numpy as np
from scipy.special import erf

for _p in ("..", "code"):         # tectonics/ locally; code/ next to it on the compute repo (cloud/github/chain.py)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), _p))
import aspect_arcay as ac

FIG_S2 = {2: (6.8, 622), 5: (10.5, 613), 10: (14.5, 606), 20: (19.9, 586)}   # age Myr: (BDT km, T C), Arcay supplement Fig. S2
ZTT_TABLE = {(2, 5): 35.6, (5, 10): 46.7}                                     # Arcay Table 1 / S2, km


def tau(z_km, T, e):
    """Arcay's tau (their convention) at strain-rate invariant e: min of yield and creep, crust above HC"""
    z = np.asarray(z_km) * 1e3
    crust = z < ac.HC_KM * 1e3
    E = np.where(crust, ac.E_C, ac.E_M); gam = np.where(crust, ac.GAM_C, ac.GAM_M)
    ty = ac.C0 + gam * ac.RHO * ac.G * z
    td = ac.B0 ** (-1 / ac.N_CR) * np.exp((E + ac.VA * ac.RHO * ac.G * z) / (ac.N_CR * ac.R_GAS * T)) * e ** (1 / ac.N_CR)
    return np.minimum(ty, td)


def check():
    nu = ac.B0 ** (-1 / ac.N_CR) * math.exp((ac.E_M + ac.VA * ac.RHO * ac.G * ac.H_KM * 1e3) / (ac.N_CR * ac.R_GAS * ac.T_B)) \
        * ac.EDOT_REF ** (1 / ac.N_CR - 1)
    print(f"bottom viscosity at 1e-14 /s: {nu:.4g} Pa s (Table S1: 3.94e20)")
    z = np.arange(0.05, 60, 0.05)
    for age, (zb, tb) in FIG_S2.items():
        T = ac.T_S + (ac.adiabat(z) - ac.T_S) * erf(z * 1e3 / (2 * math.sqrt(ac.KAPPA * age * ac.MYR)))
        s = tau(z, T, ac.EDOT_REF); i = int(np.argmax(s))
        print(f"{age:>3} Myr half-space: BDT {z[i]:.1f} km at {T[i] - 273.15:.0f} C, peak {s[i] / 1e6:.0f} MPa "
              f"(Fig. S2: {zb} km, {tb} C)")


def profiles(path, out):
    a = np.loadtxt(path, comments="#")
    times = np.unique(a[:, 0])
    depth = np.unique(a[a[:, 0] == times[0], 1]) / 1e3
    T = [a[a[:, 0] == t][np.argsort(a[a[:, 0] == t][:, 1]), 2].tolist() for t in times]
    prof = {"times_myr": (times / 1e6).tolist(), "depth_km": depth.tolist(), "T": T, "source": os.path.basename(path)}
    json.dump(prof, open(out, "w"))
    rows = {}
    for age in sorted({a for pair in ZTT_TABLE for a in pair} | set(FIG_S2)):
        if age > prof["times_myr"][-1]:
            continue
        z, t = ac.column(prof, age)
        rows[age] = (ac.iso_depth(z, t, 873.15), ac.iso_depth(z, t, 1523.15))
        ref = FIG_S2.get(age, (None,))[0]
        print(f"{age:>3} Myr: 600 C at {rows[age][0]:.1f} km (Fig. S2 BDT {ref} km), 1250 C at {rows[age][1]:.1f} km")
    for (y, o), ztt in ZTT_TABLE.items():
        if y in rows and o in rows:
            print(f"zTT {y}/{o} Myr: {(rows[y][1] + rows[o][1]) / 2:.1f} km (Table 1: {ztt} km)")


def verdict(d):
    run = json.load(open(glob.glob(f"{d}/*_run.json")[0]))
    d_sub = run["inputs"]["zTT_km"] + ac.HC_KM
    pv = glob.glob(f"{d}/*point_values.txt")
    out = {"d_sub_km": round(d_sub, 1), "verdict": "UNDECIDED", "at_myr": None, "times_myr": [], "max_depth_young_km": [],
           "max_depth_old_km": []}
    if pv:
        head = [l for l in open(pv[0]) if l.startswith("#")][0]
        names = head[1:].replace("<", " ").replace(">", " ").split()
        v = {n: c for n, c in zip(names, np.loadtxt(pv[0], comments="#", ndmin=2).T)}
        depth = ac.H_KM - v["evaluation_point_y"] / 1e3
        for t in np.unique(v["time"]):
            k = v["time"] == t
            dy, do = depth[k][v["crust_y"][k] > 0.5], depth[k][v["crust_o"][k] > 0.5]
            out["times_myr"].append(round(t / 1e6, 3))
            out["max_depth_young_km"].append(round(float(dy.max()), 1) if dy.size else None)
            out["max_depth_old_km"].append(round(float(do.max()), 1) if do.size else None)
        for t, y, o in zip(out["times_myr"], out["max_depth_young_km"], out["max_depth_old_km"]):
            sy, so = (y or 0) >= d_sub, (o or 0) >= d_sub
            if sy or so:
                out["verdict"], out["at_myr"] = ("BOTH" if sy and so else "YOUNG" if sy else "OLD"), t
                break
    st = glob.glob(f"{d}/*statistics")
    if st:
        cols = [l.split(":", 1)[1].strip() for l in open(st[0]) if l.startswith("#") and ":" in l]
        a = np.loadtxt(st[0], comments="#", ndmin=2)
        t = a[:, cols.index("Time (years)")]
        for j, c in enumerate(cols):
            if c.startswith("Fres") and j < a.shape[1] and len(t) > 1:
                k = np.isfinite(a[:, j]); w = np.gradient(t)[k]          # time-weighted, as Arcay's mean over the run
                out[c.replace(" (N/m)", "") + " mean TN/m"] = round(float((a[k, j] * w).sum() / w.sum()) / 1e12, 2) if k.any() else None
    return out


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "profiles":
        profiles(sys.argv[2], sys.argv[3])
    else:
        print(json.dumps(verdict(sys.argv[2]), indent=1))
