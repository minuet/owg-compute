"""GitHub Actions: ASPECT v3.0.0 reproduction of Arcay, Abecassis & Lallemand 2023 (EPSL 618:118272; supplement and
Arcay et al. 2020, Solid Earth 11:37, for the rheology), the induced subduction initiation at an oceanic transform fault
whose polarity flips with the depth of the fault gouge: their N2d (5 vs 10 Myr, gouge 12.3 km) has the old plate
subducting, N2g (gouge 17.2 km) the young plate (PLATE_PLAN section 6 step 3, after E-1201-07 and E-1201-09).
Two modes (ARC_MODE):
  cool - Arcay's preliminary cooling run: closed box, free slip on all sides, the adiabat extended to the surface at
         the start, the same rheology and heat sources; its horizontally averaged temperature every 0.5 Myr gives the
         plate geotherms (tectonics/diag/arcay_eval.py profiles writes results/tectonics/arcay_cool_k<K>.json);
  si   - the subduction initiation run: box 2220 x 555 km, young plate left, old right, a 10 km wide linear thermal
         transition and a vertical gouge of crust 8.325 km wide down to ARC_ZWZ at x = 1110 km; the young plate pushed
         at +0.5 cm/yr from the surface to 15 km over x 0..555 km, the old plate at -0.5 cm/yr along the right side
         down to its 1200 C isotherm; the sides otherwise open (initial lithostatic pressure), top and bottom free slip.
Rheology and the resulting force Fres: ASPECT plugin tectonics/aspect_arcay_plugin.cc. ARC_K is the convention factor
k of PARAM_AUDIT 11.21 (ASPECT tau_II = k * Arcay's tau): 0.5 or 1, both are run, the reproduction decides.
Env: ARC_MODE, ARC_K, ARC_AY, ARC_AO, ARC_ZWZ (km), ARC_NP, ASPECT_END_MYR, ASPECT_WALL_H, ASPECT_SMOKE,
ASPECT_INPUTS_ONLY, ASPECT_RESTART, ASPECT_BUILD (all/only/skip, as tectonics/aspect_si2d.py).
Output: results/<tag>_{run.json,out.txt,statistics,point_values.txt,depth_average.txt,log.txt,restart.zip,viz.zip}
All numbers: PARAM_AUDIT 11.21."""
import glob, json, math, os, re, shutil, signal, subprocess, sys, threading, time, zipfile
import numpy as np

# Arcay 2023 Table S1 and section 2 (PARAM_AUDIT 11.21)
X_KM, H_KM = 2220.0, 555.0
T_B, T_S, G_AD = 1888.0, 273.0, 0.445            # K, K, K/km
T_POT = T_B - G_AD * H_KM                         # 1641.0 K: the adiabat extended to the surface
TPOT_C = os.environ.get("ARC_TPOT_C")             # earth setup: mantle potential temperature, C (PARAM_AUDIT 11.21)
if TPOT_C:
    T_POT = float(TPOT_C) + 273.15; T_B = T_POT + G_AD * H_KM
T0 = os.environ.get("ARC_T0", "cool")             # initial plates: 'cool' (Arcay's cooling run), 'halfspace' (earth fit),
                                                  # 'fz' (halfspace plates cooled side by side since the ridge, PARAM_AUDIT 11.21),
                                                  # 'file' (results/<ARC_T0_FILE>: a spin-up's end state, tectonics/arcay_t_from_viz.py, E-1205-14)
T0_FILE = os.environ.get("ARC_T0_FILE", "")
SIDE_T = os.environ.get("ARC_SIDE_T") == "1"   # si: left/right walls held at the plates' columns (inflow needs a temperature,
                                                # E-1205-17, PARAM_AUDIT 11.21); off = Arcay's insulated sides
LWALL = os.environ.get("ARC_LWALL") == "1"     # si: left wall x-velocity held at the push speed from the surface to the young
                                                # plate's 1200 C isotherm (as the old plate's right side) and 0 below (closed,
                                                # free vertical slip): no unlimited side inflow (E-1205-18/19, PARAM_AUDIT 11.21)
RWALL = os.environ.get("ARC_RWALL") == "1"     # si (needs ARC_LWALL): right wall below the old plate's 1200 C isotherm no longer open;
                                                # it lets out exactly what both walls push in, spread evenly over its depth (free
                                                # vertical slip): the open side was the only outlet and the old crust sank along it to
                                                # 400 km (E-1211-25, PARAM_AUDIT 11.21)
FZ_CFL = 0.2                                      # explicit 2D conduction step, dt = FZ_CFL dx^2 / kappa (stable below 0.25)
RHO, ALPHA, CP, KAPPA = 3300.0, 3.5e-5, 971.0, 8e-7
D0 = 9.20e-8                                      # W/m3
E_M, E_C, VA = 465e3, 360e3, 1.7e-5
B0 = 339428.7e-18                                 # MPa^-3 s^-1 -> Pa^-3 s^-1
N_CR, NP_BR = 3.0, 30.0
G, R_GAS = 9.81, 8.314
HC_KM = 8.325
C0, GAM_C, GAM_M = 1e6, 0.05, 1.6
EDOT_REF = 1e-14
EDOT_MIN = 2.6e-21                                # Arcay 2020 section 2.1
V_HALF = 0.5e-2                                   # m/yr, each plate
X_WZ, WZ_KM = 1110.0, HC_KM                       # gouge centre and width
TTW_KM = 10.0                                     # thermal transition width (N runs)
PUSH_L_X, PUSH_L_Z = 555.0, 15.0                  # young plate pushed over x 0..555 km, surface to 15 km
T_PUSH_R = 1473.15                                # old plate pushed down to its 1200 C isotherm
# conventions and technical numbers (PARAM_AUDIT 11.21)
C_CONV = 2.0
ETA_MIN, ETA_MAX = 1e18, 1e25
ETA_MAX_COOL = 1e23                               # cooling run: the lid only conducts heat; 1e23 keeps it rigid (E-1204-01)
NX0, NY0, REF_LEVELS = 320, 80, 2                 # 6.9375 km base cells, 1.734 km where refined
REF_X, REF_Z = (789.0, 1378.0), 125.0
REFX0 = os.environ.get("ARC_REFX0")               # si: refined zone starts here instead (km): 555 = the push zone's east end,
if REFX0:                                         # covers the young plate's shortening zone (E-1205-26 mesh-edge check)
    REF_X = (float(REFX0), REF_X[1])
RAFT = os.environ.get("ARC_RAFT") == "1"          # si: Palau raft (E-1211-02): thickened arc crust on the young plate against
RAFT_W, RAFT_DH = 100.0, 6.5                      # the gouge; km wide; km extra crust at its centre, tapering linearly to 0
RHO_RAFT = 2920.0                                 # at its edges (Niu et al. 2022: 12.0 km centre, 5-6 km sides); kg/m3, wet
                                                  # gabbro at surface conditions (Arcay 2020 s. 2.5.2); PARAM_AUDIT 11.21
REF_X_COOL = (0.0, X_KM)                          # cooling run refined over the whole width: a coarse lid is weak (E-1204-01)
PUSH_R_W = H_KM / NY0 / 2                         # km: half a base cell, the boundary nodes and the Q2 middle nodes
NOISE_K, NOISE_SEED = 1.0, 0                      # cool mode: initial temperature noise that lets convection start
DA_FINE, DA_FINE_KM, DA_COARSE_KM = 140.0, 1.0, 10.0   # depth-average zones
DA_YR, VIZ_YR, PV_YR, F_YR = 0.5e6, 1e6, 0.25e6, 0.0   # Fres every step, so the statistics rows have no gaps
VIZ_YR = float(os.environ.get("ARC_VIZ_YR", VIZ_YR))   # cooling check segment: 0.2e6 (PARAM_AUDIT 11.21)
PV_X, PV_Z = (900.0, 1320.0, 4.0), (4.0, 100.0, 4.0)
F_X_KM, F_ZC_KM, F_DZ_KM = (1027.0, 1127.0, 1674.0), 273.0, 0.5
TAB_KM = 1.0                                      # initial temperature table spacing
CFL, DT_MAX_YR, NL_TOL, NL_MAX = 0.5, 50e3, 1e-4, 100
CHEAP_STEPS, EXPENSIVE_STEPS, GMRES_RESTART = 4000, 5000, 200   # as aspect_si2d.py
MYR = 3.15576e13

MODE = os.environ.get("ARC_MODE", "si")
K = float(os.environ.get("ARC_K", "0.5"))
AY = float(os.environ.get("ARC_AY", "5"))
AO = float(os.environ.get("ARC_AO", "10"))
ZWZ = float(os.environ.get("ARC_ZWZ", "12.3"))
END_MYR = float(os.environ.get("ASPECT_END_MYR", "10" if MODE == "cool" else "15"))
WALL_H = float(os.environ.get("ASPECT_WALL_H", "5.3"))
SMOKE = os.environ.get("ASPECT_SMOKE") == "1"
NP = int(os.environ.get("ARC_NP", "4"))
BUILD = os.environ.get("ASPECT_BUILD", "all")
ENV_KEYS = ("ARC_MODE", "ARC_K", "ARC_AY", "ARC_AO", "ARC_ZWZ", "ARC_NP", "ASPECT_END_MYR", "ASPECT_WALL_H", "ARC_VIZ_YR",
            "ARC_TPOT_C", "ARC_T0", "ARC_SPIN", "ARC_T0_FILE", "ARC_SIDE_T", "ARC_LWALL", "ARC_RWALL", "ARC_RAFT", "ARC_REFX0")
SPIN = os.environ.get("ARC_SPIN") == "1"            # spin-up (E-1205-09, PARAM_AUDIT 11.21): plates held still (push speed 0) and the
                                                    # junction locked (no weak gouge, as fossil fracture zones, Sandwell & Schubert 1982)
TAG = f"arc_cool_k{K:g}" if MODE == "cool" else f"arc_k{K:g}_ay{AY:g}_ao{AO:g}_zwz{ZWZ:g}"
if MODE != "cool" and (TPOT_C or T0 != "cool"):
    TAG += f"_{T0}_tp{float(TPOT_C or T_POT - 273.15):g}"
if SPIN:
    TAG += "_spin"
if SIDE_T and MODE != "cool":
    TAG += "_sideT"
if LWALL and MODE != "cool":
    TAG += "_lw"
if RWALL and MODE != "cool":
    TAG += "_rw"
if RAFT and MODE != "cool":
    TAG += "_raft"
if REFX0 and MODE != "cool":
    TAG += f"_rx{float(REFX0):g}"
PROFILE = f"results/arcay_cool_k{K:g}.json"

# machinery as tectonics/aspect_si2d.py (PARAM_AUDIT 11.17, 11.20)
A = "/tmp/aspect"; B = "/tmp/aspect-build"; D = os.environ.get("ASPECT_DIR", "/tmp/run"); OUT = f"{D}/output"
PV_PLUGIN = "/tmp/aspect-plugin/libprescribed_velocity.so"
ARC_PLUGIN = "/tmp/aspect-arcay-plugin/libaspect_arcay.so"
KILL_GRACE_S, SMOKE_WALL_H, CHECKPOINT_S, SMOKE_CHECKPOINT_S = 600, 0.1, 1800, 60
PACK_POLL_S, PACK_SETTLE_S, NET_TIMEOUT_S, KILL_SETTLE_S = 30, 20, 900, 3


def adiabat(z_km):
    return T_POT + G_AD * np.asarray(z_km, float)


def column(prof, age):
    """geotherm of a plate of this age: the cooling run's horizontal mean, linear in time between outputs;
    ARC_T0=halfspace: half-space cooling of the adiabat, T = Ts + (Tad - Ts) erf(z / 2 sqrt(kappa t))"""
    if T0 in ("halfspace", "fz"):
        from math import erf
        z = np.arange(0.0, H_KM + 1e-9, TAB_KM)
        e = np.array([erf(zz * 1e3 / (2 * math.sqrt(KAPPA * age * MYR))) for zz in z])
        return z, T_S + (adiabat(z) - T_S) * e
    t = np.array(prof["times_myr"]); T = np.array(prof["T"])
    i = int(np.clip(np.searchsorted(t, age), 1, len(t) - 1))
    w = (age - t[i - 1]) / (t[i] - t[i - 1])
    if not 0 <= w <= 1:
        raise SystemExit(f"age {age} Myr outside the cooling run ({t[0]}..{t[-1]} Myr)")
    return np.array(prof["depth_km"]), (1 - w) * T[i - 1] + w * T[i]


def fz_field(x, z):
    """fracture zone from plate history: when the boundary point left the ridge, the young side had age 0 (the adiabat
    up to the surface) and the old side age AO - AY; both then cool together for AY Myr by 2D conduction (top Ts,
    bottom the adiabat, insulated sides), so heat also flows across the boundary. Far from it the columns are the
    half-space plates of AY and AO Myr."""
    T = np.where(x[None, :] < X_WZ, adiabat(z)[:, None], np.interp(z, *column(None, AO - AY))[:, None])
    T[0, :] = T_S
    dx = TAB_KM * 1e3; dt = FZ_CFL * dx * dx / KAPPA; n = int(math.ceil(AY * MYR / dt)); dt = AY * MYR / n
    c = KAPPA * dt / dx ** 2
    for _ in range(n):
        lap = np.zeros_like(T)
        lap[1:-1, 1:-1] = T[2:, 1:-1] + T[:-2, 1:-1] + T[1:-1, 2:] + T[1:-1, :-2] - 4 * T[1:-1, 1:-1]
        lap[1:-1, 0] = T[2:, 0] + T[:-2, 0] + 2 * T[1:-1, 1] - 4 * T[1:-1, 0]
        lap[1:-1, -1] = T[2:, -1] + T[:-2, -1] + 2 * T[1:-1, -2] - 4 * T[1:-1, -1]
        T += c * lap
    return T


def iso_depth(z, T, Tiso):
    k = np.nonzero(T >= Tiso)[0]
    return float(np.interp(Tiso, T[k[0] - 1:k[0] + 1], z[k[0] - 1:k[0] + 1])) if k.size and k[0] > 0 else None


def lithostatic(z_km, T):
    """pressure (Pa) of a column, rho_ref (1 - alpha (T - Ts)) g integrated from the surface (trapezoid)"""
    r = RHO * (1 - ALPHA * (T - T_S)) * G
    return np.concatenate([[0.0], np.cumsum((r[1:] + r[:-1]) / 2 * np.diff(z_km) * 1e3)])


def write_inputs():
    """initial temperature table; si mode also the side tractions; returns facts for run.json"""
    x = np.arange(0.0, X_KM + 1e-9, TAB_KM); z = np.arange(0.0, H_KM + 1e-9, TAB_KM)
    info = {}
    if MODE == "cool":
        T = np.repeat(adiabat(z)[:, None], len(x), axis=1)
        T += np.random.default_rng(NOISE_SEED).uniform(-NOISE_K, NOISE_K, T.shape)
        T[0, :] = T_S
    else:
        prof = json.load(open(PROFILE)) if T0 == "cool" else {"times_myr": [None, None]}
        if T0 == "file":               # the plates' columns (tractions, push depth): median over the PUSH_L_X wide zone at
            f = np.load(f"results/{T0_FILE}")   # each side, which skips the ~10 km cold edge column at the open wall (E-1205-15)
            if f["T"].shape != (len(z), len(x)) or not (np.allclose(f["x_km"], x) and np.allclose(f["z_km"], z)):
                raise SystemExit(f"{T0_FILE}: grid differs from the {TAB_KM:g} km table")
            T = f["T"].astype(float)
            ty, to = np.median(T[:, x <= PUSH_L_X], axis=1), np.median(T[:, x >= X_KM - PUSH_L_X], axis=1)
            info["t0_file"] = {"name": T0_FILE, "model_yr": float(f["model_yr"]), "step": int(f["step"])}
        else:
            zp, ty = column(prof, AY); _, to = column(prof, AO)
            ty, to = np.interp(z, zp, ty), np.interp(z, zp, to)
            w = np.clip((x - (X_WZ - TTW_KM / 2)) / TTW_KM, 0, 1)
            T = fz_field(x, z) if T0 == "fz" else ty[:, None] * (1 - w[None, :]) + to[:, None] * w[None, :]
        p_l, p_r = lithostatic(z, ty), lithostatic(z, to)
        p_l += p_r[-1] - p_l[-1]       # isostatic: equal at the box base, the young side's excess at the top (PARAM_AUDIT 11.21)
        off = float(p_r[-1] - lithostatic(z, ty)[-1]) / 1e6
        for side, p in (("left", p_l), ("right", p_r)):
            with open(f"{D}/box_2d_{side}.0.txt", "w") as f:
                f.write(f"# POINTS: {len(z)}\n# y pressure\n")
                for zz, pp in zip(z[::-1], p[::-1]):            # ascending y = H - depth
                    f.write(f"{(H_KM - zz) * 1e3:.0f} {pp:.6g}\n")
        if SIDE_T:                     # wall temperatures: the plates' columns; top Ts and base T_B as the box model
            cols = {"left": ty.copy(), "right": to.copy()}
            for c in cols.values():
                c[0], c[-1] = T_S, T_B
            for side, c in cols.items():
                with open(f"{D}/Tbc_2d_{side}.0.txt", "w") as f:
                    f.write(f"# POINTS: {len(z)}\n# y T\n")
                    f.write("".join(f"{(H_KM - zz) * 1e3:.0f} {tt:.3f}\n" for zz, tt in zip(z[::-1], c[::-1])))
            for side, tt in (("top", T_S), ("bottom", T_B)):
                with open(f"{D}/Tbc_2d_{side}.0.txt", "w") as f:
                    f.write(f"# POINTS: {len(x)}\n# x T\n" + "".join(f"{xx * 1e3:.0f} {tt:.3f}\n" for xx in x))
            info["side_T_base_jump_K"] = [float(ty[-1] - T_B), float(to[-1] - T_B)]
        info |= {"z1250_young_km": iso_depth(z, ty, 1523.15), "z1250_old_km": iso_depth(z, to, 1523.15),
                "z1200_old_km": iso_depth(z, to, T_PUSH_R), "z1200_young_km": iso_depth(z, ty, T_PUSH_R), "z600C_young_km": iso_depth(z, ty, 873.15),
                "z600C_old_km": iso_depth(z, to, 873.15), "profile_times_myr": [prof["times_myr"][0], prof["times_myr"][-1]]}
        info["zTT_km"] = (info["z1250_young_km"] + info["z1250_old_km"]) / 2
        info["side_offset_MPa"] = off
    with open(f"{D}/arc_T.txt", "w") as f:
        f.write(f"# POINTS: {len(x)} {len(z)}\n# x y T\n")
        for j in range(len(z) - 1, -1, -1):                     # ascending y
            yy = (H_KM - z[j]) * 1e3
            f.write("".join(f"{xx * 1e3:.0f} {yy:.0f} {tt:.3f}\n" for xx, tt in zip(x, T[j])))
    return info


def prm(end_yr, wall_h, resume, info):
    if SIDE_T and MODE != "cool":
        bt = f"""subsection Boundary temperature model
  set Fixed temperature boundary indicators = bottom, top, left, right
  set List of model names = ascii data
  subsection Ascii data model
    set Data directory = {D}/
    set Data file name = Tbc_2d_%s.%d.txt
  end
end"""
    else:
        bt = f"""subsection Boundary temperature model
  set Fixed temperature boundary indicators = bottom, top
  set List of model names = box
  subsection Box
    set Bottom temperature = {T_B:g}
    set Top temperature = {T_S:g}
  end
end"""
    H = H_KM * 1e3
    lst = lambda v: ", ".join(f"{a:.6g}" for a in v)
    if MODE == "cool":
        names = ["crust"]
        comp = [f"if(H-y<{HC_KM * 1e3:g}, 1, 0)"]
    else:
        names = ["crust_y", "crust_o", "gouge"]
        a, b = (X_WZ - WZ_KM / 2) * 1e3, (X_WZ + WZ_KM / 2) * 1e3
        comp = [f"if(H-y<{HC_KM * 1e3:g} && x<{a:g}, 1, 0)", f"if(H-y<{HC_KM * 1e3:g} && x>{b:g}, 1, 0)",
                "0" if SPIN else f"if(H-y<{ZWZ * 1e3:g} && x>={a:g} && x<={b:g}, 1, 0)"]
        if RAFT:                                 # below the young crust: HC .. HC + RAFT_DH (1 - |x - xc| / (W/2))
            xc, hw = a - RAFT_W * 5e2, RAFT_W * 5e2
            names.append("raft")
            comp.append(f"if(x>={a - 2 * hw:g} && x<{a:g} && H-y>={HC_KM * 1e3:g} && "
                        f"H-y<{HC_KM * 1e3:g}+{RAFT_DH * 1e3:g}*(1-abs(x-{xc:g})/{hw:g}), 1, 0)")
    zones = list(np.arange(0.0, DA_FINE + 1e-9, DA_FINE_KM)) + list(np.arange(DA_FINE + DA_COARSE_KM, H_KM + 1e-9, DA_COARSE_KM))
    zones = zones if zones[-1] >= H_KM else zones + [H_KM]
    pts = ";".join(f"{x * 1e3:g},{(H_KM - z) * 1e3:g}" for z in np.arange(PV_Z[0], PV_Z[1] + 1e-9, PV_Z[2])
                   for x in np.arange(PV_X[0], PV_X[1] + 1e-9, PV_X[2]))
    rx = REF_X_COOL if MODE == "cool" else REF_X
    ref_fn = f"if(x>={rx[0] * 1e3:g} && x<={rx[1] * 1e3:g} && H-y<={REF_Z * 1e3:g}, {REF_LEVELS}, 0)"
    v_s = 0.0 if SPIN else V_HALF / (MYR / 1e6)                  # m/s
    if MODE == "cool":
        bc = "subsection Boundary velocity model\n  set Tangential velocity boundary indicators = left, right, bottom, top\nend\n"
        push = ""
        post = "velocity statistics, temperature statistics, depth average, visualization"
    else:
        bc = f"""subsection Boundary velocity model
  set Tangential velocity boundary indicators = bottom, top
end
subsection Boundary traction model
  set Prescribed traction boundary indicators = left: ascii data, right: ascii data
  subsection Ascii data model
    set Data directory = {D}/
    set Data file name = box_2d_%s.%d.txt
  end
end
"""
        lw_ind, lw_v = "", f"{v_s:.6g}"
        if LWALL:                      # left wall: push speed down to the young plate's 1200 C isotherm, closed below
            zl = info['z1200_young_km'] * 1e3
            lw_ind = f" || x<={PUSH_R_W * 1e3:g}"
            lw_v = f"if(x<={PUSH_R_W * 1e3:g} && H-y>{zl:.0f}, 0, {v_s:.6g})"
        rw_ind, rw_v = "", f"{-v_s:.6g}"
        if RWALL:                      # right wall: push speed down to the old plate's 1200 C isotherm (as before); below it a
            assert LWALL, "ARC_RWALL needs ARC_LWALL"   # uniform outflow that balances the inflow of both walls (mass balance)
            zr = info['z1200_old_km'] * 1e3
            v_out = v_s * (info['z1200_young_km'] * 1e3 + zr) / (H - zr)
            rw_ind = f" || x>={(X_KM - PUSH_R_W) * 1e3:g}"
            rw_v = f"if(x>={(X_KM - PUSH_R_W) * 1e3:g} && H-y>{zr:.0f}, {v_out:.6g}, {-v_s:.6g})"
        push = f"""set Prescribe internal velocities = true
subsection Prescribed velocities
  subsection Indicator function
    set Variable names = x,y,t
    set Function constants = H={H:g}
    set Function expression = if((x<={PUSH_L_X * 1e3:g} && H-y<={PUSH_L_Z * 1e3:g}) || (x>={(X_KM - PUSH_R_W) * 1e3:g} && H-y<={info['z1200_old_km'] * 1e3:.0f}){lw_ind}{rw_ind}, 1, 0); 0
  end
  subsection Velocity function
    set Variable names = x,y,t
    set Function constants = H={H:g}
    set Function expression = if(x<{X_KM * 1e3 / 2:g}, {lw_v}, {rw_v}); 0
  end
end
"""
        post = "velocity statistics, temperature statistics, depth average, point values, arcay force, visualization"
    return f"""
set Dimension = 2
set Additional shared libraries = {PV_PLUGIN}, {ARC_PLUGIN}
set Start time = 0
set End time = {end_yr:g}
set Use years in output instead of seconds = true
set Resume computation = {'true' if resume else 'false'}
set Nonlinear solver scheme = single Advection, iterated Stokes
set Nonlinear solver tolerance = {NL_TOL:g}
set Max nonlinear iterations = {NL_MAX}
set CFL number = {CFL}
set Maximum time step = {DT_MAX_YR:g}
set Output directory = output
set Pressure normalization = {'surface' if MODE == 'cool' else 'no'}
set Adiabatic surface temperature = {T_POT:g}
{push}subsection Formulation
  set Formulation = custom
  set Mass conservation = incompressible
  set Temperature equation = reference density profile
end
subsection Geometry model
  set Model name = box
  subsection Box
    set X repetitions = {NX0}
    set Y repetitions = {NY0}
    set X extent = {X_KM * 1e3:g}
    set Y extent = {H:g}
  end
end
subsection Mesh refinement
  set Initial global refinement = 0
  set Initial adaptive refinement = {REF_LEVELS}
  set Strategy = minimum refinement function, maximum refinement function
  set Refinement fraction = 1
  set Coarsening fraction = 0
  set Time steps between mesh refinement = 0
  subsection Minimum refinement function
    set Coordinate system = cartesian
    set Variable names = x,y
    set Function constants = H={H:g}
    set Function expression = {ref_fn}
  end
  subsection Maximum refinement function
    set Coordinate system = cartesian
    set Variable names = x,y
    set Function constants = H={H:g}
    set Function expression = {ref_fn}
  end
end
subsection Solver parameters
  subsection Stokes solver parameters
    set Number of cheap Stokes solver steps = {CHEAP_STEPS}
    set Stokes solver type = block AMG
    set Maximum number of expensive Stokes solver steps = {EXPENSIVE_STEPS}
    set GMRES solver restart length = {GMRES_RESTART}
  end
end
{bc}subsection Compositional fields
  set Number of fields = {len(names)}
  set Names of fields = {', '.join(names)}
end
subsection Initial composition model
  set Model name = function
  subsection Function
    set Variable names = x,y
    set Function constants = H={H:g}
    set Function expression = {'; '.join(comp)}
  end
end
subsection Initial temperature model
  set Model name = ascii data
  subsection Ascii data model
    set Data directory = {D}/
    set Data file name = arc_T.txt
  end
end
{bt}
subsection Heating model
  set List of model names = adiabatic heating, shear heating, constant heating
  subsection Constant heating
    set Radiogenic heating rate = {D0 / RHO:.6g}
  end
end
subsection Material model
  set Model name = arcay
  set Material averaging = harmonic average only viscosity
  subsection Arcay model
    set Reference density = {RHO:g}
    set Surface temperature = {T_S:g}
    set Thermal expansivity = {ALPHA:g}
    set Heat capacity = {CP:g}
    set Thermal diffusivity = {KAPPA:g}
    set Gravity = {G:g}
    set Cohesion = {C0:g}
    set Yield increase mantle = {GAM_M:g}
    set Yield increase crust = {GAM_C:g}
    set Brittle exponent = {NP_BR:g}
    set Reference strain rate = {EDOT_REF:g}
    set Minimum strain rate = {EDOT_MIN:g}
    set Prefactor = {B0:.7g}
    set Stress exponent = {N_CR:g}
    set Activation energy mantle = {E_M:g}
    set Activation energy crust = {E_C:g}
    set Activation volume = {VA:g}
    set Gas constant = {R_GAS:g}
    set Strain rate convention factor = {C_CONV:g}
    set Stress convention factor = {K:g}
    set Minimum viscosity = {ETA_MIN:g}
    set Maximum viscosity = {ETA_MAX_COOL if MODE == "cool" else ETA_MAX:g}
{f"    set Raft density = {RHO_RAFT:g}" if RAFT and MODE != "cool" else ""}
  end
end
subsection Gravity model
  set Model name = vertical
  subsection Vertical
    set Magnitude = {G:g}
  end
end
subsection Termination criteria
  set Termination criteria = end time, wall time
  set Wall time = {wall_h:g}
  set Checkpoint on termination = true
end
subsection Checkpointing
  set Time between checkpoint = {SMOKE_CHECKPOINT_S if SMOKE else CHECKPOINT_S}
end
subsection Postprocess
  set List of postprocessors = {post}
  subsection Depth average
    set Time between graphical output = {DA_YR:g}
    set Number of zones = {len(zones) - 1}
    set Depth boundaries of zones = {lst(np.array(zones) * 1e3)}
    set Output format = txt
    set List of output variables = temperature
  end
  subsection Point values
    set Time between point values output = {PV_YR:g}
    set Evaluation points = {pts}
  end
  subsection Arcay force
    set X positions = {lst(np.array(F_X_KM) * 1e3)}
    set Compensation depth = {F_ZC_KM * 1e3:g}
    set Sampling step = {F_DZ_KM * 1e3:g}
    set Time between outputs = {F_YR:g}
  end
  subsection Visualization
    set List of output variables = material properties, strain rate
    set Output format = vtu
    set Time between graphical output = {0 if SMOKE else VIZ_YR:g}
    set Interpolate output = false
    subsection Material properties
      set List of material properties = density, viscosity
    end
  end
end
"""


def run(cmd, cwd="/tmp", timeout=None):
    t = time.time()
    print(f"$ {cmd[:150]}", flush=True)
    p = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    try:
        out, code = p.communicate(timeout=timeout)[0], p.returncode
    except subprocess.TimeoutExpired:      # as aspect_si2d.py: kill the whole session, mpirun's ranks keep the pipe open
        os.killpg(p.pid, signal.SIGKILL)
        subprocess.run(["pkill", "-9", "-s", str(p.pid)])
        out, code = p.communicate()[0], "timeout"
        time.sleep(KILL_SETTLE_S)
    print(out[-3000:], f"\n[exit {code}, {time.time() - t:.0f} s]", flush=True)
    return code, out, time.time() - t


def pack_restart():
    """latest checkpoint and the growing outputs into results/, written whole and then renamed"""
    with zipfile.ZipFile(f"results/{TAG}_restart.zip.part", "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(f"{OUT}/restart*") + [f"{OUT}/{n}" for n in ("statistics", "point_values.txt", "depth_average.txt", "log.txt")]:
            if os.path.isfile(f):
                z.write(f, os.path.basename(f))
    os.replace(f"results/{TAG}_restart.zip.part", f"results/{TAG}_restart.zip")


def pack_each_checkpoint(stop):
    seen = None
    while not stop.wait(PACK_POLL_S):
        m = max((os.path.getmtime(f) for f in glob.glob(f"{OUT}/restart*")), default=None)
        if m is not None and m != seen and time.time() - m > PACK_SETTLE_S:
            pack_restart()
            print("checkpoint packed", flush=True)
            seen = m


def build():
    SUDO = "sudo " if os.geteuid() != 0 else ""
    run(f"set -o pipefail; for i in 1 2; do {SUDO}timeout -k 30 {NET_TIMEOUT_S} apt-get update -qq && {SUDO}DEBIAN_FRONTEND=noninteractive "
        f"timeout -k 30 {NET_TIMEOUT_S} apt-get install -y -qq libdeal.ii-dev cmake ninja-build 2>&1 | tail -3 && break; done")
    run(f"timeout -k 30 {NET_TIMEOUT_S} git clone -q --depth 1 --branch v3.0.0 https://github.com/geodynamics/aspect.git {A}")
    run(f"cmake -S {A} -B {B} -G Ninja -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -3")
    run(f"ninja -C {B} -j {os.cpu_count()} 2>&1 | tail -3")
    for lib, src, name in ((PV_PLUGIN, f"{A}/cookbooks/prescribed_velocity/prescribed_velocity.cc", "prescribed_velocity"),
                           (ARC_PLUGIN, os.path.abspath("aspect_arcay_plugin.cc"), "aspect_arcay")):
        P = os.path.dirname(lib)
        os.makedirs(P, exist_ok=True)
        shutil.copy(src, f"{P}/{name}.cc")
        open(P + "/CMakeLists.txt", "w").write(
            "CMAKE_MINIMUM_REQUIRED(VERSION 3.13.4)\nFIND_PACKAGE(Aspect 3.0.0 REQUIRED HINTS " + B + ")\n"
            f"DEAL_II_INITIALIZE_CACHED_VARIABLES()\nPROJECT({name})\nADD_LIBRARY({name} SHARED {name}.cc)\nASPECT_SETUP_PLUGIN({name})\n")
        run(f"cd {P} && cmake -G Ninja . 2>&1 | tail -3 && ninja 2>&1 | tail -30 && ls *.so")
        so = glob.glob(P + "/*.so")
        if so and so[0] != lib:
            shutil.copy(so[0], lib)


def main():
    os.makedirs("results", exist_ok=True); os.makedirs(OUT, exist_ok=True)
    res = {"script": "aspect_arcay.py", "mode": MODE, "k": K, "age_young_myr": AY, "age_old_myr": AO, "zwz_km": ZWZ,
           "end_myr": END_MYR, "smoke": SMOKE, "env": {k: os.environ[k] for k in ENV_KEYS if k in os.environ}}
    RESTART = os.environ.get("ASPECT_RESTART", "restart.zip")
    resume = os.path.exists(RESTART) and "restart.mesh" in zipfile.ZipFile(RESTART).namelist()
    if resume:
        zipfile.ZipFile(RESTART).extractall(OUT)
    res["inputs"] = write_inputs()
    print(json.dumps(res, indent=1), flush=True)
    if os.environ.get("ASPECT_INPUTS_ONLY") == "1":
        open(f"{D}/arc.prm", "w").write(prm(END_MYR * 1e6, WALL_H, resume, res["inputs"]))
        json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)
        return
    run("lscpu | grep -E '^CPU\\(s\\)|Model name'; free -g")
    if BUILD != "skip":
        build()
    if BUILD == "only":
        return
    exe = f"{B}/aspect-release" if os.path.exists(f"{B}/aspect-release") else f"{B}/aspect"
    pieces = [(SMOKE_WALL_H, resume), (SMOKE_WALL_H, True)] if SMOKE else [(WALL_H, resume)]
    res["pieces"] = []
    stop = threading.Event()
    packer = threading.Thread(target=pack_each_checkpoint, args=(stop,), daemon=True)
    packer.start()
    json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)   # read by cloud/github/rescue.py
    log = ""
    for wall_h, rs in pieces:
        rs = rs and os.path.exists(f"{OUT}/restart.mesh")
        open(f"{D}/arc.prm", "w").write(prm(END_MYR * 1e6, wall_h, rs, res["inputs"]))
        code, _, s = run(f"export OMP_NUM_THREADS=1 OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; "
                         f"$(ls /usr/bin/mpirun.openmpi 2>/dev/null || echo mpirun) --use-hwthread-cpus --bind-to none "
                         f"-np {NP} {exe} arc.prm >> out.txt 2>&1; e=$?; tail -15 out.txt; exit $e", cwd=D,
                         timeout=int(wall_h * 3600 + KILL_GRACE_S))
        log = open(f"{D}/out.txt").read()
        steps = re.findall(r"\*\*\* Timestep (\d+):\s+t=([\d.e+-]+) years", log)
        res["pieces"].append({"exit": str(code), "run_s": round(s), "last_step": int(steps[-1][0]) if steps else None,
                              "model_yr": float(steps[-1][1]) if steps else None})
        json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)
    stop.set(); packer.join()
    cells = re.findall(r"Number of active cells: ([\d,]+)", log)
    res["cells"] = cells[-1] if cells else None
    json.dump(res, open(f"results/{TAG}_run.json", "w"), indent=1)
    shutil.copy(f"{D}/out.txt", f"results/{TAG}_out.txt")
    for f in ("statistics", "point_values.txt", "depth_average.txt", "log.txt"):
        if os.path.exists(f"{OUT}/{f}"):
            shutil.copy(f"{OUT}/{f}", f"results/{TAG}_{f}")
    pack_restart()
    with zipfile.ZipFile(f"results/{TAG}_viz.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(f"{OUT}/solution/*") + glob.glob(f"{OUT}/solution.pvd"):
            z.write(f, os.path.relpath(f, OUT))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
