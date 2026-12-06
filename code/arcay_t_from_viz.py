"""Temperature of an aspect_arcay.py snapshot as the initial-temperature table of a new run (ARC_T0=file, E-1205-14):
the spin-up's end state, so the push run starts from it with the gouge put back (a resumed ASPECT run cannot change
its compositional fields). Linear interpolation (Delaunay) of the snapshot's cell vertices onto the TAB_KM grid of
aspect_arcay.py; the vertices carry the Q2 temperature at the cell corners only (Interpolate output = false), so
in the 6.9 km base cells the mid-edge values are lost; grid points on the box edge that round-off leaves just outside
the triangulation take the nearest vertex (PARAM_AUDIT 11.21).
Usage: python arcay_t_from_viz.py VIZ_DIR STEP OUT.npz"""
import glob, os, sys
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag"))
from vtu_points import read
from aspect_arcay import X_KM, H_KM, TAB_KM

viz, step, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = read(sorted(glob.glob(f"{viz}/solution/solution-{step:05d}.*.vtu")))
p = np.round(np.column_stack([d["x"], d["y"]]).astype(float) / 1e3, 6)        # km: better conditioned triangulation
p, k = np.unique(p, axis=0, return_index=True)
T = d["T"][k]
x = np.arange(0.0, X_KM + 1e-9, TAB_KM); z = np.arange(0.0, H_KM + 1e-9, TAB_KM)
X, Z = np.meshgrid(x, H_KM - z)
G = LinearNDInterpolator(p, T)(X, Z)
nan = np.isnan(G)              # box-edge points that round-off puts just outside the triangulation: nearest vertex
G[nan] = NearestNDInterpolator(p, T)(X[nan], Z[nan])
t = [l for l in open(f"{viz}/solution.pvd") if f"solution-{step:05d}.pvtu" in l]
yr = float(t[0].split('timestep="')[1].split('"')[0]) if t else None
np.savez_compressed(out, x_km=x, z_km=z, T=G.astype(np.float32), model_yr=yr, step=step)
print(f"{out}: {len(z)} x {len(x)} grid, T {G.min():.1f}..{G.max():.1f} K, snapshot t = {yr} yr, {len(T)} vertices, {int(nan.sum())} edge points by nearest vertex")
