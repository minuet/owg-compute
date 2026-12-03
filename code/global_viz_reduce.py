"""Reduce the 3-D VTU snapshots of mantle/aspect_global.py to one row per ASPECT cell, small enough to bring home
(a raw snapshot is ~70-100 MB, the GitHub package limit 200 MB), to find where the temperature leaves the boundary range
273-3773 K and where the flow is fast (E-1203-02, E-1203-03).
ASPECT writes each cell as one patch of (degree+1)^3 = 27 points (Interpolate output, quadratic elements), stored one
after another, so consecutive blocks of 27 points belong to one cell (checked: points per piece / 27 = cells / 8).
Per cell: centre (x, y, z, m), T min / mean / max over its 27 points, max |velocity| and max radial velocity, mean of
every other scalar field present (viscosity, density, nonadiabatic temperature, heating terms, strain rate).
Usage: python -I global_viz_reduce.py OUT.npz PVTU [PVTU ...]   (one npz with arrays prefixed s<k>_ per snapshot)"""
import sys, re, zlib, base64, struct, glob
import numpy as np

NP_CELL = 27   # (Q2 degree + 1)^3 points per cell patch; checked on every piece below


def arr(txt, dtype):   # zlib-compressed base64 VTU array, as tectonics/diag/si2d_snapshot.py
    t = txt.strip()
    nb = struct.unpack('<I', base64.b64decode(t[:8])[:4])[0]
    hl = ((4 * (3 + nb) + 2) // 3) * 4
    head = struct.unpack(f'<{3 + nb}I', base64.b64decode(t[:hl]))
    data = base64.b64decode(t[hl:]); out = []; o = 0
    for c in head[3:]:
        out.append(zlib.decompress(data[o:o + c])); o += c
    return np.frombuffer(b''.join(out), dtype)


def read(pvtu):
    P, t = {}, None
    for fn in sorted(glob.glob(pvtu[:-5] + ".*.vtu")):
        s = open(fn).read()
        m = re.search(r'Name="TIME"[^>]*format="ascii">\s*([-+.eE0-9]+)', s)
        t = float(m.group(1)) if m else t
        npts = int(re.search(r'NumberOfPoints="(\d+)"', s).group(1))
        if npts % NP_CELL:
            raise SystemExit(f"{fn}: {npts} points is not a multiple of {NP_CELL}")
        for m in re.finditer(r'<DataArray type="(\w+)"( Name="(\w+)")?( NumberOfComponents="(\d)")?[^>]*format="binary"[^>]*>(.*?)</DataArray>', s, re.S):
            n = m.group(3) or 'points'
            if n in ('connectivity', 'offsets', 'types'):
                continue
            a = arr(m.group(6), {'Float32': '<f4', 'Float64': '<f8'}[m.group(1)])
            P.setdefault(n, []).append(a.reshape(npts, -1))
    return t, {n: np.concatenate(v) for n, v in P.items()}


def reduce(t, P):
    c = lambda a: a.reshape(-1, NP_CELL, a.shape[1])
    xyz = c(P.pop('points')).mean(1)
    r = np.linalg.norm(xyz, axis=1)
    out = {'time_yr': np.float64(t), 'xyz': xyz.astype('f4'), 'r': r.astype('f4')}
    T = c(P.pop('T'))[:, :, 0]
    out.update(T_min=T.min(1), T_mean=T.mean(1), T_max=T.max(1))
    v = c(P.pop('velocity'))
    pts_r = v * 0 + (xyz / r[:, None])[:, None, :]          # radial unit vector of the cell centre
    out.update(v_max=np.linalg.norm(v, axis=2).max(1), vr_mean=(v * pts_r).sum(2).mean(1))
    for n, a in P.items():
        if a.shape[1] == 1 and n != 'density_field':
            out[n] = c(a)[:, :, 0].mean(1)
    return {k: (np.asarray(x, 'f4') if k != 'time_yr' else x) for k, x in out.items()}


if __name__ == "__main__":
    res = {}
    for k, f in enumerate(sys.argv[2:]):
        t, P = read(f)
        d = reduce(t, P)
        res.update({f"s{k}_{n}": x for n, x in d.items()})
        print(f"{f}: t {t/1e6:.3f} Myr, {len(d['r'])} cells, T {d['T_min'].min():.0f}..{d['T_max'].max():.0f} K, "
              f"v_max {d['v_max'].max():.3f} m/yr, fields {sorted(d)}", flush=True)
    np.savez_compressed(sys.argv[1], **res)
