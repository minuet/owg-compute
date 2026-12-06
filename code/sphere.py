"""Small sphere helpers shared by the downstream layers (moved here from topography/volcanoes.py, 2026-11-29)."""
import numpy as np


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
