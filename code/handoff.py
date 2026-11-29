"""Reader for a plate-history delivery in the hand-off format (common/FORMAT.md section 7).
Downstream code reads deliveries only through this module, so programs built on the Earth stand-in run unchanged on the
planet's own plate history. Nothing here supplies defaults: a missing item or time raises Missing with the reason,
and the caller reports it.

    from handoff import Delivery, Missing
    d = Delivery(res("tectonics") / "earth_standin")
    lon, lat, z = d.grid("crust_type", 100.0)
    d.times("seafloor_age"); d.radius_m; d.table("subduction"); d.path("rotations")
"""
import csv, glob, json
from pathlib import Path
import numpy as np


class Missing(Exception):
    """The delivery does not contain this item (or this time). The message says why; report it, do not fill in."""


class Delivery:
    def __init__(self, folder):
        self.root = Path(folder)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.radius_m = float(self.manifest["planet_radius_m"])
        self.snapshot_times = [float(t) for t in self.manifest["snapshot_times_ma"]]
        self.crust_type_codes = {int(k): v for k, v in self.manifest.get("crust_type_codes", {}).items()}

    def item(self, name):
        it = self.manifest["items"].get(name)
        if it is None:
            raise Missing(f"{name}: not listed in {self.root / 'manifest.json'}")
        if it["status"] != "有":
            raise Missing(f"{name}: {it['status']}" + (f" ({it['note']})" if it.get("note") else ""))
        return it

    def has(self, name, t=None):
        try:
            self.item(name) if t is None else self._grid_file(name, t)
            return True
        except Missing:
            return False

    def times(self, name):
        tm = self.item(name).get("times_ma")
        if not isinstance(tm, list):
            raise Missing(f"{name}: no list of times in the manifest ({tm!r})")
        return [float(t) for t in tm]

    def path(self, name):
        """Files of a non-grid item (one path, or a list for a pattern such as plates/topologies/*.gpml)."""
        files = self.item(name)["files"]
        hits = sorted(glob.glob(str(self.root / files)))
        if not hits:
            raise Missing(f"{name}: listed as present but no file matches {files}")
        return Path(hits[0]) if len(hits) == 1 and "*" not in files else [Path(h) for h in hits]

    def _grid_file(self, name, t):
        it = self.item(name)
        if float(t) not in self.times(name):
            raise Missing(f"{name}: no grid at {t} Ma (delivered times: {it.get('times_ma')}; {it.get('note', '')})")
        f = self.root / it["files"].format(t=float(t))
        if not f.exists():
            raise Missing(f"{name}: manifest lists {t} Ma but {f} does not exist")
        return f

    def grid(self, name, t):
        """(lon, lat, values[lat, lon]) at time t (Ma). NaN in the values means 'not applicable here', not missing."""
        import netCDF4
        with netCDF4.Dataset(self._grid_file(name, t)) as f:
            v = f[name]
            z = np.ma.filled(v[:], np.nan) if v.dtype.kind == "f" else np.asarray(v[:])
            return np.asarray(f["lon"][:]), np.asarray(f["lat"][:]), z

    def units(self, name, t):
        import netCDF4
        with netCDF4.Dataset(self._grid_file(name, t)) as f:
            return f[name].units

    def table(self, name):
        """Rows of a CSV item as a list of dicts (strings; empty string = not filled for that row)."""
        with open(self.path(name), newline="") as fh:
            return list(csv.DictReader(fh))
