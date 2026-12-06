"""Where results live (2026-11-29 layout): results/<layer>/ under planet-history-sim, layer = tectonics, mantle, topography, landform, climate_hydrology or requirements_check.
In the cloud the code is packed flat (cloud/pack.sh) and every tool keeps writing to the results/ folder next to it."""
from pathlib import Path
_H = Path(__file__).resolve().parent
ROOT = _H.parent                                     # planet-history-sim (this file is common/owg_paths.py)
LOCAL = (ROOT / "tectonics").is_dir()


def res(layer):
    return ROOT / "results" / layer if LOCAL else _H / "results"
