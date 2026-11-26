"""File readers. load(path) picks the reader from the file extension."""

from __future__ import annotations

from pathlib import Path

from ..models import HeightMap
from .csv_map import load_heightmap_csv, save_heightmap_csv
from .keyence import read_vk7
from .zygo import read_metropro_dat

# raw instrument files that can be converted to height-map CSV
READERS = {
    ".dat": ("Zygo", read_metropro_dat),
    ".vk7": ("Keyence", read_vk7),
    ".vk6": ("Keyence", read_vk7),
    ".vk4": ("Keyence", read_vk7),
}
SUPPORTED_SUFFIXES = tuple(READERS)


def instrument_for(path) -> str:
    return READERS[Path(path).suffix.lower()][0]


def load(path) -> HeightMap:
    """Read any supported file (.dat, .vk7/.vk6/.vk4 or height-map .csv)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_heightmap_csv(path)
    if suffix not in READERS:
        raise ValueError(f"Unsupported file type {path.suffix!r}")
    return READERS[suffix][1](path)


__all__ = ["READERS", "SUPPORTED_SUFFIXES", "instrument_for", "load",
           "load_heightmap_csv", "save_heightmap_csv", "read_vk7", "read_metropro_dat"]
