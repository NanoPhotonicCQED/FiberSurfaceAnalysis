"""Keyence VK-X .vk7 / .vk6 / .vk4 reader (from keyence_heightmap.py)."""

from __future__ import annotations

import io
import struct
import zipfile
from pathlib import Path

import numpy as np

from ..models import HeightMap

# Offset table that follows the 12-byte "VK4_" header (all uint32 LE)
_OFFSET_NAMES = [
    "meas_conds", "color_peak", "color_light", "light0", "light1", "light2",
    "height0", "height1", "height2", "color_peak_thumb", "color_thumb",
    "light_thumb", "height_thumb", "assemble", "line_measure",
    "line_thickness", "string_data", "reserved",
]
_IMAGE_HEADER = 7 * 4 + 768  # width, height, bit_depth, compression, byte_size,
                             # palette_min, palette_max (uint32) + RGB palette
_INVALID_HEIGHT = 2          # raw height values <= this are "no data"


def _vk4_bytes(raw: bytes) -> bytes:
    """Return the raw VK4 block. .vk6/.vk7 are a BMP thumbnail followed by a
    zip archive whose 'Vk4File' member is an ordinary .vk4 file."""
    if raw[:4] == b"VK4_":
        return raw
    if raw[:3] in (b"VK6", b"VK7"):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            return zf.read("Vk4File")
    raise ValueError(f"Not a Keyence VK4/VK6/VK7 file (magic {raw[:4]!r})")


def _read_image(raw, offset, dtype):
    width, height, bit_depth = struct.unpack_from("<3I", raw, offset)
    img = np.frombuffer(raw, dtype, count=width * height, offset=offset + _IMAGE_HEADER)
    return img.reshape(height, width), bit_depth


def read_vk7(path) -> HeightMap:
    """Read a Keyence VK-X .vk7 (also .vk6 / .vk4) file."""
    path = Path(path)
    raw = _vk4_bytes(path.read_bytes())
    offsets = dict(zip(_OFFSET_NAMES, struct.unpack_from("<18I", raw, 12)))

    c = struct.unpack_from("<45I", raw, offsets["meas_conds"])
    year, month, day, hour, minute, second = c[1:7]
    x_pm, y_pm, z_pm = c[42], c[43], c[44]  # pm/pixel, pm/pixel, pm/digit

    if not offsets["height0"]:
        raise ValueError("File contains no height data")
    h_raw, bit_depth = _read_image(raw, offsets["height0"], "<u4")
    if bit_depth != 32:
        raise ValueError(f"Unsupported height bit depth {bit_depth}")
    valid = h_raw > _INVALID_HEIGHT
    height_nm = np.where(valid, h_raw * (z_pm * 1e-3), np.nan)

    intensity = None
    if offsets["light0"]:
        light, light_bits = _read_image(raw, offsets["light0"], "<u2")
        if light_bits == 16:
            intensity = light.astype(float)

    info = {
        "date": f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{second:02d}",
        "lens_magnification": c[24] / 10,
        "pixel_um_xy": (x_pm * 1e-6, y_pm * 1e-6),
        "z_nm_per_digit": z_pm * 1e-3,
    }
    if x_pm != y_pm:
        info["warning"] = (f"non-square pixels (x = {x_pm} pm, y = {y_pm} pm); "
                           "the x pixel size is used for both axes")
    return HeightMap(height_nm=height_nm, pixel_um=x_pm * 1e-6, instrument="Keyence",
                     source=path, intensity=intensity, info=info)
