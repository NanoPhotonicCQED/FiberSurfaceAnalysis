"""Zygo MetroPro binary .dat reader (from zygo_heightmap.py)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from ..models import HeightMap

_MAGIC = {0x881B036F: 1, 0x881B0370: 2, 0x881B0371: 3}
_INVALID_PHASE = 2147483640  # phase values >= this are "no data"
_PHASE_RES = {0: 4096, 1: 32768, 2: 131072}


def read_metropro_dat(path) -> HeightMap:
    """Read a Zygo MetroPro binary .dat file."""
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 834:
        raise ValueError("File too small to be a MetroPro .dat file")

    magic = struct.unpack_from(">I", raw, 0)[0]
    if magic not in _MAGIC:
        raise ValueError(
            f"Not a MetroPro binary .dat file (magic 0x{magic:08X}). "
            "If this is a Zygo ASCII export, re-export it as binary .dat."
        )

    def i16(o): return struct.unpack_from(">h", raw, o)[0]
    def u16(o): return struct.unpack_from(">H", raw, o)[0]
    def i32(o): return struct.unpack_from(">i", raw, o)[0]
    def f32(o): return struct.unpack_from(">f", raw, o)[0]
    def text(o, n): return raw[o:o + n].split(b"\0")[0].decode("latin-1").strip()

    header_size = i32(6)
    ac_width, ac_height = u16(52), u16(54)
    ac_n_bytes = i32(60)
    cn_width, cn_height = u16(68), u16(70)
    cn_n_bytes = i32(72)

    intf_scale_factor = f32(164)   # S
    wavelength_in = f32(168)       # W [m]
    obliquity_factor = f32(176)    # O
    lateral_res = f32(184)         # camera resolution [m/pixel]
    R = _PHASE_RES.get(i16(218))
    if R is None:
        raise ValueError(f"Unknown phase_res value {i16(218)}")

    # Intensity data (uint16 big-endian), stored right after the header
    offset = header_size
    intensity = None
    if ac_n_bytes > 0 and ac_width and ac_height:
        intensity = np.frombuffer(raw, ">u2", count=ac_width * ac_height, offset=offset)
        intensity = intensity.reshape(ac_height, ac_width).astype(float)
    offset += ac_n_bytes

    # Phase (height) data (int32 big-endian)
    if cn_n_bytes <= 0 or cn_width == 0 or cn_height == 0:
        raise ValueError("File contains no phase/height data")
    phase = np.frombuffer(raw, ">i4", count=cn_width * cn_height, offset=offset)
    phase = phase.reshape(cn_height, cn_width)

    valid = phase < _INVALID_PHASE
    height_m = phase.astype(float) * (intf_scale_factor * wavelength_in * obliquity_factor) / R
    height_nm = np.where(valid, height_m * 1e9, np.nan)

    info = {
        "header_format": i16(4),
        "software_date": text(12, 30),
        "comment": text(80, 82),
        "wavelength_nm": wavelength_in * 1e9,
        "magnification": f32(180),
        "phase_res": R,
    }
    return HeightMap(height_nm=height_nm,
                     pixel_um=lateral_res * 1e6 if lateral_res > 0 else None,
                     instrument="Zygo", source=path, intensity=intensity, info=info)
