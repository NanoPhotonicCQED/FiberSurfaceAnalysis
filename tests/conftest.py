import io
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# a real Zygo file from the project, if present
SAMPLE_DAT = ROOT / "TestSamples1009" / "Ablation" / "Ablation10.dat"


def make_vk7(path, h_raw, x_pm=138_000, y_pm=138_000, z_pm=100, light=None):
    """Write a minimal synthetic Keyence .vk7 (BMP-ish prefix + zip with 'Vk4File')."""
    h_raw = np.asarray(h_raw, dtype="<u4")
    height, width = h_raw.shape
    header_len, table_len, meas_len = 12, 18 * 4, 45 * 4
    img_hdr = 7 * 4 + 768

    meas_off = header_len + table_len
    height_off = meas_off + meas_len
    light_off = height_off + img_hdr + h_raw.nbytes if light is not None else 0

    offsets = [0] * 18
    offsets[0] = meas_off   # meas_conds
    offsets[6] = height_off  # height0
    offsets[3] = light_off   # light0

    meas = [0] * 45
    meas[0] = meas_len
    meas[1:7] = [2026, 11, 4, 10, 30, 15]
    meas[24] = 500  # 50x lens
    meas[42], meas[43], meas[44] = x_pm, y_pm, z_pm

    def image(arr, bits):
        hdr = struct.pack("<7I", arr.shape[1], arr.shape[0], bits, 0, arr.nbytes, 0, 0)
        return hdr + bytes(768) + arr.tobytes()

    vk4 = (b"VK4_" + bytes(8) + struct.pack("<18I", *offsets) + struct.pack("<45I", *meas)
           + image(h_raw, 32))
    if light is not None:
        vk4 += image(np.asarray(light, dtype="<u2"), 16)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Vk4File", vk4)
    Path(path).write_bytes(b"VK7_" + b"BM" + bytes(200) + buf.getvalue())


@pytest.fixture
def vk7_factory():
    return make_vk7
