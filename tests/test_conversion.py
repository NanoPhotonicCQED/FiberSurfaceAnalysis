import shutil

import numpy as np
import pytest

from conftest import SAMPLE_DAT
from fiberdata.conversion import (DUPLICATE, EXISTS, OVERWRITE, RENAME, SKIP, WRITE,
                                  convert_job, default_output_folder, find_sources,
                                  plan_jobs, resolve_outputs)
from fiberdata.io import load_heightmap_csv

needs_dat = pytest.mark.skipif(not SAMPLE_DAT.exists(), reason="sample .dat not available")


@pytest.fixture
def mixed(tmp_path, vk7_factory):
    """input/ with A.dat, B.vk7, C.dat + C.vk7 (same name), sub/D.vk7, and a .bmp to ignore."""
    inp = tmp_path / "input"
    (inp / "sub").mkdir(parents=True)
    h = np.arange(1, 13).reshape(3, 4) * 1000 + 5
    for name in ("B.vk7", "C.vk7", "sub/D.vk7"):
        vk7_factory(inp / name, h)
    if SAMPLE_DAT.exists():
        shutil.copy(SAMPLE_DAT, inp / "A.dat")
        shutil.copy(SAMPLE_DAT, inp / "C.dat")
    else:  # planning tests still work with fake .dat files
        (inp / "A.dat").write_bytes(b"x")
        (inp / "C.dat").write_bytes(b"x")
    (inp / "A.bmp").write_bytes(b"x")
    return inp, tmp_path / "out"


def names(jobs):
    return {str(j.rel_source).replace("\\", "/"): j for j in jobs}


def test_default_output_folder(tmp_path):
    assert default_output_folder(tmp_path / "1104") == tmp_path / "1104csv"


def test_find_sources(mixed):
    inp, _ = mixed
    files, ignored = find_sources(inp, recursive=True)
    assert [f.name for f in files] == ["A.dat", "B.vk7", "C.dat", "C.vk7", "D.vk7"]
    assert ignored == 1
    files, _ = find_sources(inp, recursive=False)
    assert "D.vk7" not in [f.name for f in files]


def test_plan_detects_duplicates_and_keeps_structure(mixed):
    inp, out = mixed
    j = names(plan_jobs(inp, out))
    assert j["A.dat"].problems == [] and j["A.dat"].action == WRITE
    assert j["A.dat"].csv_path == out / "A.csv"
    assert j["sub/D.vk7"].csv_path == out / "sub" / "D.csv"
    assert j["B.vk7"].instrument == "Keyence" and j["A.dat"].instrument == "Zygo"
    for k in ("C.dat", "C.vk7"):
        assert DUPLICATE in j[k].problems
        assert j[k].action == SKIP  # never written until the user decides


def test_plan_detects_existing(mixed):
    inp, out = mixed
    out.mkdir()
    (out / "B.csv").write_text("old")
    j = names(plan_jobs(inp, out))
    assert j["B.vk7"].problems == [EXISTS]
    assert j["B.vk7"].action == SKIP


def test_rename_rules(mixed):
    inp, out = mixed
    out.mkdir()
    (out / "B.csv").write_text("old")
    jobs = plan_jobs(inp, out)
    j = names(jobs)
    for k in ("B.vk7", "C.dat", "C.vk7"):
        j[k].action = RENAME
    assert resolve_outputs(jobs) == {}
    assert j["B.vk7"].csv_path.name == "B_2.csv"
    assert j["C.dat"].csv_path.name == "C_dat.csv"
    assert j["C.vk7"].csv_path.name == "C_vk7.csv"


def test_overwrite_both_duplicates_is_a_collision(mixed):
    inp, out = mixed
    jobs = plan_jobs(inp, out)
    j = names(jobs)
    j["C.dat"].action = OVERWRITE
    j["C.vk7"].action = OVERWRITE
    collisions = resolve_outputs(jobs)
    assert len(collisions) == 1
    # keeping the name for one and renaming the other is fine
    j["C.vk7"].action = RENAME
    assert resolve_outputs(jobs) == {}
    assert j["C.dat"].csv_path.name == "C.csv"
    assert j["C.vk7"].csv_path.name == "C_vk7.csv"


def test_rename_avoids_name_taken_by_other_job(mixed):
    inp, out = mixed
    out.mkdir()
    (out / "B.csv").write_text("old")
    (inp / "B_2.vk7").write_bytes((inp / "B.vk7").read_bytes())  # will write B_2.csv
    jobs = plan_jobs(inp, out)
    j = names(jobs)
    j["B.vk7"].action = RENAME
    assert resolve_outputs(jobs) == {}
    assert j["B_2.vk7"].csv_path.name == "B_2.csv"
    assert j["B.vk7"].csv_path.name == "B_3.csv"


def test_skip_does_not_touch_existing(mixed):
    inp, out = mixed
    out.mkdir()
    (out / "B.csv").write_text("old")
    jobs = plan_jobs(inp, out)
    resolve_outputs(jobs)
    j = names(jobs)
    assert j["B.vk7"].action == SKIP
    with pytest.raises(ValueError):
        convert_job(j["B.vk7"])
    assert (out / "B.csv").read_text() == "old"


@needs_dat
def test_full_conversion(mixed):
    inp, out = mixed
    jobs = plan_jobs(inp, out, save_png=True)
    for job in jobs:
        if job.problems:
            job.action = RENAME
    assert resolve_outputs(jobs) == {}
    for job in jobs:
        convert_job(job)
    produced = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*"))
    assert produced == ["A.csv", "A.png", "B.csv", "B.png", "C_dat.csv", "C_dat.png",
                        "C_vk7.csv", "C_vk7.png", "sub", "sub/D.csv", "sub/D.png"]
    assert load_heightmap_csv(out / "C_dat.csv").instrument == "Zygo"
    assert load_heightmap_csv(out / "C_vk7.csv").instrument == "Keyence"

    # second run: everything exists now -> all conflicts, all default to SKIP
    again = plan_jobs(inp, out)
    assert all(EXISTS in j.problems and j.action == SKIP
               for j in again if j.source.stem != "C")
