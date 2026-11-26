"""Batch conversion of instrument files (.dat, .vk7, ...) to height-map CSV + PNG.

Workflow (used by the GUI, usable from Python too):

    jobs = plan_jobs(input_dir, output_dir, recursive=True, save_png=True)
    # jobs with job.problems need a decision: set job.action to
    # OVERWRITE, SKIP or RENAME (nothing is overwritten unless you say so)
    collisions = resolve_outputs(jobs)   # -> {} when every output name is unique
    for job in jobs:
        if job.action != SKIP:
            convert_job(job)

Output names keep the source file's name: <out>/<sub folders>/<stem>.csv (+ .png).
Sub-folders of the input folder are recreated under the output folder.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .io import SUPPORTED_SUFFIXES, instrument_for, load, save_heightmap_csv
from .io.csv_map import natural_key
from .models import HeightMap
from .plotting import save_heatmap_png

# job.action
WRITE = "write"          # no conflict: write normally
OVERWRITE = "overwrite"  # replace the existing output files
SKIP = "skip"            # do not convert this file
RENAME = "rename"        # write under a new, unused name

# job.problems
EXISTS = "exists"        # output file(s) already in the output folder
DUPLICATE = "duplicate"  # another source file would get the same output name


@dataclass
class Job:
    source: Path               # instrument file
    rel_source: Path           # source relative to the input folder (for display)
    out_dir: Path              # folder the outputs go to
    save_png: bool
    problems: list[str] = field(default_factory=list)
    duplicates_of: list[Path] = field(default_factory=list)  # other sources, same name
    action: str = WRITE
    out_stem: str = ""         # final output name without extension

    @property
    def stem(self) -> str:
        return self.source.stem

    @property
    def instrument(self) -> str:
        return instrument_for(self.source)

    def outputs(self, stem: str | None = None) -> list[Path]:
        stem = stem or self.out_stem or self.stem
        paths = [self.out_dir / f"{stem}.csv"]
        if self.save_png:
            paths.append(self.out_dir / f"{stem}.png")
        return paths

    @property
    def csv_path(self) -> Path:
        return self.outputs()[0]

    @property
    def png_path(self) -> Path | None:
        return self.outputs()[1] if self.save_png else None


def _key(p: Path) -> str:
    """Path comparison key (Windows file names are not case sensitive)."""
    return os.path.normcase(os.path.abspath(p))


def default_output_folder(input_dir) -> Path:
    """'1104' -> '1104csv' next to it (the naming already used in this project)."""
    input_dir = Path(input_dir)
    return input_dir.parent / f"{input_dir.name}csv"


def find_sources(input_dir, recursive: bool = True) -> tuple[list[Path], int]:
    """Supported instrument files in input_dir -> (files, number of other files ignored)."""
    input_dir = Path(input_dir)
    it = input_dir.rglob("*") if recursive else input_dir.iterdir()
    files, ignored = [], 0
    for p in it:
        if not p.is_file():
            continue
        if p.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(p)
        else:
            ignored += 1
    files.sort(key=lambda p: natural_key(p.relative_to(input_dir)))
    return files, ignored


def plan_jobs(input_dir, output_dir, recursive: bool = True,
              save_png: bool = True) -> list[Job]:
    """One Job per source file, with conflicts detected (job.problems).
    Jobs with problems get action SKIP until the user decides otherwise."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    sources, _ = find_sources(input_dir, recursive)
    jobs = []
    for src in sources:
        rel = src.relative_to(input_dir)
        jobs.append(Job(source=src, rel_source=rel, out_dir=output_dir / rel.parent,
                        save_png=save_png))

    # two sources that map to the same output name (e.g. Ab1.dat + Ab1.vk7)
    groups = defaultdict(list)
    for j in jobs:
        groups[_key(j.out_dir / j.stem)].append(j)
    for group in groups.values():
        if len(group) > 1:
            for j in group:
                j.problems.append(DUPLICATE)
                j.duplicates_of = [o.source for o in group if o is not j]

    # outputs already on disk
    for j in jobs:
        if any(p.exists() for p in j.outputs(j.stem)):
            j.problems.append(EXISTS)

    for j in jobs:
        j.action = SKIP if j.problems else WRITE
        j.out_stem = j.stem
    return jobs


def resolve_outputs(jobs: list[Job]) -> dict[str, list[Job]]:
    """Set job.out_stem for every job from its action.

    RENAME picks the first free name: '<stem>_<ext>' for files that share a
    name with another source (Ab1_vk7.csv), otherwise '<stem>_2', '<stem>_3', ...
    Returns the collisions that are left: {output csv: [jobs]} for outputs that
    two jobs would both write (only possible if the user chose OVERWRITE for
    both files of a duplicate pair). Empty dict = safe to convert.
    """
    claimed: dict[str, list[Job]] = defaultdict(list)

    def claim(job):
        for p in job.outputs():
            claimed[_key(p)].append(job)

    # plain names first, so renamed files avoid them
    for j in jobs:
        if j.action in (WRITE, OVERWRITE):
            j.out_stem = j.stem
            claim(j)
        elif j.action == SKIP:
            j.out_stem = j.stem

    for j in jobs:
        if j.action != RENAME:
            continue
        base = f"{j.stem}_{j.source.suffix[1:].lower()}" if DUPLICATE in j.problems else j.stem
        candidate, n = base, 2
        while any(_key(p) in claimed or p.exists() for p in j.outputs(candidate)):
            candidate = f"{base}_{n}"
            n += 1
        j.out_stem = candidate
        claim(j)

    collisions = {}
    for key, owners in claimed.items():
        unique = list({id(o): o for o in owners}.values())
        if len(unique) > 1 and key.endswith(".csv"):
            collisions[key] = unique
    return collisions


def convert_job(job: Job, level_mode: str = "plane", cmap: str = "jet") -> HeightMap:
    """Read job.source and write its CSV (and PNG). Returns the height map."""
    if job.action == SKIP:
        raise ValueError("Job is marked SKIP")
    hm = load(job.source)
    job.out_dir.mkdir(parents=True, exist_ok=True)
    save_heightmap_csv(hm, job.csv_path)
    if job.save_png:
        save_heatmap_png(hm, job.png_path, level_mode, cmap)
    return hm
