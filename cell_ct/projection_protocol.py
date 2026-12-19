"""Predeclared phases and disjoint geometry seeds for the projection qualification study."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .phantoms import KINDS, SHAPE, Phantom, Scan, build_plan, render
from .projection_ct import PROJECTION_PROFILES, render_projection

SCHEMA = 2
STUDY_SEED = 261892
TRAINING_SEED = 51013
TEST_GROUPS = ("image-reference", "image-artifact-shift", "fbp-reference", "fbp-low-dose")
PLAN = (
    ("train", "image-reference", "routine", 40),
    ("train", "image-mixed", "mixed", 40),
    ("train", "fbp-reference", "projection-dense", 40),
    ("validation", "image-reference", "routine", 14),
    ("validation", "image-mixed", "mixed", 14),
    ("validation", "fbp-reference", "projection-dense", 14),
    ("calibration", "image-reference", "routine", 16),
    ("calibration", "image-artifact-shift", "mixed", 16),
    ("calibration", "fbp-reference", "projection-dense", 16),
    ("calibration", "fbp-low-dose", "projection-medium", 16),
    ("test", "image-reference", "routine", 24),
    ("test", "image-artifact-shift", "stress", 24),
    ("test", "fbp-reference", "projection-dense", 24),
    ("test", "fbp-low-dose", "projection-sparse", 24),
)
DEMO_PROJECTIONS = {
    "projection": Phantom("projection", 472019, "test", "fbp-reference", "tilted",
                          "projection-dense", ("void", "inclusion")),
    "projection-poor": Phantom("projection-poor", 472024, "test", "fbp-low-dose", "tilted",
                               "projection-poor", ("void",)),
}


def projection_plan(seed: int = STUDY_SEED) -> list[Phantom]:
    random = np.random.default_rng(seed)
    cases = []
    for group, (split, regime, acquisition, count) in enumerate(PLAN):
        for index in range(count):
            kind = KINDS[(index + group) % len(KINDS)]
            kinds = () if index % 4 == 0 else (kind,)
            if index % 8 == 7:
                kinds += (KINDS[(KINDS.index(kind) + 1) % len(KINDS)],)
            if split == "test" and index % 3 == 2:
                geometry = "eccentric"
            else:
                geometry = "circular" if index % 2 else "tilted"
            cases.append(Phantom(
                f"p2-{split}-{regime}-{index:03d}", int(random.integers(0, 2**62)),
                split, regime, geometry, acquisition, kinds,
            ))
    verify_projection_plan(cases, "plan")
    return cases


def verify_projection_plan(cases: list[Phantom], stage: str) -> None:
    if len({p.id for p in cases}) != len(cases) or len({p.seed for p in cases}) != len(cases):
        raise ValueError("Projection study contains a repeated phantom identity")
    old_seeds = {case.seed for profile in ("smoke", "study") for case in build_plan(profile, 43117)}
    if old_seeds.intersection(case.seed for case in cases):
        raise ValueError("Projection study reuses a geometry from the original study")
    permitted = {
        "development": {"train", "validation", "calibration"},
        "test": {"test"},
        "plan": {"train", "validation", "calibration", "test"},
    }
    if not cases or stage not in permitted or {p.split for p in cases} != permitted[stage]:
        raise ValueError("Manifest phases contradict the requested acquisition stage")
    if any(p.split != "test" and (p.geometry == "eccentric" or p.artifact in {"stress", "projection-sparse"})
           for p in cases):
        raise ValueError("Held-out geometry or artifact leaked into development")


def verify_projection_manifest(cases: list[Phantom], stage: str, seed: int) -> None:
    verify_projection_plan(cases, stage)
    expected = [row for row in projection_plan(seed) if (row.split == "test") == (stage == "test")]
    actual = [Phantom(**{**asdict(row), "lesion_kinds": tuple(row.lesion_kinds)}) for row in cases]
    if actual != expected:
        raise ValueError("Manifest identities differ from the predeclared projection plan")


def render_case(case: Phantom) -> Scan:
    return render_projection(case) if case.artifact in PROJECTION_PROFILES else render(case)


def save_projection_data(path: Path, stage: str, seed: int = STUDY_SEED) -> dict:
    plan = projection_plan(seed)
    cases = [row for row in plan if (row.split == "test") == (stage == "test")]
    verify_projection_plan(cases, stage)
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, case in enumerate(cases):
        scan = render_case(case)
        if any(lesion["voxel_count"] == 0 for lesion in scan.truth["lesions"]):
            raise RuntimeError(f"No sampled voxels for lesion in {case.id}")
        np.savez_compressed(path / f"{case.id}.npz", image=scan.image, labels=scan.labels)
        rows.append({**asdict(case), "spacing_zyx_mm": list(scan.spacing), "truth": scan.truth})
        if (index + 1) % 25 == 0:
            print(f"Acquired {index + 1}/{len(cases)} {stage} fixtures", flush=True)
    manifest = {
        "schema": SCHEMA, "profile": "projection-study", "stage": stage, "seed": seed,
        "shape_zyx": list(SHAPE), "cases": rows,
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
