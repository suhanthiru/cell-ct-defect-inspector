"""Versioned 3D phantoms and an explicitly image-space acquisition model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

SCHEMA = 1
SHAPE = (24, 56, 56)
KINDS = ("void", "inclusion", "layer-offset")
TEST_GROUPS = ("reference", "geometry-shift", "artifact-shift", "combined-shift")


@dataclass(frozen=True)
class Phantom:
    id: str
    seed: int
    split: str
    regime: str
    geometry: str
    artifact: str
    lesion_kinds: tuple[str, ...]


@dataclass
class Scan:
    image: np.ndarray
    labels: np.ndarray
    spacing: tuple[float, float, float]
    truth: dict


def coordinates(shape: tuple[int, ...], spacing: tuple[float, ...]) -> tuple[np.ndarray, ...]:
    axes = [(np.arange(length, dtype=np.float32) - (length - 1) / 2) * size
            for length, size in zip(shape, spacing)]
    return np.meshgrid(*axes, indexing="ij", sparse=True)


def build_plan(profile: str, seed: int) -> list[Phantom]:
    if profile not in {"smoke", "study"}:
        raise ValueError(f"Unknown profile {profile!r}")
    n_train, n_validation, n_per_test = (24, 12, 8) if profile == "smoke" else (120, 32, 24)
    groups = [("train", "reference", n_train), ("validation", "reference", n_validation)]
    groups.extend(("test", regime, n_per_test) for regime in TEST_GROUPS)
    seed_source = np.random.default_rng(seed)
    result = []
    for split, regime, count in groups:
        for index in range(count):
            artifact = "stress" if regime in {"artifact-shift", "combined-shift"} else "routine"
            geometry = "eccentric" if regime in {"geometry-shift", "combined-shift"} else (
                "circular" if index % 2 else "tilted"
            )
            kind = KINDS[(index + TEST_GROUPS.index(regime)) % len(KINDS)]
            kinds = () if index % 4 == 0 else (kind,)
            if index % 8 == 7:
                kinds += (KINDS[(KINDS.index(kind) + 1) % len(KINDS)],)
            result.append(Phantom(
                f"{split}-{regime}-{index:03d}",
                int(seed_source.integers(0, 2**62)),
                split, regime, geometry, artifact, kinds,
            ))
    verify_plan(result)
    return result


def verify_plan(plan: list[Phantom]) -> None:
    """Underlying geometry seeds are assigned before any slice is sampled."""
    if len({p.id for p in plan}) != len(plan) or len({p.seed for p in plan}) != len(plan):
        raise ValueError("Phantom identity or geometry seed repeated")
    declared = {"train", "validation", "test"}
    if not plan or not all(p.split in declared for p in plan):
        raise ValueError("Plan has unknown splits")
    if any(p.split != "test" and (p.geometry == "eccentric" or p.artifact != "routine")
           for p in plan):
        raise ValueError("Held-out geometry or artifact present before evaluation")


def acquisition(
    clean: np.ndarray,
    artifact: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Image-space blur, ring, radial streak and noise. No projection or reconstruction."""
    options = {
        "routine": ((0.30, 0.58), (0.020, 0.047), (0.008, 0.020), (0.0, 0.012)),
        "mixed": ((0.45, 0.76), (0.029, 0.055), (0.012, 0.032), (0.012, 0.038)),
        "stress": ((0.62, 0.90), (0.044, 0.067), (0.020, 0.044), (0.022, 0.052)),
        "poor": ((1.25, 1.65), (0.140, 0.175), (0.04, 0.07), (0.04, 0.09)),
    }
    blur, noise, ring_strength, streak_strength = (rng.uniform(*value) for value in options[artifact])
    _, y, x = coordinates(clean.shape, (1.0, 1.0, 1.0))
    radius_px = np.hypot(y - rng.uniform(-1, 1), x - rng.uniform(-1, 1))
    ring = ring_strength * np.sin(radius_px * rng.uniform(0.52, 0.83) + rng.uniform(0, 6))
    angle = rng.uniform(0, np.pi)
    distance = x * np.cos(angle) + y * np.sin(angle) - rng.uniform(-9, 9)
    streak = streak_strength * np.cos(distance * 1.8) * np.exp(-0.06 * distance**2)
    streak = streak * np.cos((y - x) * 0.041)
    blurred = ndimage.gaussian_filter(clean, sigma=(blur * 0.65, blur, blur))
    image = np.clip(blurred + ring + streak + rng.normal(0, noise, clean.shape), -0.35, 1.65)
    return image.astype(np.float32), {
        "model": "image-space-approximation",
        "blur_sigma_xy_voxels": round(float(blur), 5),
        "noise_sigma_intensity": round(float(noise), 5),
        "ring_amplitude": round(float(ring_strength), 5),
        "streak_amplitude": round(float(streak_strength), 5),
    }


def material_volume(phantom: Phantom, rng: np.random.Generator) -> Scan:
    """Generate geometry independently of how rays or reconstructed pixels are sampled."""
    spacing = tuple(round(float(rng.uniform(lo, hi)), 4)
                    for lo, hi in ((0.47, 0.64), (0.253, 0.293), (0.255, 0.292)))
    z, y, x = coordinates(SHAPE, spacing)
    radius = rng.uniform(5.63, 6.10)
    wall = rng.uniform(0.78, 1.05)
    height = 5.0
    shift_y, shift_x = rng.uniform(-0.30, 0.30, 2)
    y_cell, x_cell = y - shift_y, x - shift_x
    if phantom.geometry != "circular":
        tilt = 0.05 if phantom.geometry == "tilted" else 0.10
        y_cell = y_cell - tilt * z
        x_cell = x_cell + tilt * 0.6 * z
    stretch = rng.uniform(1.06, 1.11) if phantom.geometry == "eccentric" else 1.0
    r = np.hypot(y_cell / stretch, x_cell * stretch)
    body = (r < radius) & (np.abs(z) <= height)
    pitch, phase = rng.uniform(0.72, 0.95), rng.uniform(-np.pi, np.pi)
    pitch_angle = r * (2 * np.pi / pitch) + (phase + 0.10 * z)
    layer_baseline = 0.59 + 0.075 * np.sin(pitch_angle) - 0.013 * r
    materials = np.where(body, layer_baseline, 0.025).astype(np.float32)
    materials = np.where(body & (r < 1.05), 0.36, materials)
    shell = body & (r >= radius - wall)
    endcaps = body & (np.abs(z) > height - 0.42)
    materials = np.where(shell | endcaps, 1.21, materials).astype(np.float32)
    labels = np.zeros(SHAPE, dtype=np.uint8)
    lesions = []
    orientation = rng.uniform(0, 2 * np.pi)
    for index, kind in enumerate(phantom.lesion_kinds, start=1):
        radial_position = rng.uniform(2.45, 3.18)
        angle = orientation + (index - 1) * np.pi
        center = (rng.uniform(-1.8, 1.8),
                  float(shift_y + radial_position * np.cos(angle)),
                  float(shift_x + radial_position * np.sin(angle)))
        nominal = float(rng.uniform(0.52, 1.25))
        axes = (float(nominal * rng.uniform(0.83, 1.35)),
                float(nominal * rng.uniform(0.80, 1.20)),
                float(nominal * rng.uniform(0.80, 1.20)))
        distance = sum(((axis - pos) / size) ** 2
                       for axis, pos, size in zip((z, y, x), center, axes))
        lesion = (distance <= 1.0) & body & ~shell & ~endcaps & (labels == 0)
        labels[lesion] = index
        if kind == "void":
            materials[lesion] = rng.uniform(0.13, 0.25)
        elif kind == "inclusion":
            materials[lesion] = rng.uniform(0.86, 1.06)
        else:
            shifted_layer = 0.50 + 0.13 * np.sin(pitch_angle + np.pi * 0.78) - 0.015 * r
            materials[lesion] = shifted_layer[lesion]
        lesions.append({
            "id": index,
            "kind": kind,
            "center_zyx_mm": [round(float(value), 5) for value in center],
            "semiaxes_zyx_mm": [round(float(value), 5) for value in axes],
            "analytic_equivalent_diameter_mm": round(2 * float(np.prod(axes) ** (1 / 3)), 5),
            "voxel_count": int(lesion.sum()),
        })
    return Scan(materials, labels, spacing, {
        "outer_equivalent_diameter_mm": round(float(2 * radius), 5),
        "nominal_shell_thickness_mm": round(float(wall), 5),
        "lesions": lesions,
    })


def render(phantom: Phantom) -> Scan:
    rng = np.random.default_rng(phantom.seed)
    clean = material_volume(phantom, rng)
    image, artifact = acquisition(clean.image, phantom.artifact, rng)
    return Scan(image, clean.labels, clean.spacing, {**clean.truth, "artifact": artifact})


def save_dataset(path: Path, profile: str, seed: int) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    plan = build_plan(profile, seed)
    cases = []
    for phantom in plan:
        scan = render(phantom)
        if any(lesion["voxel_count"] == 0 for lesion in scan.truth["lesions"]):
            raise RuntimeError(f"No sampled voxels for lesion in {phantom.id}")
        np.savez_compressed(path / f"{phantom.id}.npz", image=scan.image, labels=scan.labels)
        legacy_keys = ("outer_equivalent_diameter_mm", "nominal_shell_thickness_mm", "artifact", "lesions")
        cases.append({**asdict(phantom), "spacing_zyx_mm": list(scan.spacing),
                      "truth": {key: scan.truth[key] for key in legacy_keys}})
    manifest = {"schema": SCHEMA, "profile": profile, "seed": seed, "shape_zyx": SHAPE, "cases": cases}
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_manifest(path: Path) -> dict:
    manifest = json.loads((path / "manifest.json").read_text())
    cases = [Phantom(**{key: case[key] for key in Phantom.__dataclass_fields__})
             for case in manifest["cases"]]
    if manifest["schema"] == SCHEMA:
        verify_plan(cases)
    elif manifest["schema"] == 2:
        from .projection_protocol import verify_projection_manifest

        verify_projection_manifest(cases, manifest["stage"], manifest["seed"])
    else:
        raise ValueError(f"Unsupported manifest schema {manifest['schema']}")
    return manifest


def read_scan(path: Path, case: dict) -> Scan:
    with np.load(path / f"{case['id']}.npz", allow_pickle=False) as file:
        return Scan(file["image"], file["labels"], tuple(case["spacing_zyx_mm"]), case["truth"])


DEMO_CASES = {
    "defective": Phantom("defective", 93004, "test", "reference", "tilted", "routine",
                         ("void", "inclusion")),
    "healthy": Phantom("healthy", 93005, "test", "reference", "circular", "routine", ()),
    "poor": Phantom("poor", 93008, "test", "artifact-shift", "tilted", "poor", ("void",)),
}
