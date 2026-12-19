"""Measure the barrel of a public cylindrical-cell XCT example.

The source provides intensity images and a pixel scale, not dimensional ground
truth. The two estimates use the same threshold and serve as a method-agreement
check. Neither uses the synthetic defect model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SOURCE = "MPJ-Imaging/battery_xct_workflows"
REVISION = "49f42311cbe3b74a2dcf492e5a632e1a395fbc36"
PIXEL_MM = 0.03397
SLICES = tuple(range(5, 101, 5))
THRESHOLDS = (95, 100, 105)
MAX_DOWNLOAD = 2_000_000
MIN_RAY_COVERAGE = 0.95
MIN_CAVITY_FRACTION = 0.70


class MeasurementHold(ValueError):
    """The slice does not contain enough visible barrel wall to measure."""


@dataclass(frozen=True)
class Barrel:
    radial_outer_mm: float
    area_outer_mm: float
    radial_wall_median_mm: float
    radial_wall_p05_mm: float
    radial_wall_p95_mm: float
    ray_coverage: float
    cavity_fraction: float


def section_mask(image: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    labels, _ = ndi.label(image > threshold)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if not sizes.max():
        raise MeasurementHold("no bright contour")
    shell = labels == sizes.argmax()
    if shell[0].any() or shell[-1].any() or shell[:, 0].any() or shell[:, -1].any():
        raise MeasurementHold("can touches the image frame")
    filled = ndi.binary_fill_holes(shell)
    if 1 - shell.sum() / filled.sum() < MIN_CAVITY_FRACTION:
        raise MeasurementHold("no closed thin-walled barrel")
    return shell, filled


def ray_crossings(
    profile: np.ndarray, radii: np.ndarray, expected: float, threshold: float
) -> tuple[float, float] | None:
    above = profile > threshold
    candidate = np.flatnonzero(above[:-1] & ~above[1:])
    if not len(candidate):
        return None
    stop = int(candidate[np.argmin(abs(radii[candidate] - expected))])
    if abs(radii[stop] - expected) > max(5, 0.035 * expected):
        return None
    interior = np.flatnonzero(~above[:stop])
    if not len(interior):
        return None
    start = int(interior[-1])
    if not 1 <= radii[stop] - radii[start] <= 0.15 * expected:
        return None

    def crossing(index: int) -> float:
        fraction = (threshold - profile[index]) / (profile[index + 1] - profile[index])
        return float(radii[index] + fraction * (radii[index + 1] - radii[index]))

    return crossing(start), crossing(stop)


def measure_barrel(image: np.ndarray, pixel_mm: float, threshold: float = 100) -> Barrel:
    if image.ndim != 2 or min(image.shape) < 16 or not np.isfinite(image).all():
        raise ValueError("expected a finite 2-D intensity image")
    if not math.isfinite(pixel_mm) or pixel_mm <= 0:
        raise ValueError("pixel spacing must be positive")
    shell, filled = section_mask(image, threshold)
    center_y, center_x = ndi.center_of_mass(filled)
    equivalent_radius = math.sqrt(filled.sum() / math.pi)
    radii = np.arange(0.82 * equivalent_radius, 1.06 * equivalent_radius, 0.25)
    angles = np.radians(np.arange(360))[:, None]
    profiles = ndi.map_coordinates(
        image.astype(np.float32),
        [center_y + np.sin(angles) * radii, center_x + np.cos(angles) * radii],
        order=1,
        mode="constant",
        cval=0,
    )
    edges = [
        pair for profile in profiles
        if (pair := ray_crossings(profile, radii, equivalent_radius, threshold))
    ]
    coverage = len(edges) / len(profiles)
    if coverage < MIN_RAY_COVERAGE:
        raise MeasurementHold(f"wall resolved on only {coverage:.1%} of directions")

    inner, outer = np.asarray(edges).T
    p05, median, p95 = np.quantile((outer - inner) * pixel_mm, (0.05, 0.5, 0.95))
    return Barrel(
        radial_outer_mm=float(2 * np.sqrt(np.mean(outer**2)) * pixel_mm),
        area_outer_mm=2 * equivalent_radius * pixel_mm,
        radial_wall_median_mm=float(median),
        radial_wall_p05_mm=float(p05),
        radial_wall_p95_mm=float(p95),
        ray_coverage=coverage,
        cavity_fraction=float(1 - shell.sum() / filled.sum()),
    )


def fetch_slice(number: int, path: Path) -> None:
    url = f"https://raw.githubusercontent.com/{SOURCE}/{REVISION}/data/cell_vol/im{number:03d}.tif"
    with urllib.request.urlopen(url, timeout=25) as response:
        data = response.read(MAX_DOWNLOAD + 1)
    if len(data) > MAX_DOWNLOAD or data[:4] not in (b"II*\x00", b"MM\x00*"):
        raise ValueError(f"unexpected TIFF response for slice {number}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def study(source_dir: Path, output_dir: Path, fetch: bool) -> dict:
    rows = []
    checksums = {}
    for number in SLICES:
        path = source_dir / f"im{number:03d}.tif"
        if fetch and not path.exists():
            fetch_slice(number, path)
        data = path.read_bytes()
        checksums[path.name] = hashlib.sha256(data).hexdigest()
        with Image.open(path) as image:
            array = np.asarray(image)
        if array.shape != (728, 728) or array.dtype != np.uint8:
            raise ValueError(f"unexpected source dimensions or dtype in {path.name}")
        for threshold in THRESHOLDS:
            row = {"slice": number, "threshold": threshold}
            try:
                row.update(status="measure", reason="", **asdict(measure_barrel(array, PIXEL_MM, threshold)))
            except MeasurementHold as error:
                row.update(status="hold", reason=str(error))
            rows.append(row)

    nominal = [row for row in rows if row["threshold"] == 100 and row["status"] == "measure"]
    if not nominal:
        raise RuntimeError("no slice passed the barrel gate")
    outer = np.array([row["radial_outer_mm"] for row in nominal])
    wall = np.array([row["radial_wall_median_mm"] for row in nominal])
    agreements = [abs(row["radial_outer_mm"] - row["area_outer_mm"]) for row in nominal]
    by_slice = {number: [r for r in rows if r["slice"] == number] for number in SLICES}
    stable = [
        samples for samples in by_slice.values()
        if all(row["status"] == "measure" for row in samples)
    ]
    output = {
        "source": SOURCE,
        "revision": REVISION,
        "publication_doi": "10.1016/j.mex.2026.103856",
        "pixel_mm": PIXEL_MM,
        "slice_selection": list(SLICES),
        "specimens": 1,
        "file_sha256": checksums,
        "thresholds": list(THRESHOLDS),
        "minimum_ray_coverage": MIN_RAY_COVERAGE,
        "minimum_cavity_fraction": MIN_CAVITY_FRACTION,
        "measured_slices": [row["slice"] for row in nominal],
        "held_slices": [row["slice"] for row in rows if row["threshold"] == 100 and row["status"] == "hold"],
        "median_outer_mm": float(np.median(outer)),
        "min_outer_mm": float(outer.min()),
        "max_outer_mm": float(outer.max()),
        "median_wall_mm": float(np.median(wall)),
        "max_radial_vs_area_outer_delta_mm": max(agreements),
        "all_thresholds_measured_slices": len(stable),
        "max_threshold_outer_span_mm": max(
            (float(np.ptp([r["radial_outer_mm"] for r in samples])) for samples in stable),
            default=None,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    fields = ["slice", "threshold", "status", "reason", *Barrel.__dataclass_fields__]
    with (output_dir / "per-slice.csv").open("w", newline="") as report:
        writer = csv.DictWriter(report, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/public-xct"))
    parser.add_argument("--output", type=Path, default=Path("runs/public-xct"))
    parser.add_argument("--fetch", action="store_true", help="download missing pinned TIFF fixtures")
    args = parser.parse_args()
    print(json.dumps(study(args.input, args.output, args.fetch), indent=2))


if __name__ == "__main__":
    main()
