"""Classical detector, quality decision, and spacing-aware metrology."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .phantoms import coordinates

NEIGHBORS = ndimage.generate_binary_structure(3, 2)


def validate_image(image: np.ndarray, spacing: tuple[float, ...]) -> None:
    if image.ndim != 3 or any(size < 5 or size > 192 for size in image.shape):
        raise ValueError("Expected a z, y, x array with axis lengths from 5 to 192")
    if image.size > 2_000_000:
        raise ValueError("Volume exceeds the local demo's two-million-voxel limit")
    if not np.issubdtype(image.dtype, np.floating) or not np.isfinite(image).all():
        raise ValueError("Volume must contain finite normalized floating-point intensities")
    if float(image.min()) < -0.4 or float(image.max()) > 1.7:
        raise ValueError("Normalized intensities must be in [-0.4, 1.7]")
    if len(spacing) != 3 or not np.isfinite(spacing).all() or not all(0.05 <= s <= 5 for s in spacing):
        raise ValueError("Expected three finite spacings in [0.05, 5] millimeters")


def inspection_region(shape: tuple[int, ...], spacing: tuple[float, ...]) -> np.ndarray:
    """Nominal centered-can recipe, fixed across all splits and both detectors."""
    z, y, x = coordinates(shape, spacing)
    return (np.hypot(y, x) <= 4.70) & (np.abs(z) <= 4.15)


def classical_scores(image: np.ndarray, spacing: tuple[float, ...]) -> np.ndarray:
    """Combine nominal-material deviation with local contrast, then mask fixtures."""
    context = ndimage.gaussian_filter(image, sigma=(0.65, 0.85, 0.85))
    broad = ndimage.gaussian_filter(image, sigma=(1.35, 2.6, 2.6))
    _, y, x = coordinates(image.shape, spacing)
    radius = np.hypot(y, x)
    nominal_low = np.where(radius < 1.35, 0.25, 0.43)
    nominal_high = np.where(radius > 4.15, 0.73, 0.66)
    outlier = np.maximum.reduce((nominal_low - context, context - nominal_high, np.zeros_like(context)))
    contrast = np.abs(context - broad)
    # Map residuals monotonically without clipping all strong candidates to the same score.
    residual = 2.4 * outlier + 1.5 * contrast
    scores = -np.expm1(-residual)
    return scores * inspection_region(image.shape, spacing)


def segment(scores: np.ndarray, spacing: tuple[float, ...], threshold: float,
            min_volume_mm3: float) -> np.ndarray:
    labeled, count = ndimage.label(scores >= threshold, structure=NEIGHBORS)
    volumes = np.bincount(labeled.ravel(), minlength=count + 1) * np.prod(spacing)
    keep = volumes >= min_volume_mm3
    keep[0] = False
    mapping = np.zeros(count + 1, dtype=np.int32)
    mapping[keep] = np.arange(1, np.count_nonzero(keep) + 1)
    return mapping[labeled]


def equivalent_diameter(voxels: int, spacing: tuple[float, ...]) -> float:
    return float(np.cbrt(6 * voxels * np.prod(spacing) / np.pi))


def component_report(labels: np.ndarray, spacing: tuple[float, ...]) -> list[dict]:
    slices = ndimage.find_objects(labels)
    result = []
    for index, box in enumerate(slices, start=1):
        if box is None:
            continue
        points = np.flatnonzero(labels[box] == index)
        coordinates_zyx = np.unravel_index(points, labels[box].shape)
        center = [float(coords.mean() + span.start) for coords, span in zip(coordinates_zyx, box)]
        result.append({
            "id": index,
            "slice": round(center[0]),
            "center_zyx_mm": [round((pos - (length - 1) / 2) * step, 3)
                              for pos, length, step in zip(center, labels.shape, spacing)],
            "voxel_count": int(points.size),
            "equivalent_diameter_mm": round(equivalent_diameter(points.size, spacing), 3),
        })
    return result


def quality_gate(image: np.ndarray) -> dict:
    air = np.concatenate((image[0].ravel(), image[-1].ravel()))
    # High-frequency noise from a difference of the two air slices cancels stable rings.
    difference = (image[0] - image[-1]).ravel() / np.sqrt(2)
    noise = float(np.median(np.abs(difference - np.median(difference))) * 1.4826)
    body = image[image.shape[0] // 2]
    contrast = float(np.quantile(body, 0.98) - np.median(air))
    reasons = []
    if noise > 0.10:
        reasons.append("background noise exceeds 0.10 normalized units")
    if contrast < 0.60:
        reasons.append("weak shell-to-air contrast")
    return {
        "status": "review" if reasons else "pass",
        "background_noise_sigma": round(noise, 5),
        "shell_air_contrast": round(contrast, 5),
        "reasons": reasons,
    }


def _crossing(radius: np.ndarray, rays: np.ndarray, indices: np.ndarray,
              threshold: float) -> np.ndarray:
    row = np.arange(len(rays))
    left = rays[row, indices]
    step = rays[row, indices + 1] - left
    proportion = np.divide(threshold - left, step, out=np.zeros_like(left),
                           where=np.abs(step) > 1e-8).clip(0, 1)
    return radius[indices] + (radius[indices + 1] - radius[indices]) * proportion


def dimensions(image: np.ndarray, spacing: tuple[float, ...]) -> dict | None:
    """Estimate shell boundaries from the radial intensity profiles of central slices."""
    middle = image.shape[0] // 2
    plane = np.median(image[middle - 2:middle + 3], axis=0)
    dy, dx = spacing[1:]
    y, x = coordinates(plane.shape, (dy, dx))
    # The known nominal ring outside 4.5 mm excludes high-contrast internal defects.
    shell = (plane > 0.88) & (np.hypot(y, x) > 4.5)
    points = np.argwhere(shell)
    if len(points) < 40:
        return None
    center_y, center_x = points.mean(axis=0)
    angles = np.linspace(0, 2 * np.pi, 144, endpoint=False)
    radius = np.arange(3.95, 7.3, 0.025, dtype=np.float32)
    sample_y = center_y + np.sin(angles[:, None]) * radius / dy
    sample_x = center_x + np.cos(angles[:, None]) * radius / dx
    rays = ndimage.map_coordinates(plane, [sample_y, sample_x], order=1, mode="constant", cval=0.025)
    active_wall = rays >= 0.86
    wall_end = np.where(active_wall, np.arange(len(radius)), -1).max(axis=1)
    wall_start = np.argmax(active_wall, axis=1)
    outer = (rays >= 0.615)
    outer_end = np.where(outer, np.arange(len(radius)), -1).max(axis=1)
    valid = (wall_end >= 0) & (wall_start > 0) & (outer_end >= wall_end) & (outer_end < len(radius) - 1)
    if np.count_nonzero(valid) < 0.80 * len(rays):
        return None
    inside = _crossing(radius, rays[valid], wall_start[valid] - 1, 0.86)
    outside = _crossing(radius, rays[valid], outer_end[valid], 0.615)
    return {
        "outer_equivalent_diameter_mm": float(2 * np.sqrt(np.mean(outside**2))),
        "radial_shell_thickness_mm": float(np.median(outside - inside)),
        "valid_rays": int(np.count_nonzero(valid)),
        "total_rays": int(len(rays)),
    }
