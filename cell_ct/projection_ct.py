"""Independent monoenergetic parallel-beam acquisition and filtered backprojection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .phantoms import Phantom, Scan, coordinates, material_volume

AIR = 0.025
ATTENUATION_MM = 0.14
PROJECTION_PROFILES = {
    # View count (inclusive), photons before attenuation, residual gain error, center offset.
    "projection-dense": ((60, 76), (14_000, 25_000), (0.001, 0.004), (0.0, 0.05)),
    "projection-medium": ((49, 58), (8_000, 13_000), (0.002, 0.006), (0.02, 0.10)),
    "projection-sparse": ((34, 44), (4_500, 7_800), (0.004, 0.009), (0.04, 0.16)),
    "projection-poor": ((15, 19), (85, 145), (0.014, 0.020), (0.20, 0.32)),
}


@dataclass(frozen=True)
class Geometry:
    angles_rad: np.ndarray
    detector_spacing_mm: float
    detector_bins: int

    @property
    def center(self) -> float:
        return (self.detector_bins - 1) / 2


def make_geometry(shape_yx: tuple[int, int], spacing_yx: tuple[float, float],
                  views: int, angle_offset: float = 0.0) -> Geometry:
    step = float(min(spacing_yx))
    extent = float(np.hypot(*(length * scale for length, scale in zip(shape_yx, spacing_yx))))
    bins = int(np.ceil(extent / step)) | 1
    return Geometry(np.linspace(angle_offset, np.pi + angle_offset, views, endpoint=False), step, bins)


def forward_project(mu_per_mm: np.ndarray, spacing_yx: tuple[float, float],
                    geometry: Geometry) -> np.ndarray:
    """Integrate a nonnegative, piecewise-interpolated attenuation map along rays."""
    depth, height, width = mu_per_mm.shape
    dy, dx = spacing_yx
    step, bins, center = geometry.detector_spacing_mm, geometry.detector_bins, geometry.center
    projections = np.empty((depth, len(geometry.angles_rad), bins), dtype=np.float32)
    target_center = np.array([0.0, (height - 1) / 2, (width - 1) / 2])
    origin = np.array([0.0, center, center])
    for index, angle in enumerate(geometry.angles_rad):
        c, s = np.cos(angle), np.sin(angle)
        # Columns map output ray depth and detector position, in physical mm, to source indices.
        matrix = np.array([[1, 0, 0], [0, c * step / dy, s * step / dy],
                           [0, -s * step / dx, c * step / dx]])
        ray_samples = ndimage.affine_transform(
            mu_per_mm, matrix, offset=target_center - matrix @ origin,
            output_shape=(depth, bins, bins), order=1, prefilter=False,
        )
        projections[:, index] = ray_samples.sum(axis=1) * step
    return projections


def backproject(projections: np.ndarray, geometry: Geometry, output_shape: tuple[int, int],
                spacing_yx: tuple[float, float], filter_mm: float = 0.10) -> np.ndarray:
    """Invert uniformly sampled projections with a Gaussian-apodized Fourier ramp."""
    depth, views, bins = projections.shape
    if (views, bins) != (len(geometry.angles_rad), geometry.detector_bins):
        raise ValueError("Sinogram does not match acquisition geometry")
    padded = 2 ** int(np.ceil(np.log2(2 * bins)))
    frequency = np.fft.rfftfreq(padded, d=geometry.detector_spacing_mm)
    ramp = frequency * np.exp(-0.5 * (2 * np.pi * filter_mm * frequency) ** 2)
    filtered = np.fft.irfft(np.fft.rfft(projections, n=padded, axis=-1) * ramp, axis=-1)[..., :bins]
    y, x = coordinates(output_shape, spacing_yx)
    result = np.zeros((depth, *output_shape), dtype=np.float32)
    for angle_index, angle in enumerate(geometry.angles_rad):
        sample_index = (np.cos(angle) * x + np.sin(angle) * y) / geometry.detector_spacing_mm + geometry.center
        lower = np.floor(sample_index).astype(np.int32).clip(0, bins - 2)
        fraction = (sample_index - lower).clip(0, 1)
        line = filtered[:, angle_index]
        result += line[:, lower] * (1 - fraction) + line[:, lower + 1] * fraction
    return result * (np.pi / views)


def simulate_projection(clean: Scan, profile: str, rng: np.random.Generator,
                        photon_rng: np.random.Generator | None = None) -> Scan:
    view_range, flux_range, gain_range, offset_range = PROJECTION_PROFILES[profile]
    views = int(rng.integers(view_range[0], view_range[1] + 1))
    flux = int(rng.integers(flux_range[0], flux_range[1] + 1))
    gain_sigma = float(rng.uniform(*gain_range))
    center_offset = float(rng.uniform(*offset_range) * rng.choice([-1, 1]))
    geometry = make_geometry(clean.image.shape[1:], clean.spacing[1:], views, float(rng.uniform(0, np.pi / views)))
    attenuation = np.maximum(clean.image - AIR, 0) * ATTENUATION_MM
    line_integrals = forward_project(attenuation, clean.spacing[1:], geometry)
    ideal_transmission = np.exp(-line_integrals)
    ideal_transmission = ndimage.gaussian_filter1d(ideal_transmission, sigma=0.33, axis=-1)
    ideal_transmission = ndimage.shift(
        ideal_transmission, (0, 0, center_offset / geometry.detector_spacing_mm),
        order=1, mode="nearest", prefilter=False,
    )
    residual_detector_gain = rng.normal(0, gain_sigma, geometry.detector_bins)
    incident = flux * (1 + residual_detector_gain[None, None, :])
    effective_photon_rng = rng if photon_rng is None else photon_rng
    measured = effective_photon_rng.poisson(incident * ideal_transmission)
    sinogram = -np.log(np.maximum(measured, 1) / flux)
    reconstruction = backproject(sinogram, geometry, clean.image.shape[1:], clean.spacing[1:])
    image = np.clip(reconstruction / ATTENUATION_MM + AIR, -0.35, 1.65)
    parameters = {
        "model": "beer-lambert-poisson-parallel-beam-fbp",
        "projection_views": views,
        "incident_photons_per_bin": flux,
        "detector_gain_sigma": round(gain_sigma, 7),
        "detector_center_offset_mm": round(center_offset, 7),
        "detector_spacing_mm": geometry.detector_spacing_mm,
        "detector_bins": geometry.detector_bins,
        "angle_offset_rad": round(float(geometry.angles_rad[0]), 7),
        "reconstruction_filter_mm": 0.10,
    }
    return Scan(image.astype(np.float32), clean.labels, clean.spacing,
                {**clean.truth, "artifact": parameters})


def render_projection(case: Phantom, exposure_seed: int | None = None) -> Scan:
    clean = material_volume(case, np.random.default_rng(case.seed))
    geometry_rng = np.random.default_rng(case.seed ^ 0x89D1D64F)
    photon_rng = None if exposure_seed is None else np.random.default_rng(exposure_seed)
    return simulate_projection(clean, case.artifact, geometry_rng, photon_rng)
