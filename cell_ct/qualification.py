"""Freeze the mixed-acquisition detector and independently evaluate its successor."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .benchmark import _cpu, count_matches, summarize
from .inspection import dimensions, quality_gate, segment
from .learning import UNet, configure, learned_scores, load_model
from .phantoms import Phantom, Scan, load_manifest, read_scan
from .projection_ct import render_projection
from .projection_protocol import SCHEMA, TEST_GROUPS, save_projection_data

CAP = 0.80
GROUP_CAP = 1.25
COVERAGE = 0.90
THRESHOLDS = (0.12, 0.20, 0.28, 0.36, 0.44, 0.52, 0.60, 0.70, 0.80, 0.90, 0.96, 0.99, 0.9999)
MIN_VOLUMES = (0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
DIMENSIONS = {
    "diameter": ("outer_equivalent_diameter_mm", "outer_equivalent_diameter_mm"),
    "shell": ("radial_shell_thickness_mm", "nominal_shell_thickness_mm"),
}


def qualified_scores(model: UNet, scan: Scan) -> np.ndarray:
    direct = learned_scores(model, scan.image, scan.spacing)
    rotated = learned_scores(model, np.flip(scan.image, axis=(1, 2)), scan.spacing)
    return 0.5 * (direct + np.flip(rotated, axis=(1, 2)))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_json(path: Path, record: dict | list) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _domain(case: dict) -> str:
    return "fbp" if case["artifact"].startswith("projection-") else "image"


def _measurement(scan: Scan) -> dict:
    decision = quality_gate(scan.image)
    measured = dimensions(scan.image, scan.spacing) if decision["status"] == "pass" else None
    return {"quality": decision, "measured": measured, "errors": {
        metric: abs(measured[fields[0]] - scan.truth[fields[1]])
        for metric, fields in DIMENSIONS.items()
    } if measured else {}}


def error_half_width(errors: list[float], coverage: float = COVERAGE) -> float:
    rank = math.ceil((len(errors) + 1) * coverage)
    if not 1 <= rank <= len(errors):
        raise ValueError("Too few independent calibration phantoms for the requested interval")
    return float(np.partition(errors, rank - 1)[rank - 1])


def _metric(rows: list[dict]) -> dict:
    return {"overall": summarize(rows), "by_regime": {
        name: summarize([row for row in rows if row["regime"] == name]) for name in TEST_GROUPS
    }}


def _operating_point(scored: list[tuple[str, Scan, np.ndarray]]) -> tuple[dict, list]:
    curve = []
    for threshold in THRESHOLDS:
        for minimum in MIN_VOLUMES:
            rows = [{"regime": group, **count_matches(
                scan.labels, segment(score, scan.spacing, threshold, minimum)
            )} for group, scan, score in scored]
            curve.append({"threshold": threshold, "min_volume_mm3": minimum, **_metric(rows)})
    eligible = [row for row in curve if (
        row["overall"]["false_positives_per_volume"] <= CAP
        and all(result["false_positives_per_volume"] <= GROUP_CAP for result in row["by_regime"].values())
    )]
    if not eligible:
        raise ValueError("No operating point met the declared calibration FP budgets")
    return max(eligible, key=lambda row: (
        row["overall"]["matched"], -row["overall"]["false_positives"], row["overall"]["voxel_dice"]
    )), curve


def freeze(development: Path, run: Path, legacy: Path, threads: int) -> dict:
    lock = run / "freeze.json"
    if lock.exists():
        raise ValueError("This run already has a frozen operating point")
    manifest = load_manifest(development)
    training = _read_json(run / "training.json")
    if (manifest["schema"], manifest["stage"]) != (SCHEMA, "development"):
        raise ValueError("A projection development manifest is required")
    if (training["profile"], training["dataset_seed"]) != (manifest["profile"], manifest["seed"]):
        raise ValueError("Training metadata does not match development fixtures")
    configure(training["torch_seed"], threads)
    model = load_model(run / "model.pt")
    original = _read_json(legacy / "calibration.json")["operating_points"]["unet"]
    scored = []
    errors = {"image": {key: [] for key in DIMENSIONS}, "fbp": {key: [] for key in DIMENSIONS}}
    for case in manifest["cases"]:
        if case["split"] != "calibration":
            continue
        scan = read_scan(development, case)
        scored.append((case["regime"], scan, qualified_scores(model, scan)))
        measurement = _measurement(scan)
        for metric, error in measurement["errors"].items():
            errors[_domain(case)][metric].append(error)
    choice, curve = _operating_point(scored)
    widths = {domain: {metric: {
        "calibration_n": len(values), "half_width_mm": error_half_width(values)
    } for metric, values in dimensions_errors.items()} for domain, dimensions_errors in errors.items()}
    setting = {
        "schema": SCHEMA, "dataset_seed": manifest["seed"], "calibration_cases": len(scored),
        "development_manifest_sha256": _sha(development / "manifest.json"),
        "new_weights_sha256": _sha(run / "model.pt"), "legacy_weights_sha256": _sha(legacy / "model.pt"),
        "legacy_calibration_sha256": _sha(legacy / "calibration.json"),
        "validation_fp_budgets": {"overall_per_volume": CAP, "per_regime_per_volume": GROUP_CAP},
        "operating_points": {"unet": choice, "legacy-unet": original},
        "metrology_interval_nominal_coverage": COVERAGE, "metrology_intervals": widths,
    }
    _write_json(run / "calibration.json", {
        "curve": curve, "operating_points": setting["operating_points"],
        "metrology_intervals": widths, "validation_fp_budgets": setting["validation_fp_budgets"],
    })
    _write_json(lock, setting)
    print(f"Frozen calibration: {choice['overall']['matched']} / {choice['overall']['lesions']} "
          f"at {choice['overall']['false_positives_per_volume']:.3f} FP / volume", flush=True)
    return setting


def _bootstrap(rows: list[dict], seed: int, repetitions: int = 2500) -> dict:
    rng = np.random.default_rng(seed)
    draw = np.zeros((repetitions, 3))
    for group in TEST_GROUPS:
        values = np.array([(row["qualified"]["tp"] - row["legacy"]["tp"],
                            row["qualified"]["fp"] - row["legacy"]["fp"],
                            row["qualified"]["truth_count"])
                           for row in rows if row["regime"] == group])
        sample = rng.integers(0, len(values), size=(repetitions, len(values)))
        draw += values[sample].sum(axis=1)
    return {
        "recall_change_ci_95": np.quantile(draw[:, 0] / np.maximum(1, draw[:, 2]), (0.025, 0.975)).tolist(),
        "fp_per_volume_change_ci_95": np.quantile(draw[:, 1] / len(rows), (0.025, 0.975)).tolist(),
    }


def _measurement_summary(rows: list[dict], interval: dict) -> dict:
    output = {}
    for domain in ("image", "fbp"):
        selected = [row for row in rows if row["domain"] == domain]
        measured = [row["measurement"]["errors"] for row in selected if row["measurement"]["errors"]]
        output[domain] = {"volumes": len(selected), "measured": len(measured), "metrics": {}}
        for metric in DIMENSIONS:
            errors = [point[metric] for point in measured]
            width = interval[domain][metric]["half_width_mm"]
            output[domain]["metrics"][metric] = {
                "mae_mm": float(np.mean(errors)) if errors else None,
                "half_width_mm": width,
                "covered": sum(error <= width for error in errors),
                "measured": len(errors),
            }
    output["by_regime"] = {}
    for regime in TEST_GROUPS:
        selected = [row for row in rows if row["regime"] == regime]
        domain = selected[0]["domain"]
        errors = [row["measurement"]["errors"] for row in selected if row["measurement"]["errors"]]
        output["by_regime"][regime] = {"volumes": len(selected), "measured": len(errors), "metrics": {
            metric: {
                "mae_mm": float(np.mean([row[metric] for row in errors])) if errors else None,
                "covered": sum(row[metric] <= interval[domain][metric]["half_width_mm"] for row in errors),
            } for metric in DIMENSIONS
        }}
    return output


def _difference_summary(values: list[float]) -> dict:
    if not values:
        return {"accepted_pairs": 0}
    bias = float(np.mean(values))
    deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {
        "accepted_pairs": len(values), "median_absolute_difference_mm": float(np.median(np.abs(values))),
        "p95_absolute_difference_mm": float(np.quantile(np.abs(values), 0.95)),
        "mean_difference_mm": bias, "repeatability_limits_mm": [bias - 1.96 * deviation, bias + 1.96 * deviation],
    }


def evaluate(test: Path, run: Path, legacy: Path, threads: int) -> dict:
    lock = _read_json(run / "freeze.json")
    if lock["schema"] != SCHEMA or (
        lock["new_weights_sha256"], lock["legacy_weights_sha256"], lock["legacy_calibration_sha256"]
    ) != (_sha(run / "model.pt"), _sha(legacy / "model.pt"), _sha(legacy / "calibration.json")):
        raise ValueError("A checkpoint or operating point changed after the freeze")
    if not (test / "manifest.json").exists():
        save_projection_data(test, "test", lock["dataset_seed"])
    manifest = load_manifest(test)
    if (manifest["stage"], manifest["seed"]) != ("test", lock["dataset_seed"]):
        raise ValueError("The held-out manifest does not match the freeze")
    configure(0, threads)
    model = load_model(run / "model.pt")
    baseline = load_model(legacy / "model.pt")
    legacy_terms = lock["operating_points"]["legacy-unet"]
    qualified_terms = lock["operating_points"]["unet"]
    detail = []
    predictions = {}
    repeat = []
    repeated_by_group = {"fbp-reference": 0, "fbp-low-dose": 0}
    # Warm both scorers on a demonstration volume, not a selected held-out case.
    from .projection_protocol import DEMO_PROJECTIONS
    example = render_projection(DEMO_PROJECTIONS["projection"])
    learned_scores(baseline, example.image, example.spacing)
    qualified_scores(model, example)
    for case in manifest["cases"]:
        scan = read_scan(test, case)
        start = time.perf_counter_ns()
        legacy_scores = learned_scores(baseline, scan.image, scan.spacing)
        old = segment(legacy_scores, scan.spacing, legacy_terms["threshold"], legacy_terms["min_volume_mm3"])
        legacy_ms = (time.perf_counter_ns() - start) / 1_000_000
        start = time.perf_counter_ns()
        improved_scores = qualified_scores(model, scan)
        new = segment(improved_scores, scan.spacing, qualified_terms["threshold"], qualified_terms["min_volume_mm3"])
        new_ms = (time.perf_counter_ns() - start) / 1_000_000
        measurements = _measurement(scan)
        detail.append({
            "id": case["id"], "regime": case["regime"], "domain": _domain(case),
            "legacy": count_matches(scan.labels, old), "qualified": count_matches(scan.labels, new),
            "legacy_ms": legacy_ms, "qualified_ms": new_ms, "measurement": measurements,
        })
        predictions[f"legacy__{case['id']}"] = old.astype(np.uint16)
        predictions[f"qualified__{case['id']}"] = new.astype(np.uint16)
        if case["regime"] in repeated_by_group and repeated_by_group[case["regime"]] < 12:
            repeated_by_group[case["regime"]] += 1
            phantom = Phantom(**{key: case[key] for key in Phantom.__dataclass_fields__})
            repeated = _measurement(render_projection(phantom, exposure_seed=case["seed"] ^ 0x70943))
            measures = measurements["measured"], repeated["measured"]
            differences = {
                metric: measures[1][fields[0]] - measures[0][fields[0]]
                for metric, fields in DIMENSIONS.items()
            } if all(measures) else {}
            repeat.append({"id": case["id"], "regime": case["regime"], "first": measures[0],
                           "second": measures[1], "differences_mm": differences})
    result = {
        "schema": SCHEMA, "dataset_seed": manifest["seed"], "freeze_sha256": _sha(run / "freeze.json"),
        "cpu": _cpu(), "threads": threads,
        "detectors": {name: {
            **_metric([{**row[name], "regime": row["regime"]} for row in detail]),
            "p50_ms": float(np.median([row[f"{name}_ms"] for row in detail])),
            "p95_ms": float(np.quantile([row[f"{name}_ms"] for row in detail], 0.95)),
        } for name in ("legacy", "qualified")},
        "paired_bootstrap": _bootstrap(detail, manifest["seed"]),
        "metrology": _measurement_summary(detail, lock["metrology_intervals"]),
        "repeatability": {
            "scheduled_pairs": len(repeat),
            "statistics": {key: _difference_summary([row["differences_mm"][key]
                                                   for row in repeat if row["differences_mm"]])
                           for key in DIMENSIONS},
        },
    }
    _write_json(run / "benchmark.json", result)
    _write_json(run / "test-manifest.json", manifest)
    _write_json(run / "per-volume.json", detail)
    _write_json(run / "repeatability.json", repeat)
    with (run / "per-volume.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        counts = ("truth_count", "predicted_count", "tp", "fp", "intersection", "voxel_denominator")
        writer.writerow(("method", "id", "regime", "inference_ms", *counts))
        for row in detail:
            for key in ("legacy", "qualified"):
                writer.writerow((key, row["id"], row["regime"], row[f"{key}_ms"],
                                 *(row[key][field] for field in counts)))
    np.savez_compressed(run / "prediction-masks.npz", **predictions)
    print(json.dumps(result, indent=2))
    return result
