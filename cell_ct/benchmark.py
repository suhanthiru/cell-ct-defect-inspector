"""Validate operating points, then evaluate the untouched held-out phantoms."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.optimize import linear_sum_assignment

from .inspection import classical_scores, dimensions, equivalent_diameter, quality_gate, segment
from .learning import configure, learned_scores, load_model
from .phantoms import TEST_GROUPS, load_manifest, read_scan

MIN_IOU = 0.10
FP_BUDGET = 0.80
THRESHOLDS = (0.08, 0.12, 0.16, 0.22, 0.28, 0.34, 0.42, 0.50, 0.60, 0.70, 0.85, 0.94, 0.99)
MIN_VOLUMES = (0.15, 0.30, 0.50)


def _operating_rank(row: dict) -> tuple:
    return row["matched"], -row["false_positives"], row["voxel_dice"]


def count_matches(truth: np.ndarray, prediction: np.ndarray,
                  iou_threshold: float = MIN_IOU) -> dict:
    """One-to-one 3D component matching, preferring more valid matches."""
    n_truth, n_pred = int(truth.max()), int(prediction.max())
    counts = np.bincount((truth.astype(np.int32) * (n_pred + 1) + prediction).ravel(),
                         minlength=(n_truth + 1) * (n_pred + 1)).reshape(n_truth + 1, n_pred + 1)
    joint = counts[1:, 1:]
    total_truth, total_pred = counts[1:].sum(axis=1), counts[:, 1:].sum(axis=0)
    matches = []
    if n_truth and n_pred:
        union = total_truth[:, None] + total_pred[None, :] - joint
        iou = np.divide(joint, union, out=np.zeros_like(joint, dtype=float), where=union > 0)
        admissible = iou >= iou_threshold
        utility = admissible * (min(n_truth, n_pred) + 1 + iou)
        truth_ids, pred_ids = linear_sum_assignment(utility, maximize=True)
        matches = [{
            "truth_id": int(i + 1),
            "prediction_id": int(j + 1),
            "iou": float(iou[i, j]),
            "prediction_voxels": int(total_pred[j]),
        } for i, j in zip(truth_ids, pred_ids) if admissible[i, j]]
    return {
        "truth_count": n_truth,
        "predicted_count": n_pred,
        "tp": len(matches),
        "fp": n_pred - len(matches),
        "intersection": int(joint.sum()),
        "voxel_denominator": int(total_truth.sum() + total_pred.sum()),
        "matches": matches,
    }


def summarize(rows: list[dict]) -> dict:
    truth_total = sum(row["truth_count"] for row in rows)
    detected = sum(row["tp"] for row in rows)
    false = sum(row["fp"] for row in rows)
    denominator = sum(row["voxel_denominator"] for row in rows)
    return {
        "volumes": len(rows),
        "healthy_volumes": sum(row["truth_count"] == 0 for row in rows),
        "lesions": truth_total,
        "matched": detected,
        "false_positives": false,
        "lesion_recall": detected / max(truth_total, 1),
        "lesion_precision": detected / max(detected + false, 1),
        "false_positives_per_volume": false / max(len(rows), 1),
        "voxel_dice": 2 * sum(row["intersection"] for row in rows) / max(denominator, 1),
    }


def choose_operating_point(validation: list[tuple[np.ndarray, np.ndarray, tuple]]) -> tuple[dict, list]:
    curve = []
    for threshold in THRESHOLDS:
        for minimum in MIN_VOLUMES:
            measurements = [
                count_matches(truth, segment(scores, spacing, threshold, minimum))
                for truth, scores, spacing in validation
            ]
            curve.append({
                "threshold": threshold, "min_volume_mm3": minimum, **summarize(measurements),
            })
    candidates = [row for row in curve if row["false_positives_per_volume"] <= FP_BUDGET]
    if not candidates:
        raise RuntimeError("No candidate meets the predeclared validation false-positive budget")
    return max(candidates, key=_operating_rank), curve


def bootstrap_recall(rows: list[dict], seed: int, samples: int = 2500) -> list[float]:
    if not rows:
        return []
    rng = np.random.default_rng(seed)
    recalls = np.array([[row["tp"], row["truth_count"]] for row in rows], dtype=np.int32)
    ids = rng.integers(0, len(rows), size=(samples, len(rows)))
    replicate = recalls[ids].sum(axis=1)
    valid = replicate[:, 1] > 0
    return np.quantile(replicate[valid, 0] / replicate[valid, 1], [0.025, 0.975]).tolist()


def _lesion_breakdown(rows: list[dict]) -> dict:
    groups = {"kind": {}, "diameter": {}}
    for row in rows:
        for lesion in row["lesions"]:
            diam = lesion["analytic_equivalent_diameter_mm"]
            size = "below 1.5 mm" if diam < 1.5 else "at least 1.5 mm"
            for family, key in (("kind", lesion["kind"]), ("diameter", size)):
                counts = groups[family].setdefault(key, {"lesions": 0, "matched": 0})
                counts["lesions"] += 1
                counts["matched"] += int(lesion["matched"])
    return groups


def _cpu() -> str:
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        for line in proc.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _json(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def evaluate(path: Path, run: Path, threads: int) -> dict:
    manifest = load_manifest(path)
    if manifest["schema"] != 1:
        raise ValueError("Use projection-evaluate for the locked projection study")
    checkpoint = run / "model.pt"
    training = json.loads((run / "training.json").read_text())
    if (training["dataset_seed"], training["profile"]) != (manifest["seed"], manifest["profile"]):
        raise ValueError("Training metadata does not match the supplied data manifest")
    configure(training["torch_seed"], threads)
    model = load_model(checkpoint)
    def unet(image: np.ndarray, spacing: tuple) -> np.ndarray:
        return learned_scores(model, image, spacing)

    detectors = {"classical": classical_scores, "unet": unet}
    validation = [read_scan(path, case) for case in manifest["cases"] if case["split"] == "validation"]
    operating_points = {}
    curves = {}
    for name, detector in detectors.items():
        probability = [(scan.labels, detector(scan.image, scan.spacing), scan.spacing)
                       for scan in validation]
        operating_points[name], curves[name] = choose_operating_point(probability)
    # Diagnostic comparator uses the same frozen validation grid, without the FP cap.
    # It is evaluated independently and presented with its actual held-out FP rate.
    operating_points["classical-recall"] = max(curves["classical"], key=_operating_rank)
    detectors["classical-recall"] = classical_scores
    _json(run / "calibration.json", {
        "validation_fp_per_volume_budget": FP_BUDGET,
        "min_match_iou": MIN_IOU,
        "curve": curves,
        "operating_points": operating_points,
        "selection": {
            "classical": "max validation recall then minimum FP under the validation budget",
            "unet": "max validation recall then minimum FP under the validation budget",
            "classical-recall": "max validation recall then minimum FP without a validation budget",
        },
    })
    _json(run / "dataset-manifest.json", manifest)
    report = {
        "profile": manifest["profile"],
        "dataset_seed": manifest["seed"],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "machine": {
            "hardware": _cpu(), "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "torch_threads": threads,
        },
        "matching": {"rule": "max-cardinality one-to-one 3D IoU", "minimum_iou": MIN_IOU},
        "timing": "One warm pass over validation; wall time per test volume from detector to labels",
        "metrology": [],
        "detectors": {},
    }
    detail = []
    predictions = {}
    test = [case for case in manifest["cases"] if case["split"] == "test"]
    for case in test:
        scan = read_scan(path, case)
        quality = quality_gate(scan.image)
        measurement = dimensions(scan.image, scan.spacing) if quality["status"] == "pass" else None
        record = {"id": case["id"], "regime": case["regime"], "quality": quality,
                  "measurement": measurement}
        if measurement:
            record["outer_absolute_error_mm"] = abs(
                measurement["outer_equivalent_diameter_mm"] - scan.truth["outer_equivalent_diameter_mm"]
            )
            record["shell_absolute_error_mm"] = abs(
                measurement["radial_shell_thickness_mm"] - scan.truth["nominal_shell_thickness_mm"]
            )
        report["metrology"].append(record)
        for name, detector in detectors.items():
            setting = operating_points[name]
            start_ns = time.perf_counter_ns()
            score = detector(scan.image, scan.spacing)
            pred = segment(score, scan.spacing, setting["threshold"], setting["min_volume_mm3"])
            milliseconds = (time.perf_counter_ns() - start_ns) / 1_000_000
            evaluation = count_matches(scan.labels, pred)
            pairs = {match["truth_id"]: match for match in evaluation["matches"]}
            for lesion in scan.truth["lesions"]:
                if match := pairs.get(lesion["id"]):
                    diam = equivalent_diameter(match["prediction_voxels"], scan.spacing)
                    match["prediction_diameter_mm"] = diam
                    match["diameter_absolute_error_mm"] = abs(diam - lesion["analytic_equivalent_diameter_mm"])
            detail.append({"method": name, "id": case["id"], "regime": case["regime"],
                           "elapsed_ms": milliseconds, **evaluation,
                           "lesions": [{**lesion, "matched": lesion["id"] in pairs}
                                       for lesion in scan.truth["lesions"]]})
            predictions[f"{name}__{case['id']}"] = pred.astype(np.uint16)
    for name in detectors:
        rows = [row for row in detail if row["method"] == name]
        timings = [row["elapsed_ms"] for row in rows]
        diameter_errors = [match["diameter_absolute_error_mm"] for row in rows for match in row["matches"]]
        report["detectors"][name] = {
            "overall": summarize(rows),
            "recall_volume_bootstrap_95_percent": bootstrap_recall(rows, manifest["seed"]),
            "breakdown": {group: summarize([row for row in rows if row["regime"] == group])
                          for group in TEST_GROUPS},
            "lesion_breakdown": _lesion_breakdown(rows),
            "p50_ms": float(np.median(timings)),
            "p95_ms": float(np.quantile(timings, 0.95)),
            "matched_lesion_diameter_mae_mm": float(np.mean(diameter_errors)) if diameter_errors else None,
        }
    too_noisy = sum(row["quality"]["status"] == "review" for row in report["metrology"])
    measured = [row for row in report["metrology"] if row["measurement"]]
    report["metrology_summary"] = {
        "total": len(test),
        "quality_rejected": too_noisy,
        "measurement_coverage": len(measured),
        "outer_equivalent_diameter_mae_mm": (
            float(np.mean([row["outer_absolute_error_mm"] for row in measured])) if measured else None
        ),
        "radial_shell_thickness_mae_mm": (
            float(np.mean([row["shell_absolute_error_mm"] for row in measured])) if measured else None
        ),
    }
    _json(run / "benchmark.json", report)
    _json(run / "per-volume.json", detail)
    fields = ("method", "id", "regime", "truth_count", "predicted_count", "tp", "fp",
              "intersection", "voxel_denominator", "elapsed_ms")
    with (run / "per-volume.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(detail)
    np.savez_compressed(run / "prediction-masks.npz", **predictions)
    print(json.dumps({
        "detectors": {name: {**value["overall"], "p50_ms": value["p50_ms"], "p95_ms": value["p95_ms"]}
                      for name, value in report["detectors"].items()},
        "metrology": report["metrology_summary"],
    }, indent=2))
    return report
