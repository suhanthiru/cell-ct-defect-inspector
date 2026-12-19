# Benchmark results

The full CPU study trained on **120 synthetic CT-like volumes** and used another 32 to choose the checkpoint and operating points. The final split contained **96 held-out volumes and 84 labeled defects**, with 24 healthy cases. Every regime had 24 volumes, 21 defects and six healthy cases. The model, scores and thresholds used no test labels before evaluation. The classical diagnostics share a validation grid and differ only in the threshold selection rule.

## Detection

| Frozen validation setting | Validation matches | Validation FP / volume | Test matches | Test FP / volume | Test Dice | Test precision |
|---|---:|---:|---:|---:|---:|---:|
| 2.5D U-Net, constrained | 27 / 28 | 0.094 | **80 / 84** | **1.67** | 0.581 | 0.333 |
| Classical, max recall | 18 / 28 | 1.188 | **48 / 84** | **1.74** | 0.132 | 0.223 |
| Classical, constrained | 0 / 28 | 0.000 | **0 / 84** | **0.00** | 0.000 | — |

Constrained selection maximized matched lesions over a fixed validation grid subject to at most 0.80 FP/volume, then minimized false positives at a tie. The maximum-recall classical diagnostic was selected from the very same grid with no FP budget. The held-out FP rates are observed results. The preset budget applied only to validation. The constrained classical point returned no indications and yields undefined precision. The max-recall classical operating point gives a meaningful comparator with a similar observed false-positive burden, though the points were not matched for test FP rate.

| Regime | U-Net matches | U-Net FP | U-Net FP / volume |
|---|---:|---:|---:|
| Reference | 21 / 21 | 3 | 0.125 |
| Geometry shift | 20 / 21 | 3 | 0.125 |
| Artifact shift | 19 / 21 | 86 | 3.583 |
| Combined shift | 20 / 21 | 68 | 2.833 |

The U-Net matched all 28 labeled voids and all 28 inclusions. It detected 24 of 28 layer offsets. All four missed defects had equivalent analytic diameters near 1 mm. It matched 22 of 26 defects below 1.5 mm and 58 of 58 at or above that size. Recall was 95.2%, with a 90.1% to 98.9% volume-bootstrap interval using 2,500 seeded resamples. Predicted components were matched to ground-truth components one-to-one at 3D IoU ≥ 0.10. The relatively permissive match indicates localization. The separate voxel Dice measures overlap.

A representative failure is `test-artifact-shift-021`. This case has a 1.063 mm analytic-equivalent layer offset that the U-Net missed, with eight unmatched predicted components. The documented artifact recipe includes stronger blur, rings, streaks and noise. Their combination is a plausible source of the false positives and the lost small-defect contrast. This run does not isolate any one artifact as causal. Detection performance of the ready-to-run demo must not be extrapolated to real CT data or real battery-cell qualification.

![A held-out axial slice with a missed layer offset](evidence/study/artifact-shift-failure.png)

## Metrology and timing

| Measurement | MAE | Population |
|---|---:|---|
| Equivalent outer diameter | 0.01660 mm | 96 quality-passing volumes with a usable measurement |
| Radial shell thickness | 0.01753 mm | 96 quality-passing volumes with a usable measurement |
| U-Net defect equivalent diameter | 0.16640 mm | 80 matched components only |
| Classical max-recall defect equivalent diameter | 0.20189 mm | 48 matched components only |

The can measurements use intensity-derived radial boundaries rather than a ground-truth mask. The absolute errors are relative to noiseless parametric dimensions, with a centered fixture and a known intensity convention. These sub-voxel aggregate errors on smooth shapes do not demonstrate resolution at that scale. The deliberately poor demo fixture was correctly routed to review and had no measurement issued. It is separate from the study and is not included in the 96 measurements or their error totals.

| Inference and postprocessing, CPU | p50 | p95 |
|---|---:|---:|
| U-Net | 63.6 ms | 137.0 ms |
| Classical max recall | 6.1 ms | 13.3 ms |
| Classical constrained | 5.6 ms | 11.2 ms |

Wall times cover one warmed detector and component pass per test volume. File I/O, web requests, display, and metrology are outside those timings. The host was an Intel Xeon Platinum 8573C on Linux x86_64 with Python 3.12.16, PyTorch 2.8.0+cpu, SciPy 1.17.0 and NumPy 2.3.5. The shared host was configured for two PyTorch threads and one OpenBLAS thread. Timings are machine and workload dependent.

## Reproduction and artifacts

The dataset seed was 43117 and the training seed was 81343. The best validation Dice was 0.854 at epoch 14 of 14. The checkpoint contains a 13,809-parameter model.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m cell_ct generate --profile study --seed 43117 --data data/study
python -m cell_ct train --data data/study --run runs/study --epochs 14 --seed 81343 --threads 2
python -m cell_ct evaluate --data data/study --run runs/study --threads 2
python -m unittest discover -s tests -v
```

- [Manifest](evidence/study/dataset-manifest.json) contains scan recipe parameters, spacing, defect truth and split.
- [Training history](evidence/study/training.json) and [calibration](evidence/study/calibration.json) provide checkpoint selection, the complete validation grid, and the three frozen operating points.
- [Benchmark](evidence/study/benchmark.json) contains aggregate metrics, conditional errors and each metrology result.
- [Per-volume CSV](evidence/study/per-volume.csv), [detailed matching](evidence/study/per-volume.json) and [label masks](evidence/study/prediction-masks.npz) retain inputs to the results.
- [Smoke training](evidence/smoke/training.json) and [smoke benchmark](evidence/smoke/benchmark.json) document the short functional run. Its untrained-quality U-Net detected no lesions. The study was the meaningful model evaluation.

The Python suite passed 15 tests covering split leakage, repeatability, anisotropic metrology, component matching, API upload validation, and quality rejection. A real headless Chromium session passed its review workflow and mobile layout checks. See the [defective-scan capture](evidence/study/demo-defective.png) and [poor-acquisition capture](evidence/study/demo-review.png). The asset upload accepts a limited normalized NPZ fixture format. This study does not use real cells or real scanner images.

An independent evaluation regenerated all 248 volumes in a fresh directory and reused the bundled checkpoint. The manifest, selected settings, all 288 prediction masks, aggregate detection metrics, and metrology errors matched exactly. Inference wall times varied when rerun.
