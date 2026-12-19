# Projection and robustness study

The new detector found **84 of 84 defects** across **96 fresh synthetic volumes**. The frozen original detector found **81 of 84**. The new detector produced **73 false indications vs. 94**, a **22.3% reduction**. All 48 projection-derived test volumes were reconstructed through a Beer–Lambert forward model, Poisson photon sampling and filtered backprojection.

| Synthetic test regime | Original matched | Mixed-acquisition matched | Original FP / volume | Mixed-acquisition FP / volume |
|---|---:|---:|---:|---:|
| Image-space reference | 20 / 21 | 21 / 21 | 0.083 | 0.125 |
| Image-space artifact shift | 20 / 21 | 21 / 21 | 3.708 | 2.667 |
| FBP reference | 21 / 21 | 21 / 21 | 0.000 | 0.000 |
| FBP low dose and fewer views | 20 / 21 | 21 / 21 | 0.125 | 0.250 |
| **All volumes** | **81 / 84** | **84 / 84** | **0.979** | **0.760** |

The new model's precision was **53.5%** compared with **46.3%** for the original. Paired resampling within regimes gives a 95% interval of **−0.438 to −0.010 FP/volume** for the new-minus-original difference. The corresponding recall interval is **0.0 to +8.1 percentage points**. The perfect observed match count is local to the benchmark and the one-to-one 3D IoU ≥ 0.10 criterion. Aggregate segmentation Dice fell from **0.725 to 0.677**. The largest improvement was fewer false indications in the image-space artifact shift. Sparse-view FBP had fewer misses and three more false positives, for six total.

The mixed-acquisition model used 120 training geometries and 42 separate geometries for checkpoint selection. The final epoch was **16**, with validation Dice **0.686**. A further 64 fixtures set the final component threshold and intervals. At the frozen point the new model matched **56 of 56 calibration lesions** with **12 false positives in 64 volumes**, or **0.188 per volume**. The held-out profile and detector thresholds were locked before test acquisition. [Predeclared phases and protocol](projection-protocol.md) · [Frozen weights and operating-point identities](evidence/projection-study/freeze.json)

## Why projection matters

The first study generated appearance and artifacts directly in image space. The added path separates the material geometry, line-integral forward model, photon counts and reconstruction. It can vary view counts and photon dose independently. For a 4 mm radius disk with attenuation 0.1 mm⁻¹, the median central ray integral was **0.798** against the analytic value **0.800**. Average interior reconstructed attenuation was **0.0988 mm⁻¹**. This verifies scale and geometry in an analytic fixture. An actual scanner has effects this simulation omits, including scatter, beam hardening and system calibration.

## Dimensional qualification

| Domain | Readable cases | Diameter MAE | Shell MAE |
|---|---:|---:|---:|
| Image-space | 48 / 48 | 0.0146 mm | 0.0189 mm |
| Forward-projected and reconstructed | 48 / 48 | 0.0363 mm | 0.0158 mm |

Twenty-four independent repeat exposures kept every sampled scanner setting and the geometry fixed and resampled only the photons. The **95th percentile absolute difference** was **0.0053 mm for outer diameter** and **0.0073 mm for shell thickness**. That is synthetic repeat-exposure precision under fixed settings. It does not measure physical scanner repeatability or accuracy.

The absolute-error radius for the nominal 90% FBP calibration interval was **0.0422 mm** for outer diameter and **0.0285 mm** for shell thickness. Held-out FBP coverage was **35 / 48** and **40 / 48**, respectively. Diameter coverage was **23 / 24** under reference FBP and **12 / 24** under sparse/low-dose FBP. The nominal interval understates diameter uncertainty under that shift. The app exposes calibrated interval width for known synthetic acquisition recipes. It withholds measurements when an additional deliberately low-dose fixture fails its acquisition check.

![Running projection fixture with indications and calibrated dimensional half-widths](evidence/projection-study/projection-inspection.png)

## Reproduction and evidence

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m cell_ct projection-development
python -m cell_ct train --data data/projection-development --run runs/projection --epochs 16 --seed 51013 --threads 2
python -m cell_ct projection-freeze
python -m cell_ct projection-evaluate
python -m cell_ct serve --run evidence/projection-study
```

The first study remains available independently. For the new study, a two-thread CPU run of development generation and model training completed in about **210 seconds**. Inference plus 3D component processing saw median **86.8 ms** for the original model and **179.3 ms** for the two-orientation model on the shared Xeon Platinum 8573C. File I/O, projection/reconstruction, and web visualization are outside the detector timing.

- [Development manifest](evidence/projection-study/development-manifest.json) separates training, checkpoint selection and calibration. [Test manifest](evidence/projection-study/test-manifest.json) records the independent holdout and every acquisition recipe.
- [Training history](evidence/projection-study/training.json) and [calibration curves](evidence/projection-study/calibration.json) retain checkpoint selection, grid results and fitted settings.
- [Aggregate benchmark](evidence/projection-study/benchmark.json), [per-volume CSV](evidence/projection-study/per-volume.csv), [component matches](evidence/projection-study/per-volume.json), and [prediction labels](evidence/projection-study/prediction-masks.npz) support the comparison.
- [Repeat-exposure measurements](evidence/projection-study/repeatability.json) retain both estimates for every pair.
- [Quality hold in the app](evidence/projection-study/projection-quality-hold.png) shows the projection fixture withheld when acquisition noise exceeds the gate.

Seven focused tests verify the analytic line integral, reconstructed attenuation, valid repeat exposures, fixture quality, split isolation, the checkpoint guard, and the interval statistic. A headless Chromium test verified the new viewer with both detector settings and the low-dose hold.

A fresh held-out acquisition from the saved lock reproduced the test manifest, all 192 detector masks, detector metrics, paired bootstrap intervals and repeat-exposure measurements exactly. Wall times were measured separately on each run.
