# Cell CT Defect Inspector

A reproducible battery inspection project with a FastAPI review tool, 2.5D PyTorch defect segmentation, and separate dimensional checks on one public XCT specimen. The simulated detection studies use both image-space artifacts and a monoenergetic forward-projection and filtered-backprojection path.

## Latest validation

- **Synthetic defects.** On 96 fresh holdout volumes, the mixed-acquisition model matched 84 of 84 lesions versus 81 of 84 for the frozen original model. False positives fell from 94 to 73 across the same scans. Each model ran at its frozen operating point. The reconstruction-only subgroup gained one detection and three false positives. [Projection benchmark and limitations](projection-results.md)
- **Real-scan metrology.** A separate barrel check measured 14 of 20 sampled slices from one public cell XCT specimen and held six slices whose walls could not be measured reliably. Median estimated wall thickness was 0.269 mm. The largest diameter span across three intensity thresholds was 0.0085 mm. [Public XCT protocol, data attribution and results](evidence/public-xct/)

## Original synthetic benchmark

| Detector | Held-out lesions found | False positives per volume | Voxel Dice |
|---|---:|---:|---:|
| 2.5D U-Net | 80 / 84 | 1.67 | 0.581 |
| Classical, maximum validation recall | 48 / 84 | 1.74 | 0.132 |
| Classical, validation FP cap | 0 / 84 | 0.00 | 0.000 |

The study used 96 held-out volumes, including 24 healthy fixtures and three geometry or acquisition shifts. The learned detector matched 95.2% of labeled defects at its frozen validation setting. Its false positives increased from 0.125 per volume on reference cases to 3.58 under the artifact-only shift. The synthetic outer-diameter and shell-thickness MAEs were 0.017 mm and 0.018 mm on the 96 quality-passing test volumes.

[Benchmark protocol, full results and limitations](benchmark-summary.md) · [Per-volume results](evidence/study/per-volume.csv)

![Defective synthetic scan and the model overlay in the running inspector](evidence/study/demo-defective.png)

## Run the review tool

Python 3.11 or 3.12 on Linux or WSL is recommended. The bundled checkpoint and validated operating points are small. The demo requires no data download or training after installing the packages.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -e '.[test]'
python -m cell_ct serve --run evidence/projection-study
```

Open [the local viewer](http://127.0.0.1:8765). Choose a defective, healthy, or poor-acquisition fixture. Switch between axial, coronal, and sagittal planes and compare the original scan against predictions or the synthetic labels. An indication jumps to its axial slice. The deliberately poor fixture triggers a quality hold and suppresses measurements and predictions. A local API explorer is available at [`/docs`](http://127.0.0.1:8765/docs).

For an imported synthetic fixture, pass an NPZ with exactly two float arrays. Use `image` in Z/Y/X order, with the same normalized attenuation-like intensity convention as the generator, plus `spacing` containing three voxel sizes in mm. The viewer assumes a centered cylindrical cell and rejects invalid arrays. From a generated case, make one as follows.

```python
from pathlib import Path

import numpy as np

from cell_ct.phantoms import load_manifest, read_scan

root = Path("data/smoke")
case = load_manifest(root)["cases"][0]
scan = read_scan(root, case)
np.savez_compressed("fixture.npz", image=scan.image, spacing=np.array(scan.spacing))
```

## Reproduce the study

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m cell_ct generate --profile study --data data/study
python -m cell_ct train --data data/study --run runs/study --epochs 14 --threads 2
python -m cell_ct evaluate --data data/study --run runs/study --threads 2
python -m unittest discover -s tests -v
```

Use `--profile smoke` and the default paths with four training epochs for a shorter pipeline check. The compact U-Net run did not reach useful detection accuracy. It is a functional check for data generation, training, calibration, and evaluation. See [smoke evidence](evidence/smoke/benchmark.json).

The data manifests, masks and scores are reproducible within a compatible software environment. Latency should be remeasured on your hardware. To check an already trained model, copy `evidence/study/model.pt` and `evidence/study/training.json` into a new run directory, regenerate the matching data, and run the evaluator without retraining.

## How it works

```mermaid
flowchart TD
  A["Seeded geometry and defect labels"] --> B["Image-space acquisition model"]
  B --> C["Classical detector or 2.5D U-Net"]
  B --> D["Quality gate and radial metrology"]
  C --> E["Validation-selected threshold and 3D components"]
  E --> F["Held-out benchmark and local review"]
  D --> F
```

- Each geometry seed is assigned to train, validation, or test before slice sampling. Eccentric geometry and the stress artifact profile are reserved for test. A guard rejects repeated identities or leaked families.
- The U-Net takes a five-slice stack and predicts the center slice. For both detectors, the classical centered-can inspection region and a physical minimum component volume remove out-of-scope candidates.
- Validation selects the threshold at the stated false-positive budget. A separately reported classical setting maximizes validation recall without the cap. All settings are applied unchanged to the test volumes.
- Lesions are matched one-to-one at a 3D IoU of at least 0.10. Physical measurements use actual voxel spacing. Outer diameter and radial shell thickness use central-slice intensity profiles independent of the learned masks.
- A quality rule measures background noise and shell contrast. It withheld results for the intentionally poor demonstration fixture, which is separate from the benchmark and not used as a statistical validation of the quality gate.

## Container and browser checks

```bash
docker build -t cell-ct-inspector .
docker run --rm -p 127.0.0.1:8765:8765 cell-ct-inspector
```

The image recipe packages the CPU checkpoint and runs as an unprivileged user. The local Python server path was exercised directly. A container runtime was unavailable for this run.

The headless Chromium check covers fixture selection, slice navigation, overlay switching, the healthy reference, the [quality hold](evidence/study/demo-review.png), and desktop and mobile layout. To reproduce it, install Playwright and Chromium, run the demo, and invoke `python tests/browser_check.py`. A locally installed browser can be selected with `--chromium /path/to/chromium`.
