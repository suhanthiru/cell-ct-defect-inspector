# Cell Qualification project evidence

The following lines describe the AI-assisted portfolio project. Link to the repository and retain the distinction between synthetic detection and public-scan metrology.

- A mixed-acquisition 2.5D PyTorch U-Net detected 84 of 84 labeled defects on 96 new synthetic CT holdout volumes, up from 81, while cutting false positives 22.3% versus the frozen first model.
- A 360-ray barrel metrology check measured 14 of 20 slices from one public cylindrical-cell XCT specimen and held six for review. Median wall thickness was 0.269 mm.

The [projection report](projection-results.md) records matched scans, fixed operating points, subgroup trade-offs and shape overlap. The [public XCT report](evidence/public-xct/) records the cited source, fixed slice selection and threshold sensitivity. Source images have no reference wall-thickness measurements or defect labels.

To reproduce the detection comparison, regenerate the paired holdout from the frozen configuration. To check the real-scan measurement path, run the public XCT command and inspect a held slice and a measured slice. Absolute ownership claims should reflect work the contributor performed.
