# Projection qualification protocol

This study compares the frozen first release of the detector against a 2.5D model trained with image-space and forward-projected fixtures. It uses new geometry seeds throughout. No acquired test data enters training, checkpoint selection, component calibration, or dimensional interval calibration.

## Acquisition and splits

The projection path converts attenuation fixtures to monoenergetic Beer–Lambert line integrals in physical units, samples Poisson photon counts, applies independent detector gain and center-offset terms, and reconstructs from log projections with Gaussian-apodized filtered backprojection. A known cylinder verifies the radial line integral and reconstructed attenuation. Thin axial slices are acquired independently. This approximation has no cone-beam reconstruction, beam hardening, scatter, charge sharing, system calibration, or material-specific energy dependence.

The development job creates 120 training, 42 checkpoint-selection, and 64 component/interval calibration cases. The checkpoint uses validation voxel Dice, separately from component calibration. Calibration uses 16 phantoms from each of four regimes. Reference conditions have matched recipes and independent seeds. Moderate simulated stress supports calibration without matching the strongest artifact or fewest-view conditions.

Once the checkpoint and operating point are written to `freeze.json`, the evaluator is allowed to materialize the 96 held-out cases. These have 24 phantoms in each of four regimes including image-space reference, image-space artifact shift, FBP reference, and lower-dose sparse-view FBP. Eccentric geometry is withheld from development and appears in a subset of each test regime. Geometry seeds from the first published study are excluded. The test set contains 24 healthy phantoms and 84 labeled lesions.

## Comparison

- Keep the first detector checkpoint, threshold, minimum component volume and input preprocessing unchanged. Run it on the same reconstructed volumes as the new model.
- Train the same 2.5D architecture with mixed acquisition data, flips, and intensity jitter. For inference, average the direct and 180-degree in-plane orientation scores. Choose threshold and minimum physical component volume on calibration, maximizing matched lesions subject to 0.80 false positives per volume overall and 1.25 in each calibration regime. Break ties by fewer false positives and higher Dice. The criterion places no constraint on the observed held-out FP rate.
- Report one-to-one component matches at 3D IoU ≥ 0.10, actual false positives, voxel Dice, precision and aggregate and per-regime values for both detectors. Also report a paired volume bootstrap for the difference in recall and false positives per volume, resampled within regime.
- Fit an absolute-residual interval for can diameter and shell thickness separately for image-space and FBP acquisitions on quality-passing calibration fixtures. Use the finite-sample rank for nominal 90% coverage. Report measured test coverage, one half-width per domain, and MAE conditional on a usable dimensional measurement. Calibration pertains to these fixtures. Transfer to more severe shifts is measured empirically.
- For a repeatability check, use the first twelve test geometries in each FBP group and repeat the photon draw while holding tube geometry, material, detector gain, view count and nominal dose fixed. Report absolute differences and mean ± 1.96 sample standard deviations per dimension and case counts. This measures repeated synthetic exposures of one model, without physical repositioning.

The phase commands, hashes and saved thresholds make the sequence inspectable. Reports describe benchmark-specific results and make no performance claim on real production scans.
