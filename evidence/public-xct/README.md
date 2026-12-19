# Real XCT barrel metrology

This check estimates shell geometry on twenty public, cropped slices from one cylindrical lithium-ion cell. It uses the source notebook's 0.03397 mm/pixel scale and intensity threshold of 100. The synthetic defect detector is outside this study.

## Reproduce

```sh
python -m cell_ct.public_xct --fetch --output runs/public-xct
```

The script downloads every fifth slice from 005 through 100, about 10.6 MB, from a pinned source revision. The input TIFFs remain in the ignored data directory. The committed [per-slice table](per-slice.csv) and [summary with source checksums](summary.json) are sufficient to audit the selection and reported numbers.

## Protocol and result

The analysis finds the largest bright connected contour, checks for a visible cavity and an uncropped wall, then interpolates inner and outer threshold crossings in 360 radial directions. It holds a slice if the cavity occupies less than 70% of the filled area or if the wall is visible in fewer than 95% of directions. An area-equivalent diameter provides a second calculation from the same thresholded data.

| Measurement | Result |
|---|---:|
| Eligible sections at threshold 100 | 14 of 20 |
| Sections held by the quality gate | 6 of 20 |
| Median outer diameter on eligible sections | 21.220 mm |
| Median radial wall thickness on eligible sections | 0.269 mm |
| Maximum outer-diameter span at thresholds 95, 100 and 105 | 0.0085 mm across eligible sections |

The result demonstrates barrel analysis and threshold sensitivity on real scanner images. All slices come from a single specimen, and the methods share the same source intensity scale. The data do not include dimensional ground truth or annotated defects. Threshold sensitivity and agreement between estimators describe repeatability of the calculation on these images.

Source is the public example in the [Battery XCT Workflows repository at the pinned revision](https://github.com/MPJ-Imaging/battery_xct_workflows/tree/49f42311cbe3b74a2dcf492e5a632e1a395fbc36). The scale and nominal threshold are given in the [cylindrical cell canister analysis notebook](https://github.com/MPJ-Imaging/battery_xct_workflows/blob/49f42311cbe3b74a2dcf492e5a632e1a395fbc36/notebooks/02_cylindrical_cell_can.ipynb). See [Jones et al., MethodsX 16, 103856 (2026)](https://doi.org/10.1016/j.mex.2026.103856).
