# medseg-metrics

[![CI](https://github.com/amina-bzd/medseg-metrics/actions/workflows/ci.yml/badge.svg)](https://github.com/amina-bzd/medseg-metrics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Segmentation metrics for medical images: **Dice, IoU, HD95, ASSD and volume difference**, per label, in millimetres, straight from NIfTI files.

![Ground truth and prediction contours on a synthetic case, with a histogram of surface distances](docs/demo.png)

*One small false-positive blob leaves Dice at 0.906 and HD95 at 3.0 mm, but drives the Hausdorff distance to 17.7 mm. That is why challenges report HD95. Reproduce with `python examples/demo.py`.*

## Features

- **Distances in mm**, using the voxel spacing from the image header. Anisotropic voxels are handled.
- **Per-label results** for multi-class segmentations (for example CSF, grey matter, white matter).
- **Whole test sets**: evaluate two folders, get a per-label mean and SD, export CSV.
- **Safe by default**: refuses images on different grids and refuses missing predictions, so a mistake cannot inflate your scores.
- **Tested** against analytic cases and a brute-force reference implementation (37 tests, CI on Python 3.10–3.13).

## Install

```bash
pip install git+https://github.com/amina-bzd/medseg-metrics.git
```

## Command line

```bash
# One case
medseg-metrics pred.nii.gz gt.nii.gz --labels 1 2 3 --names CSF GM WM

# A whole test set: files with the same name in both folders
medseg-metrics predictions/ labels/ --labels 1 2 3 --names CSF GM WM \
    --out results.csv --summary-out summary.csv
```

Output on a synthetic case (spacing 0.9 × 0.9 × 1.5 mm):

```text
label  label_name  dice   iou    hd95   assd   vol_diff   vol_rel_diff
-----  ----------  -----  -----  -----  -----  ---------  ------------
1      CSF         0.668  0.501  3.919  1.071  -1077.705  -0.499
2      GM          0.952  0.909  5.020  0.654  -1319.490  -0.035
3      WM          0.971  0.944  5.020  0.295  2397.195   0.059
```

Pick metrics with `--metrics dice hd95 hd sensitivity`. Run `medseg-metrics --help` for every option.

## Python

```python
from medseg_metrics import evaluate, evaluate_files, evaluate_folders, summarize

# Two files: spacing is read from the ground-truth header
res = evaluate_files("pred.nii.gz", "gt.nii.gz", labels=[1, 2, 3])
print(res[2]["dice"], res[2]["hd95"])

# NumPy arrays: give the voxel size (mm) along each array axis
res = evaluate(pred, gt, spacing=(1.5, 0.9, 0.9), metrics=["dice", "hd95", "assd"])

# A whole test set, straight into pandas
import pandas as pd

rows = evaluate_folders("predictions/", "labels/", label_names={1: "CSF", 2: "GM", 3: "WM"})
df = pd.DataFrame(rows)
print(pd.DataFrame(summarize(rows)))
```

Single metrics work on binary masks: `dice(p, g)`, `iou(p, g)`, `hd95(p, g, spacing)`, `assd(p, g, spacing)`, `hausdorff(p, g, spacing, percentile=99)`.

## Metrics

| Key | Definition | Unit | Empty masks |
|---|---|---|---|
| `dice` | 2\|P∩G\| / (\|P\| + \|G\|) | – | both empty → 1 |
| `iou` | \|P∩G\| / \|P∪G\| (Jaccard) | – | both empty → 1 |
| `sensitivity` | TP / (TP + FN) | – | empty G → NaN |
| `precision` | TP / (TP + FP) | – | empty P → NaN |
| `hd` | Hausdorff: larger of the two directed maximum surface distances | mm | both empty → 0, one empty → NaN |
| `hd95` | Larger of the two directed 95th-percentile surface distances | mm | same as `hd` |
| `assd` | Mean distance over all surface voxels of both masks | mm | same as `hd` |
| `vol_pred`, `vol_gt` | Voxel count × voxel volume | mm³ | – |
| `vol_diff` | `vol_pred − vol_gt` | mm³ | – |
| `vol_rel_diff` | `(vol_pred − vol_gt) / vol_gt` | – | empty G → NaN |

Default set: `dice iou hd95 assd vol_diff vol_rel_diff`. Divide mm³ by 1000 for mL. In the folder summary, NaN values are left out of the mean.

## How distances are computed

- A **surface voxel** is a foreground voxel with a background neighbour across a face (6-connectivity in 3D, 4 in 2D). Voxels on the image edge count as surface.
- Distances run between voxel centres, using SciPy's exact Euclidean distance transform with the voxel spacing.
- Work is cropped to the bounding box of both masks. This gives identical distances, much faster.
- **Definitions differ between libraries.** Here HD95 is the larger of the two directed 95th percentiles (as in MONAI). MedPy pools both directions before taking the percentile, and averages the two directed means for ASSD. State which one you use when you compare with published numbers.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
python examples/demo.py   # regenerates docs/demo.png
```

```text
src/medseg_metrics/
  metrics.py    overlap and volume metrics
  surface.py    surface distances, HD, HD95, ASSD
  evaluate.py   per-label evaluation of arrays, files and folders; summary; CSV
  io.py         image reading and grid checks (SimpleITK)
  cli.py        the medseg-metrics command
tests/          analytic cases, brute-force reference, file and CLI tests
examples/       script that makes the README figure
```

## License

MIT © 2026 Amina Bouzid
