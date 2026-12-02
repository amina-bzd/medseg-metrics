import csv
import math

import numpy as np
import pytest
import SimpleITK as sitk

from medseg_metrics import (
    ALL_METRICS,
    dice,
    evaluate,
    evaluate_binary,
    evaluate_files,
    evaluate_folders,
    hd95,
    summarize,
    to_rows,
    write_csv,
)

from .conftest import cube


def multilabel_pair():
    gt = cube(start=(2, 2, 2), size=8, label=1) + cube(start=(15, 15, 15), size=8, label=2)
    pred = cube(start=(3, 2, 2), size=8, label=1) + cube(start=(15, 15, 15), size=8, label=2)
    return pred, gt


def save(array, path, spacing=(0.5, 1.0, 2.0), origin=(0.0, 0.0, 0.0)):
    image = sitk.GetImageFromArray(array.astype(np.uint8))
    image.SetSpacing(spacing)  # (x, y, z) order in SimpleITK
    image.SetOrigin(origin)
    sitk.WriteImage(image, str(path))


def test_labels_found_automatically():
    pred, gt = multilabel_pair()
    res = evaluate(pred, gt)
    assert list(res) == [1, 2]
    assert res[2]["dice"] == 1.0
    assert res[1]["dice"] < 1.0


def test_metric_order_follows_request():
    pred, gt = multilabel_pair()
    res = evaluate(pred, gt, labels=[1], metrics=["hd95", "dice"])
    assert list(res[1]) == ["hd95", "dice"]


def test_evaluate_binary_matches_single_functions(rng):
    a = rng.random((16, 16, 16)) > 0.6
    b = rng.random((16, 16, 16)) > 0.6
    spacing = (1.0, 2.0, 0.5)
    res = evaluate_binary(a, b, spacing, metrics=ALL_METRICS)
    assert res["dice"] == pytest.approx(dice(a, b))
    assert res["hd95"] == pytest.approx(hd95(a, b, spacing))
    assert res["vol_diff"] == pytest.approx(res["vol_pred"] - res["vol_gt"])


def test_label_absent_from_both_is_perfect():
    pred, gt = multilabel_pair()
    res = evaluate(pred, gt, labels=[3], metrics=["dice", "hd95", "vol_rel_diff"])[3]
    assert res["dice"] == 1.0
    assert res["hd95"] == 0.0
    assert math.isnan(res["vol_rel_diff"])


def test_unknown_metric_raises():
    with pytest.raises(ValueError, match="Unknown metric"):
        evaluate(np.zeros((3, 3)), np.zeros((3, 3)), metrics=["accuracy"])


def test_evaluate_files_reads_spacing(tmp_path):
    pred, gt = multilabel_pair()  # label 1 shifted 1 voxel along array axis 0 (z)
    save(pred, tmp_path / "pred.nii.gz")
    save(gt, tmp_path / "gt.nii.gz")
    res = evaluate_files(tmp_path / "pred.nii.gz", tmp_path / "gt.nii.gz", metrics=["hd", "vol_gt"])
    assert res[1]["hd"] == pytest.approx(2.0)  # 1 voxel × 2.0 mm along z
    assert res[1]["vol_gt"] == pytest.approx(8**3 * 0.5 * 1.0 * 2.0)


def test_geometry_mismatch_raises(tmp_path):
    pred, gt = multilabel_pair()
    save(pred, tmp_path / "pred.nii.gz", origin=(10.0, 0.0, 0.0))
    save(gt, tmp_path / "gt.nii.gz")
    with pytest.raises(ValueError, match="origin"):
        evaluate_files(tmp_path / "pred.nii.gz", tmp_path / "gt.nii.gz")
    res = evaluate_files(tmp_path / "pred.nii.gz", tmp_path / "gt.nii.gz", check_geometry=False)
    assert res[2]["dice"] == 1.0


def make_folders(tmp_path, n=3):
    pred_dir, gt_dir = tmp_path / "pred", tmp_path / "gt"
    pred_dir.mkdir()
    gt_dir.mkdir()
    pred, gt = multilabel_pair()
    for i in range(n):
        save(pred, pred_dir / f"case{i:02d}.nii.gz")
        save(gt, gt_dir / f"case{i:02d}.nii.gz")
    return pred_dir, gt_dir


def test_folders_and_summary(tmp_path):
    pred_dir, gt_dir = make_folders(tmp_path)
    rows = evaluate_folders(pred_dir, gt_dir, label_names={1: "lesion", 2: "organ"})
    assert len(rows) == 6
    assert rows[0]["case"] == "case00"
    assert rows[0]["label_name"] == "lesion"
    summary = summarize(rows)
    assert [s["label"] for s in summary] == [1, 2]
    assert summary[0]["n"] == 3
    assert summary[1]["dice_mean"] == 1.0
    assert summary[0]["dice_std"] == 0.0


def test_missing_prediction_raises(tmp_path):
    pred_dir, gt_dir = make_folders(tmp_path)
    (pred_dir / "case01.nii.gz").unlink()
    with pytest.raises(FileNotFoundError, match="case01"):
        evaluate_folders(pred_dir, gt_dir)


def test_summary_skips_nan():
    rows = [
        {"label": 1, "hd95": 2.0},
        {"label": 1, "hd95": float("nan")},
        {"label": 1, "hd95": 4.0},
    ]
    assert summarize(rows)[0]["hd95_mean"] == 3.0


def test_write_csv_round_trip(tmp_path):
    pred, gt = multilabel_pair()
    rows = to_rows(evaluate(pred, gt), case="c1", label_names={1: "a", 2: "b"})
    out = tmp_path / "sub" / "results.csv"
    write_csv(rows, out)
    with out.open() as f:
        read = list(csv.DictReader(f))
    assert len(read) == 2
    assert read[1]["label_name"] == "b"
    assert float(read[1]["dice"]) == 1.0
