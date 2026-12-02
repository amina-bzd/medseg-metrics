import csv

from medseg_metrics.cli import main

from .test_evaluate import make_folders, multilabel_pair, save


def test_cli_on_two_files(tmp_path, capsys):
    pred, gt = multilabel_pair()
    save(pred, tmp_path / "pred.nii.gz")
    save(gt, tmp_path / "gt.nii.gz")
    out = tmp_path / "res.csv"
    code = main(
        [
            str(tmp_path / "pred.nii.gz"),
            str(tmp_path / "gt.nii.gz"),
            "--labels",
            "1",
            "2",
            "--names",
            "lesion",
            "organ",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "dice" in printed and "lesion" in printed
    with out.open() as f:
        assert len(list(csv.DictReader(f))) == 2


def test_cli_on_folders(tmp_path, capsys):
    pred_dir, gt_dir = make_folders(tmp_path)
    summary = tmp_path / "summary.csv"
    code = main([str(pred_dir), str(gt_dir), "--metrics", "dice", "hd95", "--summary-out", str(summary)])
    assert code == 0
    assert "3 case(s) evaluated" in capsys.readouterr().out
    assert summary.exists()


def test_cli_rejects_names_without_labels(tmp_path, capsys):
    pred, gt = multilabel_pair()
    save(pred, tmp_path / "p.nii.gz")
    save(gt, tmp_path / "g.nii.gz")
    assert main([str(tmp_path / "p.nii.gz"), str(tmp_path / "g.nii.gz"), "--names", "a"]) == 2


def test_cli_rejects_file_and_folder(tmp_path):
    pred_dir, gt_dir = make_folders(tmp_path)
    assert main([str(pred_dir), str(gt_dir / "case00.nii.gz")]) == 2


def test_cli_reports_missing_cases(tmp_path, capsys):
    pred_dir, gt_dir = make_folders(tmp_path)
    (pred_dir / "case02.nii.gz").unlink()
    assert main([str(pred_dir), str(gt_dir)]) == 1
    assert "case02" in capsys.readouterr().err
