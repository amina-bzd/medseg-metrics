"""Command line interface: ``medseg-metrics PRED GT [options]``."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .evaluate import (
    ALL_METRICS,
    DEFAULT_METRICS,
    evaluate_files,
    evaluate_folders,
    summarize,
    to_rows,
    write_csv,
)


def _fmt(value, digits: int) -> str:
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def format_table(rows: Sequence[dict], digits: int = 4) -> str:
    """Plain-text table with aligned columns."""
    if not rows:
        return "(no rows)"
    headers = list(rows[0].keys())
    cells = [[_fmt(r.get(h, ""), digits) for h in headers] for r in rows]
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]

    def join(parts):
        return "  ".join(c.ljust(w) for c, w in zip(parts, widths, strict=True)).rstrip()

    return "\n".join([join(headers), join("-" * w for w in widths), *(join(r) for r in cells)])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="medseg-metrics",
        description="Segmentation metrics (Dice, IoU, HD95, ASSD, volume) per label. "
        "PRED and GT are two image files, or two folders with matching file names.",
    )
    p.add_argument("pred", type=Path, help="prediction file or folder")
    p.add_argument("gt", type=Path, help="ground-truth file or folder")
    p.add_argument("--labels", type=int, nargs="+", help="labels to evaluate (default: all non-zero)")
    p.add_argument("--names", nargs="+", help="a name for each label, in the same order as --labels")
    p.add_argument(
        "--metrics",
        nargs="+",
        choices=ALL_METRICS,
        default=list(DEFAULT_METRICS),
        metavar="METRIC",
        help=f"metrics to compute (default: {' '.join(DEFAULT_METRICS)}; all: {' '.join(ALL_METRICS)})",
    )
    p.add_argument("--out", type=Path, help="write per-case, per-label results to this CSV")
    p.add_argument("--summary-out", type=Path, help="folders only: write the per-label summary CSV")
    p.add_argument("--digits", type=int, default=4, help="decimals shown in the terminal (default 4)")
    p.add_argument(
        "--no-geometry-check",
        action="store_true",
        help="skip the check that both images share size, spacing, origin and direction",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    label_names = None
    if args.names:
        if not args.labels or len(args.names) != len(args.labels):
            print("error: --names needs --labels with the same number of values", file=sys.stderr)
            return 2
        label_names = dict(zip(args.labels, args.names, strict=True))

    check = not args.no_geometry_check
    try:
        if args.pred.is_dir() and args.gt.is_dir():
            rows = evaluate_folders(args.pred, args.gt, args.labels, args.metrics, label_names, check)
            summary = summarize(rows)
            n_cases = len({r["case"] for r in rows})
            print(f"{n_cases} case(s) evaluated. Mean and SD per label:\n")
            print(format_table(summary, args.digits))
            if args.summary_out:
                write_csv(summary, args.summary_out)
        elif args.pred.is_file() and args.gt.is_file():
            results = evaluate_files(args.pred, args.gt, args.labels, args.metrics, check)
            rows = to_rows(results, label_names=label_names)
            print(format_table(rows, args.digits))
        else:
            print("error: PRED and GT must both be files or both be folders", file=sys.stderr)
            return 2
    except (ValueError, FileNotFoundError, NotADirectoryError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out:
        write_csv(rows, args.out)
        print(f"\nPer-label results written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
