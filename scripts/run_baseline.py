"""Fit the historical-average baseline on a split's training days and score it on its test days.

Run from the repo root: python scripts/run_baseline.py --split smoke|milestone1|final
    [--final] [--data-root PATH]

Reads <data root>/labels/ and <data root>/static/, and builds any missing or out-of-date
<data root>/features/<date>.parquet first (no network). Days in a window without a labels file are
skipped and counted. For the final split the model is trained on train and scored on
calibration; it is scored on held_out_test only when --final is also given (once, for the final
report), and held_out_test days are not read at all otherwise. Prints MAE, median absolute
error, the MAE of always predicting 0 s delay, and how many test rows used each fallback level.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from transit.eval.splits import (
    SplitDays,
    SplitError,
    add_split_arguments,
    check_split_arguments,
    describe_days,
    parts_for,
    select_split_days,
    warn_held_out,
)
from transit.features.build import ensure_features, read_features
from transit.logger.poll import find_repo_root
from transit.models.baseline import LEVEL_NAMES, evaluate

__all__ = ["describe_days", "format_results", "main", "parts_for"]


def format_results(days: SplitDays, r: dict) -> str:
    """Return the results table printed by main()."""
    lines = days.header_lines(r["n_train"], r["n_test"])
    lines += [
        "",
        f"  {'metric (scored part)':<34}{'seconds':>10}",
        f"  {'MAE, historical average':<34}{r['mae']:>10.1f}",
        f"  {'median abs error, hist. average':<34}{r['median_ae']:>10.1f}",
        f"  {'MAE, always predict 0 delay':<34}{r['zero_mae']:>10.1f}",
        "",
        f"  {'fallback level':<34}{'rows':>10}{'%':>9}",
    ]
    for name, n in zip(LEVEL_NAMES, r["fallback_counts"], strict=True):
        pct = 100 * n / r["n_test"] if r["n_test"] else 0.0
        lines.append(f"  {name:<34}{n:>10,}{pct:>8.1f}%")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --split, --final and --data-root; --final is only allowed with --split final."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_split_arguments(parser)
    args = parser.parse_args(argv)
    check_split_arguments(parser, args)
    return args


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Run the baseline on one split and print the table; return 1 if there is no data to use."""
    args = parse_args(argv)
    root = root or find_repo_root()
    data_root = args.data_root or root / "data"
    if args.final:
        warn_held_out()
    try:
        days = select_split_days(
            root / "configs" / "splits.yaml", data_root / "labels", args.split, args.final
        )
        ensure_features(days.train_days + days.test_days, data_root)
    except (SplitError, FileNotFoundError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    features_dir = data_root / "features"
    train = read_features(features_dir, days.train_days)
    test = read_features(features_dir, days.test_days)
    if train.empty or test.empty:
        print(f"ERROR split {args.split}: train or test has no rows", file=sys.stderr)
        return 1
    print(format_results(days, evaluate(train, test)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
