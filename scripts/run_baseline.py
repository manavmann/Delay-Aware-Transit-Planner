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
from datetime import date
from pathlib import Path

from transit.eval.splits import is_pipeline_test, labelled_days, load_splits, resolve_split
from transit.features.build import ensure_features, read_features
from transit.logger.poll import find_repo_root
from transit.models.baseline import LEVEL_NAMES, evaluate

SPLITS = ("smoke", "milestone1", "final")
# Which parts of each split are fitted on and scored on. held_out_test needs --final.
PARTS = {
    "smoke": ("train", "test"),
    "milestone1": ("train", "test"),
    "final": ("train", "calibration"),
}
HELD_OUT_PARTS = ("train", "held_out_test")
HELD_OUT_WARNING = "\n".join(
    [
        "!" * 78,
        "!! WARNING: --final scores on held_out_test.",
        "!! Do this once, for the final report. Do not change the model, features or",
        "!! settings after seeing these numbers, or the held-out test is no longer held out.",
        "!" * 78,
    ]
)


def parts_for(split: str, final: bool) -> tuple[str, str]:
    """Return (part fitted on, part scored on); held_out_test only for --split final --final."""
    if final:
        if split != "final":
            raise ValueError("--final only applies to --split final")
        return HELD_OUT_PARTS
    return PARTS[split]


def available(days: list[date], have: set[date]) -> tuple[list[date], int]:
    """Return (days that have a labels file, number of days without one)."""
    kept = [d for d in days if d in have]
    return kept, len(days) - len(kept)


def describe_days(days: list[date], missing: int) -> str:
    """Return e.g. '2026-11-12..2026-11-18 (6 days), 1 without labels'."""
    if not days:
        span = "no days"
    elif len(days) == 1:
        span = f"{days[0]} (1 day)"
    else:
        span = f"{days[0]}..{days[-1]} ({len(days)} days)"
    return span + (f", {missing} without labels" if missing else "")


def format_results(
    split: str,
    pipeline_test: bool,
    parts: tuple[str, str],
    train_desc: str,
    test_desc: str,
    r: dict,
) -> str:
    """Return the results table printed by main(); parts is (fitted on, scored on)."""
    lines = [f"split {split}"]
    if pipeline_test:
        lines.append("  PIPELINE TEST ONLY: do not report these numbers or tune on them")
    if parts == HELD_OUT_PARTS:
        lines.append("  SCORED ON HELD-OUT TEST (--final)")
    lines += [
        f"  fit on {parts[0]:<14}{train_desc}  {r['n_train']:,} rows",
        f"  score  {parts[1]:<14}{test_desc}  {r['n_test']:,} rows",
        "",
        f"  {'metric (test)':<34}{'seconds':>10}",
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
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument(
        "--final",
        action="store_true",
        help="with --split final: score on held_out_test instead of calibration",
    )
    parser.add_argument("--data-root", type=Path, default=None, help="default: <repo>/data")
    args = parser.parse_args(argv)
    if args.final and args.split != "final":
        parser.error("--final only applies to --split final")
    return args


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Run the baseline on one split and print the table; return 1 if there is no data to use."""
    args = parse_args(argv)
    root = root or find_repo_root()
    data_root = args.data_root or root / "data"
    splits = load_splits(root / "configs" / "splits.yaml")
    try:
        parts = resolve_split(splits, args.split, data_root / "labels")
    except FileNotFoundError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    have = set(labelled_days(data_root / "labels"))
    fit_part, score_part = parts_for(args.split, args.final)
    if args.final:
        print(HELD_OUT_WARNING, file=sys.stderr)
        print(HELD_OUT_WARNING)
    train_days, train_missing = available(parts[fit_part], have)
    test_days, test_missing = available(parts[score_part], have)
    if not train_days or not test_days:
        print(
            f"ERROR split {args.split}: no labelled days in "
            f"{fit_part if not train_days else score_part} ({data_root / 'labels'})",
            file=sys.stderr,
        )
        return 1
    try:
        ensure_features(train_days + test_days, data_root)
    except FileNotFoundError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    features_dir = data_root / "features"
    train, test = read_features(features_dir, train_days), read_features(features_dir, test_days)
    if train.empty or test.empty:
        print(f"ERROR split {args.split}: train or test has no rows", file=sys.stderr)
        return 1
    results = evaluate(train, test)
    print(
        format_results(
            args.split,
            is_pipeline_test(splits, args.split),
            (fit_part, score_part),
            describe_days(train_days, train_missing),
            describe_days(test_days, test_missing),
            results,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
