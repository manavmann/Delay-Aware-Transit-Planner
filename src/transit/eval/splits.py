"""Read configs/splits.yaml and turn a named split into lists of service dates.

Fixed splits (milestone1, final) list inclusive { start, end } windows. The smoke split is a
pipeline test only: its train day is the earliest service date with a labels file and its test day
is the calendar day after it.

The scripts that fit and score models (run_baseline.py, train_lgbm.py) share the split selection
below: they fit on "train" and score on "test" (smoke, milestone1) or "calibration" (final).
held_out_test is only scored with --split final --final, which prints HELD_OUT_WARNING; without
--final its days are never selected, so their data is never read.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import yaml

SMOKE_TRAIN = "first_labelled_day"
SMOKE_TEST = "day_after_train"


def load_splits(path: Path) -> dict:
    """Load the splits config file."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def labelled_days(labels_dir: Path) -> list[date]:
    """Return the sorted service dates that have a labels_dir/<YYYY-MM-DD>.parquet file."""
    days = []
    for path in Path(labels_dir).glob("????-??-??.parquet"):
        try:
            days.append(date.fromisoformat(path.stem))
        except ValueError:
            continue
    return sorted(days)


def window_days(window: dict) -> list[date]:
    """Return every date from window["start"] to window["end"], inclusive."""
    start, end = _as_date(window["start"]), _as_date(window["end"])
    if end < start:
        raise ValueError(f"split window ends before it starts: {window}")
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _as_date(value) -> date:
    """Return a date from a YAML value (PyYAML already parses YYYY-MM-DD; strings are allowed)."""
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def resolve_split(splits: dict, name: str, labels_dir: Path) -> dict[str, list[date]]:
    """Return {part: [service dates]} for a named split, e.g. {"train": [...], "test": [...]}.

    For the smoke split the dates come from the labels files on disk; raises FileNotFoundError when
    there is no labelled day or the day after the first one has no labels file.
    """
    if name not in splits:
        raise KeyError(f"split {name!r} not in splits config (have: {', '.join(splits)})")
    spec = splits[name]
    if spec.get("pipeline_test_only"):
        if spec.get("train") != SMOKE_TRAIN or spec.get("test") != SMOKE_TEST:
            raise ValueError(f"split {name!r}: expected train: {SMOKE_TRAIN}, test: {SMOKE_TEST}")
        days = labelled_days(labels_dir)
        if not days:
            raise FileNotFoundError(f"split {name!r}: no labels files in {labels_dir}")
        train, test = days[0], days[0] + timedelta(days=1)
        if test not in days:
            raise FileNotFoundError(
                f"split {name!r}: first labelled day is {train} but {test} has no labels file"
            )
        return {"train": [train], "test": [test]}
    return {
        part: window_days(window)
        for part, window in spec.items()
        if isinstance(window, dict) and "start" in window
    }


def is_pipeline_test(splits: dict, name: str) -> bool:
    """Return True if the split is pipeline_test_only (its numbers must never be reported)."""
    return bool(splits.get(name, {}).get("pipeline_test_only"))


SPLIT_NAMES = ("smoke", "milestone1", "final")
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


class SplitError(Exception):
    """The split cannot be used with the labels on disk (no days, or smoke days missing)."""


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


@dataclass
class SplitDays:
    """The labelled days a script fits on and scores on for one split."""

    split: str
    fit_part: str
    score_part: str
    train_days: list[date]
    test_days: list[date]
    train_missing: int
    test_missing: int
    pipeline_test: bool

    @property
    def held_out(self) -> bool:
        """True when scoring on held_out_test (--final)."""
        return (self.fit_part, self.score_part) == HELD_OUT_PARTS

    def header_lines(self, n_train: int, n_test: int) -> list[str]:
        """Return the split / warning / days lines printed above a results table."""
        lines = [f"split {self.split}"]
        if self.pipeline_test:
            lines.append("  PIPELINE TEST ONLY: do not report these numbers or tune on them")
        if self.held_out:
            lines.append("  SCORED ON HELD-OUT TEST (--final)")
        train_desc = describe_days(self.train_days, self.train_missing)
        test_desc = describe_days(self.test_days, self.test_missing)
        lines += [
            f"  fit on {self.fit_part:<14}{train_desc}  {n_train:,} rows",
            f"  score  {self.score_part:<14}{test_desc}  {n_test:,} rows",
        ]
        return lines


def select_split_days(splits_path: Path, labels_dir: Path, split: str, final: bool) -> SplitDays:
    """Return the labelled fit and score days for a split; raises SplitError if either is empty.

    Only the days of the fitted and scored parts are returned, so held_out_test days are not
    selected unless final is True.
    """
    splits = load_splits(splits_path)
    fit_part, score_part = parts_for(split, final)
    try:
        parts = resolve_split(splits, split, labels_dir)
    except FileNotFoundError as exc:
        raise SplitError(str(exc)) from exc
    have = set(labelled_days(labels_dir))
    train_days, train_missing = available(parts[fit_part], have)
    test_days, test_missing = available(parts[score_part], have)
    if not train_days or not test_days:
        empty = fit_part if not train_days else score_part
        raise SplitError(f"split {split}: no labelled days in {empty} ({labels_dir})")
    return SplitDays(
        split,
        fit_part,
        score_part,
        train_days,
        test_days,
        train_missing,
        test_missing,
        is_pipeline_test(splits, split),
    )


def add_split_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --split, --final and --data-root to a script's argument parser."""
    parser.add_argument("--split", choices=SPLIT_NAMES, required=True)
    parser.add_argument(
        "--final",
        action="store_true",
        help="with --split final: score on held_out_test instead of calibration",
    )
    parser.add_argument("--data-root", type=Path, default=None, help="default: <repo>/data")


def check_split_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit with a usage error if --final is given without --split final."""
    if args.final and args.split != "final":
        parser.error("--final only applies to --split final")


def warn_held_out() -> None:
    """Print the held-out warning banner to stderr and stdout."""
    print(HELD_OUT_WARNING, file=sys.stderr)
    print(HELD_OUT_WARNING)
