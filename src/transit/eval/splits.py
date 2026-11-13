"""Read configs/splits.yaml and turn a named split into lists of service dates.

Fixed splits (milestone1, final) list inclusive { start, end } windows. The smoke split is a
pipeline test only: its train day is the earliest service date with a labels file and its test day
is the calendar day after it.
"""

from __future__ import annotations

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
