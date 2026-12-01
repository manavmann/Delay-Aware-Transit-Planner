"""Tests for the historical-average baseline, the split resolver and scripts/run_baseline.py."""

import importlib.util
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from transit.eval import splits as sp
from transit.features.build import assert_no_live_inputs
from transit.models import baseline as bl

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_baseline", REPO / "scripts" / "run_baseline.py")
run_baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_baseline)

COLUMNS = ["route_id", "stop_id", "hour_local", "day_of_week"]


def frame(rows, with_delay=True) -> pd.DataFrame:
    """Return a features-like table from (route, stop, hour, day_of_week[, delay_s]) tuples."""
    cols = COLUMNS + (["delay_s"] if with_delay else [])
    return pd.DataFrame(rows, columns=cols)


TRAIN = frame(
    [
        ("R1", "S1", 8, 1, 60),
        ("R1", "S1", 8, 1, 120),
        ("R1", "S2", 8, 2, 30),
        ("R1", "S3", 9, 1, 300),
        ("R2", "S9", 7, 0, -40),
    ]
)


def test_mae_and_median_absolute_error():
    """Errors 0, 10, 20, 100 -> MAE 32.5 and median 15."""
    y, pred = [0, 10, -20, 100], [0, 0, 0, 0]
    assert bl.mae(y, pred) == 32.5
    assert bl.median_ae(y, pred) == 15.0
    assert bl.mae([5, -5], [-5, 5]) == 10.0


def test_mae_rejects_empty_or_mismatched_input():
    """Scoring nothing, or arrays of different lengths, is an error."""
    with pytest.raises(ValueError, match="no rows"):
        bl.mae([], [])
    with pytest.raises(ValueError, match="shape"):
        bl.mae([1, 2], [1])


def test_fallback_order():
    """Each test row uses the most specific group seen in training, in the documented order."""
    test = frame(
        [
            ("R1", "S1", 8, 1),  # full group: mean(60, 120)
            ("R1", "S1", 8, 3),  # weekday unseen -> (R1, 8): mean(60, 120, 30)
            ("R1", "S7", 10, 1),  # hour unseen for R1 -> R1: mean(60, 120, 30, 300)
            ("R3", "S1", 8, 1),  # route unseen -> global mean
        ],
        with_delay=False,
    )
    pred, level = bl.HistoricalAverage().fit(TRAIN).predict(test)
    assert pred.tolist() == [90.0, 70.0, 127.5, 94.0]
    assert level.tolist() == [0, 1, 2, 3]


def test_same_stop_on_another_route_does_not_match():
    """Groups are keyed by route too: (R2, S1, 8, 1) does not borrow R1's S1 mean."""
    pred, level = (
        bl.HistoricalAverage().fit(TRAIN).predict(frame([("R2", "S1", 8, 1)], with_delay=False))
    )
    assert (pred[0], level[0]) == (-40.0, 2)


def test_evaluate_reports_metrics_and_fallback_counts():
    """evaluate() returns MAE, median AE, zero-delay MAE and rows per fallback level."""
    test = frame(
        [("R1", "S1", 8, 1, 100), ("R1", "S1", 8, 3, 70), ("R3", "S1", 8, 1, 0)],
    )
    r = bl.evaluate(TRAIN, test)
    # predictions 90, 70, 94 -> errors 10, 0, 94
    assert r["mae"] == pytest.approx(104 / 3)
    assert r["median_ae"] == 10.0
    assert r["zero_mae"] == pytest.approx(170 / 3)
    assert r["fallback_counts"] == [1, 1, 0, 1]
    assert (r["n_train"], r["n_test"]) == (5, 3)


def test_predict_before_fit_and_empty_train_fail():
    """The model must be fitted, on at least one row."""
    with pytest.raises(RuntimeError):
        bl.HistoricalAverage().predict(TRAIN)
    with pytest.raises(ValueError, match="empty"):
        bl.HistoricalAverage().fit(TRAIN.iloc[0:0])


def test_baseline_groups_are_planning_time_only():
    """No fallback level groups by a live column."""
    for keys in bl.LEVELS:
        assert_no_live_inputs(keys)


# --- splits ---------------------------------------------------------------------------------


def touch_labels(root: Path, *days: str) -> None:
    """Create empty labels files for the given ISO dates."""
    folder = root / "labels"
    folder.mkdir(parents=True, exist_ok=True)
    for day in days:
        (folder / f"{day}.parquet").write_bytes(b"")


def test_repo_splits_keep_fixed_windows_and_mark_smoke():
    """configs/splits.yaml: milestone1/final windows unchanged, smoke is a pipeline test."""
    splits = sp.load_splits(REPO / "configs" / "splits.yaml")
    m1 = sp.resolve_split(splits, "milestone1", REPO / "nonexistent")
    assert (m1["train"][0], m1["train"][-1], len(m1["train"])) == (
        date(2026, 11, 14),
        date(2026, 11, 23),
        10,
    )
    assert (m1["test"][0], m1["test"][-1]) == (date(2026, 11, 24), date(2026, 11, 25))
    final = sp.resolve_split(splits, "final", REPO / "nonexistent")
    assert set(final) == {"train", "calibration", "held_out_test"}
    assert final["train"] == m1["train"]
    assert (final["calibration"][0], final["calibration"][-1]) == (
        date(2026, 11, 24),
        date(2026, 11, 25),
    )
    assert (final["held_out_test"][0], final["held_out_test"][-1]) == (
        date(2026, 11, 26),
        date(2026, 11, 28),
    )
    assert sp.is_pipeline_test(splits, "smoke")
    assert not sp.is_pipeline_test(splits, "milestone1")


def test_smoke_split_is_first_labelled_day_and_the_next(tmp_path):
    """Smoke trains on the earliest labelled day and tests on the calendar day after."""
    touch_labels(tmp_path, "2026-11-15", "2026-11-12", "2026-11-13")
    splits = sp.load_splits(REPO / "configs" / "splits.yaml")
    assert sp.resolve_split(splits, "smoke", tmp_path / "labels") == {
        "train": [date(2026, 11, 12)],
        "test": [date(2026, 11, 13)],
    }


def test_smoke_split_needs_the_next_day(tmp_path):
    """A gap after the first labelled day is an error, not a silent jump."""
    touch_labels(tmp_path, "2026-11-12", "2026-11-14")
    splits = sp.load_splits(REPO / "configs" / "splits.yaml")
    with pytest.raises(FileNotFoundError, match="2026-11-13"):
        sp.resolve_split(splits, "smoke", tmp_path / "labels")


# --- scripts/run_baseline.py ----------------------------------------------------------------


def test_run_baseline_smoke_end_to_end(data_root, write_labels, capsys):
    """Labels + static GTFS -> features -> baseline table with metrics and fallback counts."""
    write_labels(data_root, date(2026, 11, 12), {("T1", 1): 60, ("T1", 3): 120, ("T2", 1): 0})
    write_labels(data_root, date(2026, 11, 13), {("T1", 1): 0, ("T1", 7): 30, ("T2", 2): 10})
    assert run_baseline.main(["--split", "smoke", "--data-root", str(data_root)], root=REPO) == 0
    out = capsys.readouterr().out
    assert "PIPELINE TEST ONLY" in out
    assert (data_root / "features" / "2026-11-13.parquet").is_file()
    # Thu -> Fri, so no full group matches. T1 seq 1 and 7 (08:xx on R1) -> route+hour mean 90;
    # T2 seq 2 is at 01:10 (train T2 was at 00:50) -> route R2 mean 0.
    rows = [line.split() for line in out.splitlines()]
    counts = {r[0]: r[1] for r in rows if r and r[0] in bl.LEVEL_NAMES}
    assert counts == {
        "route+stop+hour+weekday": "0",
        "route+hour": "2",
        "route": "1",
        "global": "0",
    }
    # errors |0-90|, |30-90|, |10-0| -> MAE 160/3 = 53.3; zero-delay MAE (0+30+10)/3 = 13.3
    assert "53.3" in out and "13.3" in out


def test_run_baseline_without_labels_exits_1(tmp_path, capsys):
    """No labelled days -> error message and exit status 1."""
    assert run_baseline.main(["--split", "smoke", "--data-root", str(tmp_path)], root=REPO) == 1
    assert "no labels files" in capsys.readouterr().err


def test_run_baseline_fixed_split_with_no_data_exits_1(tmp_path, capsys):
    """milestone1 with no labels in its windows -> exit status 1."""
    touch_labels(tmp_path, "2026-11-12")
    assert (
        run_baseline.main(["--split", "milestone1", "--data-root", str(tmp_path)], root=REPO) == 1
    )
    assert "no labelled days" in capsys.readouterr().err


def test_describe_days():
    """Day spans read as one day, a range, and note days without labels."""
    one = run_baseline.describe_days([date(2026, 11, 12)], 0)
    many = run_baseline.describe_days([date(2026, 11, 12), date(2026, 11, 14)], 1)
    assert one == "2026-11-12 (1 day)"
    assert many == "2026-11-12..2026-11-14 (2 days), 1 without labels"


# --- final split: calibration by default, held_out_test only with --final -------------------

HELD_OUT_DAY = date(2026, 11, 27)  # inside final.held_out_test in configs/splits.yaml


def spy_on_data(monkeypatch) -> list[date]:
    """Replace feature building/reading in run_baseline with stubs that record every day asked."""
    seen: list[date] = []

    def ensure(days, data_root):
        seen.extend(days)
        return []

    def read(features_dir, days):
        days = list(days)
        seen.extend(days)
        return frame([("R1", "S1", 8, 1, 60)] * len(days))

    monkeypatch.setattr(run_baseline, "ensure_features", ensure)
    monkeypatch.setattr(run_baseline, "read_features", read)
    return seen


def test_final_split_never_reads_held_out_test_without_final_flag(tmp_path, monkeypatch, capsys):
    """--split final asks for train and calibration days only, and prints no held-out warning."""
    touch_labels(tmp_path, "2026-11-17", "2026-11-24", HELD_OUT_DAY.isoformat())
    seen = spy_on_data(monkeypatch)
    assert run_baseline.main(["--split", "final", "--data-root", str(tmp_path)], root=REPO) == 0
    assert seen and HELD_OUT_DAY not in seen
    assert set(seen) == {date(2026, 11, 17), date(2026, 11, 24)}
    out, err = capsys.readouterr()
    assert "calibration" in out and "held_out_test" not in out and "WARNING" not in out + err


def test_final_flag_scores_held_out_test_with_a_loud_warning(tmp_path, monkeypatch, capsys):
    """--split final --final scores on held_out_test and warns on stdout and stderr."""
    touch_labels(tmp_path, "2026-11-17", "2026-11-24", HELD_OUT_DAY.isoformat())
    seen = spy_on_data(monkeypatch)
    argv = ["--split", "final", "--final", "--data-root", str(tmp_path)]
    assert run_baseline.main(argv, root=REPO) == 0
    assert HELD_OUT_DAY in seen and date(2026, 11, 24) not in seen
    out, err = capsys.readouterr()
    assert "WARNING: --final scores on held_out_test" in err
    assert "WARNING: --final scores on held_out_test" in out
    assert "SCORED ON HELD-OUT TEST" in out


def test_final_split_end_to_end_skips_a_corrupt_held_out_file(data_root, write_labels, capsys):
    """Real run: an unreadable held_out_test labels file is never opened without --final."""
    write_labels(data_root, date(2026, 11, 17), {("T1", 1): 60, ("T1", 3): 120})
    write_labels(data_root, date(2026, 11, 24), {("T1", 1): 0, ("T1", 7): 30})
    (data_root / "labels" / f"{HELD_OUT_DAY}.parquet").write_bytes(b"not a parquet file")
    assert run_baseline.main(["--split", "final", "--data-root", str(data_root)], root=REPO) == 0
    assert not (data_root / "features" / f"{HELD_OUT_DAY}.parquet").exists()
    assert "calibration" in capsys.readouterr().out


def test_final_flag_is_rejected_for_other_splits(capsys):
    """--final with --split milestone1 or smoke is a usage error."""
    for split in ("milestone1", "smoke"):
        with pytest.raises(SystemExit):
            run_baseline.main(["--split", split, "--final"], root=REPO)
    with pytest.raises(ValueError):
        run_baseline.parts_for("milestone1", True)
    assert run_baseline.parts_for("final", False) == ("train", "calibration")
