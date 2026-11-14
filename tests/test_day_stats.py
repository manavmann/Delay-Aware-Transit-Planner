"""Tests for scripts/day_stats.py on the tiny fixture GTFS and hand-built labels."""

import importlib.util
import sys
from datetime import date
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("day_stats", REPO / "scripts" / "day_stats.py")
day_stats = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = day_stats
spec.loader.exec_module(day_stats)

DAY = date(2026, 11, 5)
DELAYS = {("T1", 1): 0, ("T1", 3): 240, ("T1", 7): -90, ("T2", 1): 30, ("T2", 2): 600}


def test_load_day_adds_route_number_and_local_hour(data_root, write_labels):
    """route comes from the static GTFS in effect that day; hour is local, past-midnight kept."""
    write_labels(data_root, DAY, DELAYS)
    df = day_stats.load_day(data_root, DAY).set_index(["trip_id", "stop_sequence"])
    assert df.loc[("T1", 1), "route"] == "145"
    assert df.loc[("T2", 1), "route"] == "R5"
    assert df.loc[("T1", 1), "hour"] == 8
    assert df.loc[("T2", 1), "hour"] == 0  # 24:50 service time
    assert df.loc[("T2", 2), "hour"] == 1  # 25:10 service time


def test_delay_table_and_summary(data_root, write_labels):
    """Per-route medians and late shares, and the overall summary lines."""
    write_labels(data_root, DAY, DELAYS)
    df = day_stats.load_day(data_root, DAY)
    table = day_stats.delay_table(df, "route")
    assert table.loc["145", "rows"] == 3
    assert table.loc["145", "median"] == 0
    assert table.loc["R5", "late3"] == pytest.approx(50.0)
    lines = day_stats.summary_lines(df)
    assert lines[0] == "rows 5  trips 2  routes 2"
    assert "median delay 30 s" in lines[2]
    assert "> 3 min late: 40.0%   > 1 min early: 20.0%" == lines[3]


def test_main_prints_tables(data_root, write_labels, capsys):
    """The CLI prints the summary, per-route rows in config order, and per-hour rows."""
    write_labels(data_root, DAY, DELAYS)
    assert day_stats.main(["--date", "2026-11-05", "--data-root", str(data_root)], REPO) == 0
    out = capsys.readouterr().out
    assert "rows 5  trips 2  routes 2" in out
    assert "per route (config order):" in out
    assert out.index("145") < out.index("R5")
    assert "per local hour (scheduled arrival):" in out


def test_main_missing_labels_returns_1(data_root, capsys):
    """A date with no labels file is an error, not a crash."""
    assert day_stats.main(["--date", "2026-11-06", "--data-root", str(data_root)], REPO) == 1
    assert "ERROR" in capsys.readouterr().err


def test_route_names_needs_static(tmp_path):
    """No static GTFS on or before the date raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        day_stats.route_names(tmp_path / "static", DAY)


def test_parse_args_defaults():
    """--data-root is optional; --date is parsed as a date."""
    args = day_stats.parse_args(["--date", "2026-11-13"])
    assert args.date == date(2026, 11, 13)
    assert args.data_root is None
