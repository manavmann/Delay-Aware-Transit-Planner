"""Tests for scripts/plot_delay_heatmap.py on small hand-built label tables."""

import importlib.util
import sys
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transit.labels.reconstruct import service_day_start_ms

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "plot_delay_heatmap", REPO / "scripts" / "plot_delay_heatmap.py"
)
hm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = hm  # dataclasses look their module up here
spec.loader.exec_module(hm)

WED = date(2026, 11, 4)
SAT = date(2026, 11, 7)
HOLIDAY_WED = date(2026, 11, 11)


def rows(service_date: date, route: str, seconds_after_zero: int, delays) -> list[dict]:
    """Return label rows for one route at one scheduled time (GTFS seconds, may pass 24 h)."""
    zero = datetime.fromtimestamp(service_day_start_ms(service_date) / 1000, tz=timezone.utc)
    scheduled = zero + timedelta(seconds=seconds_after_zero)
    return [
        {
            "service_date": service_date,
            "scheduled_arrival_utc": scheduled,
            "delay_s": d,
            "route_short_name": route,
        }
        for d in delays
    ]


def table(*groups) -> pd.DataFrame:
    """Concatenate row groups into a labels-like frame."""
    frame = pd.DataFrame([r for g in groups for r in g])
    frame["scheduled_arrival_utc"] = pd.to_datetime(frame["scheduled_arrival_utc"], utc=True)
    return frame


EIGHT = 8 * 3600 + 900  # 08:15 local


def test_medians_counts_and_filters():
    """Medians are per (route, local hour) in minutes; weekends, holidays and 01-04 h drop out."""
    data = hm.heatmap_cells(
        table(
            rows(WED, "145", EIGHT, [i * 6 for i in range(30)]),  # median 87 s = 1.45 min
            rows(WED, "R5", EIGHT, [-60] * 29),  # 29 rows -> grey
            rows(WED, "145", 24 * 3600 + 1800, [120]),  # 24:30 -> 00:00 column
            rows(WED, "145", 26 * 3600, [999]),  # 02:00 local -> not a column
            rows(SAT, "145", EIGHT, [600] * 40),  # weekend
            rows(HOLIDAY_WED, "145", EIGHT, [600] * 40),  # Remembrance Day
            rows(WED, "99", EIGHT, [600] * 40),  # not a target route
        )
    )
    assert data.counts.loc["145", 8] == 30
    assert data.median_min.loc["145", 8] == pytest.approx(1.45)
    assert data.counts.loc["R5", 8] == 29 and data.median_min.loc["R5", 8] == -1.0
    assert data.counts.loc["145", 0] == 1 and data.median_min.loc["145", 0] == 2.0
    assert data.counts.to_numpy().sum() == 30 + 29 + 1
    assert data.days == [WED]
    assert list(data.counts.index) == list(hm.ROUTE_ORDER)
    assert list(data.counts.columns) == list(range(5, 24)) + [0]


def test_cells_under_30_are_masked():
    """Only cells with at least 30 labels keep a value in the drawn grid."""
    data = hm.heatmap_cells(
        table(
            rows(WED, "145", EIGHT, [60] * 30),
            rows(WED, "R5", EIGHT, [60] * 29),
        )
    )
    shown = data.shown
    assert shown.loc["145", 8] == 1.0
    assert np.isnan(shown.loc["R5", 8])
    assert int(shown.notna().to_numpy().sum()) == 1


def test_no_usable_labels_raise():
    """Only weekend rows -> ValueError rather than an empty figure."""
    with pytest.raises(ValueError, match="no weekday"):
        hm.heatmap_cells(table(rows(SAT, "145", EIGHT, [60] * 40)))


def test_text_colour_follows_cell_darkness():
    """White text on dark cells, black on light ones."""
    assert hm.text_color((0.02, 0.19, 0.38, 1.0)) == "white"
    assert hm.text_color((0.97, 0.97, 0.97, 1.0)) == "black"


def test_title_gives_the_window_and_the_days_in_the_data():
    """Title names the window, then the range and number of days that had labels."""
    days = [date(2026, 10, 13), date(2026, 10, 14), date(2026, 10, 16)]
    title = hm.title_for(days, "milestone1 train window 2026-10-11 to 2026-10-24")
    assert "milestone1 train window 2026-10-11 to 2026-10-24" in title
    assert "2026-10-13 to 2026-10-16" in title and "3 days" in title
    explore = hm.title_for(days, "all days, exploration only")
    assert "(all days, exploration only)" in explore


def test_plot_writes_a_14_by_6_5_inch_150_dpi_png(tmp_path):
    """The saved figure is 2100 x 975 pixels."""
    import matplotlib.image as mpimg

    data = hm.heatmap_cells(table(rows(WED, "145", EIGHT, [60] * 30)))
    path = hm.plot(data, tmp_path / "outputs" / hm.FILENAME, hm.title_for(data.days, "test"))
    assert mpimg.imread(path).shape[:2] == (975, 2100)


def test_route_names_follow_each_days_static_version(data_root, write_labels):
    """route_id R1 is route 145 in the October GTFS and R5 in a version saved Nov 10."""
    newer = data_root / "static" / "2026-11-10"
    newer.mkdir()
    with (
        zipfile.ZipFile(data_root / "static" / "2026-10-01" / "google_transit.zip") as old,
        zipfile.ZipFile(newer / "google_transit.zip", "w") as new,
    ):
        for name in ("stop_times.txt", "trips.txt"):
            new.writestr(name, old.read(name))
        new.writestr("routes.txt", "route_id,route_short_name\nR1,R5\nR2,145\n")
    write_labels(data_root, WED, {("T1", 1): 0})
    write_labels(data_root, date(2026, 11, 12), {("T1", 1): 0})
    labels = hm.add_route_names(hm.load_labels(data_root / "labels"), data_root / "static")
    names = dict(zip(labels["service_date"], labels["route_short_name"], strict=True))
    assert names == {WED: "145", date(2026, 11, 12): "R5"}


TRAIN_WED = date(2026, 11, 18)  # milestone1 train (and final train)
M1_TEST = date(2026, 11, 24)  # milestone1 test (and final calibration)
CALIBRATION = date(2026, 11, 25)  # final calibration (and milestone1 test)
HELD_OUT = date(2026, 11, 27)  # final held_out_test
ALL_DAYS = {TRAIN_WED, M1_TEST, CALIBRATION, HELD_OUT}


def write_every_window(data_root, write_labels) -> None:
    """Write one labels file in each split window (T1 = route 145, T2 = route R5)."""
    for day in ALL_DAYS:
        write_labels(data_root, day, {("T1", 1): 60, ("T1", 3): 120, ("T2", 1): 30})


def spy_on_reads(monkeypatch) -> set[date]:
    """Record the service date of every labels parquet file that is opened."""
    opened: set[date] = set()
    real_read = hm.pq.read_table

    def spy(path, *args, **kwargs):
        opened.add(date.fromisoformat(Path(path).stem))
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(hm.pq, "read_table", spy)
    return opened


def test_script_end_to_end(data_root, write_labels, capsys):
    """Labels -> PNG under outputs/ and a printed count table; all cells here are n<30."""
    # T1 (route 145) at 08:00 and 08:05; T2 (route R5) at 24:50 -> the 00:00 column.
    write_labels(data_root, TRAIN_WED, {("T1", 1): 60, ("T1", 3): 120, ("T2", 1): 30})
    assert hm.main(["--data-root", str(data_root)], root=REPO) == 0
    out = capsys.readouterr().out
    assert (data_root / "outputs" / "figure1_delay_heatmap.png").is_file()
    assert "labels used: 2026-11-18, 1 day" in out
    parts = [line.split() for line in out.splitlines()]
    counts = {p[0]: p[-1] for p in parts if p and p[0] in hm.ROUTE_ORDER}
    assert counts["145"] == "2" and counts["R5"] == "1"


def test_default_reads_only_the_milestone1_train_window(
    data_root, write_labels, monkeypatch, capsys
):
    """Default (--split milestone1): test, calibration and held_out_test days are never opened."""
    write_every_window(data_root, write_labels)
    opened = spy_on_reads(monkeypatch)
    assert hm.main(["--data-root", str(data_root)], root=REPO) == 0
    assert opened == {TRAIN_WED}
    assert "milestone1 train window 2026-11-14 to 2026-11-23" in capsys.readouterr().out


def test_final_split_never_reads_calibration_or_held_out(
    data_root, write_labels, monkeypatch, capsys
):
    """--split final plots its train window (Nov 14 - Nov 23) only."""
    write_every_window(data_root, write_labels)
    opened = spy_on_reads(monkeypatch)
    assert hm.main(["--split", "final", "--data-root", str(data_root)], root=REPO) == 0
    assert opened == {TRAIN_WED}
    assert "final train window 2026-11-14 to 2026-11-23" in capsys.readouterr().out


def test_default_with_only_test_days_fails_without_reading_them(
    data_root, write_labels, monkeypatch, capsys
):
    """No train-window labels -> exit 1; the test-window file is not opened as a fallback."""
    write_labels(data_root, M1_TEST, {("T1", 1): 60})
    opened = spy_on_reads(monkeypatch)
    assert hm.main(["--data-root", str(data_root)], root=REPO) == 1
    assert opened == set()
    assert "no labels files" in capsys.readouterr().err


def test_all_days_reads_every_labelled_day(data_root, write_labels, monkeypatch, capsys):
    """--all-days opens every labels file and marks the title as exploration only."""
    write_every_window(data_root, write_labels)
    opened = spy_on_reads(monkeypatch)
    assert hm.main(["--all-days", "--data-root", str(data_root)], root=REPO) == 0
    assert opened == ALL_DAYS
    assert "(all days, exploration only)" in capsys.readouterr().out


def test_start_end_override_the_window(data_root, write_labels, monkeypatch, capsys):
    """--start/--end replace the split window, and the title says so."""
    write_every_window(data_root, write_labels)
    opened = spy_on_reads(monkeypatch)
    argv = ["--start", "2026-11-20", "--end", "2026-11-24", "--data-root", str(data_root)]
    assert hm.main(argv, root=REPO) == 0
    assert opened == {M1_TEST}
    assert "window 2026-11-20 to 2026-11-24 (--start/--end)" in capsys.readouterr().out


def test_all_days_cannot_be_combined_with_start_or_end():
    """--all-days with --start or --end is a usage error."""
    with pytest.raises(SystemExit):
        hm.main(["--all-days", "--start", "2026-10-20"], root=REPO)


def test_script_fails_on_missing_labels(tmp_path, capsys):
    """No labels folder -> exit 1 with a clear message, and no figure."""
    assert hm.main(["--data-root", str(tmp_path)], root=REPO) == 1
    assert "no labels files" in capsys.readouterr().err
    assert not (tmp_path / "outputs").exists()
    assert hm.main(["--all-days", "--data-root", str(tmp_path)], root=REPO) == 1


def test_script_fails_on_missing_static_gtfs(tmp_path, write_labels, capsys):
    """Labels but no static GTFS to name the routes -> exit 1."""
    write_labels(tmp_path, TRAIN_WED, {("T1", 1): 60})
    assert hm.main(["--data-root", str(tmp_path)], root=REPO) == 1
    assert "no static GTFS" in capsys.readouterr().err
