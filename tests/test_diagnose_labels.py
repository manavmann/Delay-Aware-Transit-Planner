"""Tests for scripts/diagnose_labels.py on hand-built polls, positions and labels."""

import importlib.util
import sys
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transit.labels import reconstruct as rc
from transit.logger.poll import TRIP_UPDATE_SCHEMA, VEHICLE_POSITION_SCHEMA, write_part

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "diagnose_labels", REPO / "scripts" / "diagnose_labels.py"
)
dl = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dl
spec.loader.exec_module(dl)

DAY = date(2026, 11, 5)
T0 = 1_800_000_000_000.0  # an arbitrary UTC ms origin for hand-built rows


def test_to_ms_keeps_missing_as_nan():
    """Timestamps become UTC ms; missing values become NaN."""
    stamps = [datetime(1970, 1, 1, 0, 0, 1, tzinfo=timezone.utc), None]
    ms = dl.to_ms(stamps)
    assert ms[0] == 1000.0 and np.isnan(ms[1])


def test_describe_and_pct():
    """describe reports n, median, p10, p90; empty input says n=0; pct handles empty masks."""
    assert dl.describe([]) == "n=0"
    assert dl.describe([0, 10, 20, np.nan]).startswith("n=3  median 10")
    assert dl.pct([True, False]) == "50.0%" and dl.pct([]) == "n/a"


def test_delay_histogram_bins_are_half_open():
    """Values land in [lo, hi); percentages are of all rows, including out-of-range ones."""
    hist = dl.delay_histogram([-300, -1, 0, 14, 15, 300], lo=-300, hi=300, step=15)
    assert len(hist) == 40
    by_lo = hist.set_index("lo")["rows"]
    assert by_lo[-300] == 1 and by_lo[-15] == 1 and by_lo[0] == 2 and by_lo[15] == 1
    assert hist["rows"].sum() == 5  # +300 is outside [-300, 300)
    assert hist.set_index("lo").loc[0, "pct"] == pytest.approx(100 * 2 / 6)


def tu_rows():
    """Stop 1 listed at polls 0 and 150 s; stop 2 listed at 0, 150 and 300 s (the last poll)."""
    rows = []
    for k, pred1, pred2 in ((0, 100, 400), (1, 120, 410)):
        poll = T0 + 150_000 * k
        rows.append(
            {
                "trip_id": "T",
                "stop_sequence": 1,
                "poll_time_utc": poll,
                "predicted_arrival_utc": T0 + pred1 * 1000,
            }
        )
        rows.append(
            {
                "trip_id": "T",
                "stop_sequence": 2,
                "poll_time_utc": poll,
                "predicted_arrival_utc": T0 + pred2 * 1000,
            }
        )
    rows.append(
        {
            "trip_id": "T",
            "stop_sequence": 2,
            "poll_time_utc": T0 + 300_000,
            "predicted_arrival_utc": T0 + 420_000,
        }
    )
    return pd.DataFrame(rows)


POLLS = T0 + np.array([0.0, 150_000, 300_000])


def test_last_listings_finds_next_poll_and_previous_prediction():
    """The last listing, its prediction, the one before it, and the next poll (NaN at the end)."""
    out = dl.last_listings(tu_rows(), POLLS).set_index("stop_sequence")
    assert out.loc[1, "last_poll_ms"] == T0 + 150_000
    assert out.loc[1, "pred_ms"] == T0 + 120_000 and out.loc[1, "prev_pred_ms"] == T0 + 100_000
    assert out.loc[1, "next_poll_ms"] == T0 + 300_000
    assert np.isnan(out.loc[2, "next_poll_ms"])


def labels_frame(obs_s, sched_s=(0, 0), vp_s=(np.nan, np.nan), source="trip_update"):
    """Return two label rows for trip T stops 1 and 2 with times in seconds after T0."""
    return pd.DataFrame(
        {
            "trip_id": ["T", "T"],
            "stop_sequence": [1, 2],
            "label_source": [source, source],
            "obs_ms": [T0 + s * 1000 for s in obs_s],
            "sched_ms": [T0 + s * 1000 for s in sched_s],
            "vp_ms": [T0 + s * 1000 for s in vp_s],
        }
    )


def test_estimators_a_b_c():
    """Stop 1's prediction (120 s) is before its last listing (150 s): B = 150, C = midpoint of
    150 and 300 = 225. Stop 2 has no later poll, so C keeps A; B still takes max(A, 300)."""
    lab = labels_frame(obs_s=(120, 420))
    est = dl.estimators(lab, dl.last_listings(tu_rows(), POLLS))
    assert list(est["A"]) == [T0 + 120_000, T0 + 420_000]
    assert list(est["B"]) == [T0 + 150_000, T0 + 420_000]
    assert list(est["C"]) == [T0 + 225_000, T0 + 420_000]


def test_estimators_keep_a_for_vehicle_position_labels():
    """Rows labelled from vehicle positions are not changed by B or C."""
    lab = labels_frame(obs_s=(120, 420), source="vehicle_position")
    est = dl.estimators(lab, dl.last_listings(tu_rows(), POLLS))
    assert list(est["B"]) == list(est["A"]) and list(est["C"]) == list(est["A"])


def vp_frame(points):
    """Return vehicle positions for trip T from (seconds after T0, current_stop_sequence)."""
    return pd.DataFrame(
        {
            "trip_id": "T",
            "poll_time_utc": [T0 + s * 1000 for s, _ in points],
            "obs_ms": [T0 + s * 1000 for s, _ in points],
            "current_stop_sequence": [float(q) for _, q in points],
            "current_status": "IN_TRANSIT_TO",
        }
    )


def test_vp_bounds_strict_ignores_in_transit_to_the_stop_itself():
    """In transit to 1 at 0 s, to 2 at 100 s, to 3 at 250 s. For stop 2 the strict lower bound
    is 0 s (still heading to stop 1); the loose one is 100 s (heading to stop 2)."""
    lab = labels_frame(obs_s=(50, 200))
    strict, loose = dl.vp_bounds(lab, vp_frame([(0, 1), (100, 2), (250, 3)]))
    assert np.isnan(strict[0]) and loose[0] == T0  # stop 1: nothing strictly before it
    assert strict[1] == T0 and loose[1] == T0 + 100_000


def test_vp_bounds_ignore_the_same_trip_id_on_another_day():
    """Positions of trip T's run a day earlier (it reached stop 3) must not give today's lower
    bound or hide today's positions; only positions within an hour of T's schedule count."""
    lab = labels_frame(obs_s=(50, 200))
    day = 86_400
    yesterday = [(-day, 1), (-day + 100, 2), (-day + 250, 3)]
    strict, loose = dl.vp_bounds(lab, vp_frame(yesterday + [(0, 1), (100, 2), (250, 3)]))
    assert np.isnan(strict[0]) and loose[0] == T0
    assert strict[1] == T0 and loose[1] == T0 + 100_000
    only_yesterday, _ = dl.vp_bounds(lab, vp_frame(yesterday))
    assert np.isnan(only_yesterday).all()


def test_vp_bounds_empty_positions():
    """No positions gives NaN bounds."""
    lab = labels_frame(obs_s=(50, 200))
    strict, loose = dl.vp_bounds(lab, vp_frame([]))
    assert np.isnan(strict).all() and np.isnan(loose).all()


def test_estimator_table_bracket_and_delay_columns():
    """Delay, zero share, late share and the bracket shares per estimator."""
    lab = labels_frame(obs_s=(0, 300), sched_s=(0, 100), vp_s=(60, 250))
    est = {"A": lab["obs_ms"].to_numpy(), "B": lab["obs_ms"].to_numpy() + 30_000}
    lower = np.array([T0 - 10_000, T0 + 100_000])
    table = dl.estimator_table(lab, est, lower)
    assert table.loc["A", "rows"] == 2
    assert table.loc["A", "pct_zero"] == 50 and table.loc["A", "pct_late3"] == 50
    assert table.loc["A", "pct_too_late"] == 50 and table.loc["A", "pct_too_early"] == 0
    assert table.loc["B", "vp_diff_median"] == pytest.approx((-30 + 80) / 2)
    only_first = dl.estimator_table(lab, est, lower, rows=[True, False])
    assert only_first.loc["A", "rows"] == 1 and only_first.loc["A", "pct_too_late"] == 0


def write_static(folder: Path, timepoint: bool = True) -> None:
    """Write a GTFS zip: trip T1 stops 0 (origin), 1, 3 at 07:55, 08:00, 08:05."""
    folder.mkdir(parents=True, exist_ok=True)
    head = "trip_id,arrival_time,departure_time,stop_id,stop_sequence"
    rows = [
        ("T1", "07:55:00", "S0", 0, 1),
        ("T1", "08:00:00", "S1", 1, 0),
        ("T1", "08:05:00", "S3", 3, 1),
    ]
    lines = [head + (",timepoint" if timepoint else "")]
    for trip, t, stop, seq, tp in rows:
        lines.append(f"{trip},{t},{t},{stop},{seq}" + (f",{tp}" if timepoint else ""))
    with zipfile.ZipFile(folder / "google_transit.zip", "w") as archive:
        archive.writestr("stop_times.txt", "\n".join(lines) + "\n")
        archive.writestr("trips.txt", "route_id,trip_id\nR1,T1\n")


def test_load_static_origin_and_timepoint(tmp_path):
    """is_origin marks the lowest stop_sequence; a missing timepoint column gives NaN."""
    write_static(tmp_path / "static" / "2026-11-01")
    st = dl.load_static(tmp_path / "static", DAY).set_index("stop_sequence")
    assert st["is_origin"].tolist() == [True, False, False]
    assert st["timepoint"].tolist() == [1, 0, 1]
    write_static(tmp_path / "other" / "2026-11-01", timepoint=False)
    assert dl.load_static(tmp_path / "other", DAY)["timepoint"].isna().all()
    with pytest.raises(FileNotFoundError):
        dl.load_static(tmp_path / "missing", DAY)


def local(h: int, m: int, s: int = 0) -> datetime:
    """Return a UTC time for h:m:s local (UTC-7) on DAY."""
    return datetime(2026, 11, 5, h, m, s, tzinfo=timezone.utc) + timedelta(hours=7)


def write_data_root(root: Path) -> None:
    """Write polls for T1 (stop 1 then stop 3), positions, static GTFS and the labels file."""
    for k in range(6):
        poll = local(7, 55) + timedelta(seconds=150 * k)
        rows = []
        if poll < local(8, 1):
            rows.append((1, local(8, 0)))
        if poll < local(8, 6):
            rows.append((3, local(8, 5, 30)))
        rows = rows or [(9, poll)]  # keep the poll even when T1 is gone
        tu = [
            {
                "poll_time_utc": poll,
                "feed_time_utc": poll,
                "trip_id": "T1" if seq != 9 else "X",
                "route_id": "R1",
                "start_date": "20261105",
                "stop_id": None,
                "stop_sequence": seq,
                "predicted_arrival_utc": pred,
                "delay_s": None,
                "time_source": "arrival",
                "schedule_relationship": "SCHEDULED",
            }
            for seq, pred in rows
        ]
        write_part(
            tu, root / "parsed" / f"{poll:%Y-%m-%d}" / "trip_updates", poll, TRIP_UPDATE_SCHEMA
        )
        position = {
            "poll_time_utc": poll,
            "vehicle_id": "B1",
            "trip_id": "T1",
            "route_id": "R1",
            "latitude": 49.2,
            "longitude": -122.9,
            "current_stop_sequence": 1 if k < 2 else 3,
            "current_status": "IN_TRANSIT_TO",
            "timestamp_utc": poll - timedelta(seconds=20),
        }
        write_part(
            [position],
            root / "parsed" / f"{poll:%Y-%m-%d}" / "vehicle_positions",
            poll,
            VEHICLE_POSITION_SCHEMA,
        )
    write_static(root / "static" / "2026-11-01")
    rc.build_day(DAY, root / "parsed", root / "raw", root / "static", root / "labels")


def test_main_prints_every_section(tmp_path, capsys):
    """End to end on a tiny data root: every section and all three estimators are printed."""
    write_data_root(tmp_path)
    assert dl.main(["--date", "2026-11-05", "--data-root", str(tmp_path)], REPO) == 0
    out = capsys.readouterr().out
    for n in range(1, 8):
        assert f"=== {n}." in out
    assert "labels 2 " in out
    for name in ("A", "B", "C"):
        assert f"\n    {name} " in out


def test_main_missing_labels_returns_1(tmp_path, capsys):
    """A date without a labels file is reported, not raised."""
    assert dl.main(["--date", "2026-11-05", "--data-root", str(tmp_path)], REPO) == 1
    assert "ERROR" in capsys.readouterr().err
