"""Tests for transit.features.build on small hand-built tables (fixtures in conftest.py)."""

from datetime import date

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from transit.features import build as fb

ALL_T1 = {("T1", 1): 60, ("T1", 3): 120, ("T1", 7): -30}
DAY = date(2026, 11, 5)  # Thursday


def test_local_hour_uses_vancouver_time():
    """UTC instants map to the America/Vancouver wall-clock hour."""
    utc = pd.Series(
        pd.to_datetime(
            [
                "2026-10-20T15:30:00Z",  # Tue 08:30 local
                "2026-11-14T07:30:00Z",  # Sat 00:30 local (Fri 23:30 would be UTC-8)
                "2026-11-02T06:30:00Z",  # Sun Nov 1 23:30: no clock change on Nov 1 (UTC-7)
                "2027-01-15T20:00:00Z",  # Fri 13:00 local, still UTC-7 in winter
            ],
            utc=True,
        )
    )
    assert fb.local_hour(utc).tolist() == [8, 0, 23, 13]


def test_day_of_week_comes_from_the_service_date():
    """Service dates map to day of week, 0 = Monday (Wed Nov 11, Sat Nov 14, Sun Nov 1)."""
    days = [date(2026, 11, 11), date(2026, 11, 14), date(2026, 11, 1)]
    assert fb.service_day_of_week(days).tolist() == [2, 5, 6]
    assert fb.service_day_of_week(pd.to_datetime(["2026-11-16"])).tolist() == [0]


def test_holiday_flag_marks_thanksgiving_and_remembrance_day_only():
    """Oct 12 and Nov 11 are holidays; the days around them are not."""
    days = [date(2026, 10, 11), date(2026, 10, 12), date(2026, 11, 11), date(2026, 11, 12)]
    assert fb.holiday_flags(days).tolist() == [False, True, True, False]
    assert fb.holiday_flags(pd.to_datetime(["2026-11-11"])).tolist() == [True]


def test_post_midnight_stop_keeps_its_service_day(schedule, make_labels):
    """25:10 on service date Wed Nov 11: Wednesday, hour 1, holiday (clock says Thu 01:10)."""
    features = fb.build_features(make_labels(date(2026, 11, 11), {("T2", 2): 0}), schedule)
    row = features.iloc[0]
    assert bool(row["is_holiday"]) is True
    assert (row["hour_local"], row["day_of_week"]) == (1, 2)
    assert row["service_date"] == date(2026, 11, 11)


def test_position_and_minutes_since_trip_start(schedule, make_labels):
    """Non-consecutive sequences 1, 3, 7 sit at 0, 0.5 and 1 of the trip, 0/5/10 min in."""
    features = fb.build_features(make_labels(DAY, ALL_T1), schedule).sort_values("stop_sequence")
    assert features["stop_frac"].tolist() == [0.0, 0.5, 1.0]
    assert features["minutes_since_trip_start"].tolist() == [0.0, 5.0, 10.0]
    assert features["hour_local"].tolist() == [8, 8, 8]
    assert features["day_of_week"].tolist() == [3, 3, 3]
    assert features["delay_s"].tolist() == [60, 120, -30]


def test_trip_start_comes_from_the_schedule_not_the_labelled_stops(schedule, make_labels):
    """Only the last stop labelled: it is still 10 min after the scheduled start, at position 1."""
    features = fb.build_features(make_labels(DAY, {("T1", 7): 0}), schedule)
    assert features[["stop_frac", "minutes_since_trip_start"]].iloc[0].tolist() == [1.0, 10.0]


def test_post_midnight_minutes_since_start(schedule, make_labels):
    """24:50 -> 25:10 is 20 minutes, across the calendar day boundary."""
    features = fb.build_features(make_labels(DAY, {("T2", 1): 0, ("T2", 2): 0}), schedule)
    assert sorted(features["minutes_since_trip_start"]) == [0.0, 20.0]


def test_label_missing_from_schedule_raises(schedule, make_labels):
    """A labelled stop that the static GTFS does not have fails loudly."""
    labels = make_labels(DAY, {("T1", 1): 0})
    labels["stop_sequence"] = 99
    with pytest.raises(ValueError, match="not in the static schedule"):
        fb.build_features(labels, schedule)


def test_no_live_columns_in_model_inputs(schedule, make_labels):
    """Inputs are exactly the planning-time features; no live column or the target is among them."""
    features = fb.build_features(make_labels(DAY, ALL_T1), schedule)
    inputs = fb.model_inputs(features)
    assert list(inputs.columns) == list(fb.FEATURE_COLUMNS)
    assert not set(inputs.columns) & fb.LIVE_COLUMNS
    for live in ("observed_arrival_utc", "label_age_s", "vp_arrival_utc", "label_source"):
        assert live not in features.columns


def test_inputs_do_not_change_when_live_values_change(schedule, make_labels):
    """Changing every live column of the labels leaves the model inputs identical."""
    labels = make_labels(DAY, ALL_T1)
    before = fb.model_inputs(fb.build_features(labels, schedule))
    shifted = labels.assign(
        observed_arrival_utc=labels["observed_arrival_utc"] + pd.Timedelta(minutes=30),
        label_age_s=999,
        vp_arrival_utc=labels["scheduled_arrival_utc"],
        label_source="vehicle_position",
        delay_s=labels["delay_s"] + 1800,
    )
    after = fb.model_inputs(fb.build_features(shifted, schedule))
    pd.testing.assert_frame_equal(before, after)


@pytest.mark.parametrize(
    "column",
    ["delay_s", "label_age_s", "vp_arrival_utc", "observed_arrival_utc", "prev_stop_delay_s"],
)
def test_live_column_check_fails_loudly(column):
    """assert_no_live_inputs raises for live columns, the target and delay-derived names."""
    with pytest.raises(fb.LiveFeatureError, match=column):
        fb.assert_no_live_inputs(["route_id", "hour_local", column])


def test_planning_time_features_pass_the_check():
    """The feature list itself passes the live-column check."""
    fb.assert_no_live_inputs(fb.FEATURE_COLUMNS)


def test_empty_labels_give_an_empty_features_table(schedule, make_labels):
    """No labels -> empty table with the features columns."""
    features = fb.build_features(make_labels(DAY, {}), schedule)
    assert features.empty
    assert list(features.columns) == fb.FEATURES_SCHEMA.names


def test_build_day_features_writes_parquet(data_root, write_labels):
    """build_day_features reads labels + static GTFS and writes features/<date>.parquet."""
    write_labels(data_root, DAY, ALL_T1)
    path, rows = fb.build_day_features(
        DAY, data_root / "labels", data_root / "static", data_root / "features"
    )
    assert path == data_root / "features" / "2026-11-05.parquet" and rows == 3
    table = pq.read_table(path)
    assert table.schema.equals(fb.FEATURES_SCHEMA)
    assert np.allclose(sorted(table["stop_frac"].to_pylist()), [0.0, 0.5, 1.0])


def test_build_day_features_needs_static_gtfs(tmp_path, write_labels):
    """No static GTFS on or before the date -> FileNotFoundError."""
    write_labels(tmp_path, DAY, ALL_T1)
    with pytest.raises(FileNotFoundError, match="no static GTFS"):
        fb.build_day_features(DAY, tmp_path / "labels", tmp_path / "static", tmp_path / "features")


def test_ensure_features_rebuilds_only_missing_or_stale(data_root, write_labels):
    """A features file newer than its labels is reused; a missing one is built."""
    write_labels(data_root, DAY, ALL_T1)
    (path,) = fb.ensure_features([DAY], data_root)
    first = path.stat().st_mtime_ns
    fb.ensure_features([DAY], data_root)
    assert path.stat().st_mtime_ns == first
