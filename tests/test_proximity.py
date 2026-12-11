"""Tests for GPS-proximity arrivals (src/transit/labels/proximity.py) and
scripts/validate_proximity.py (its validation gate)."""

import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transit.labels import proximity as px

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "validate_proximity", REPO / "scripts" / "validate_proximity.py"
)
validate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = validate
spec.loader.exec_module(validate)

STOP_LAT, STOP_LON = 49.0, -122.0
COORDS = pd.DataFrame(
    {"stop_lat": [STOP_LAT, 49.01], "stop_lon": [STOP_LON, -122.0]}, index=["END", "MID"]
)
M_PER_DEG_LAT = 111_195.0


def pos(poll_s, trip, metres_south, seq, vehicle="V1", ts_s=None):
    """A vehicle position metres_south of the END stop (same longitude)."""
    return {
        "poll_time_utc": poll_s * 1000.0,
        "vehicle_id": vehicle,
        "trip_id": trip,
        "latitude": STOP_LAT - metres_south / M_PER_DEG_LAT,
        "longitude": STOP_LON,
        "current_stop_sequence": float(seq),
        "obs_ms": (ts_s if ts_s is not None else poll_s - 30) * 1000.0,
    }


def target(trip="T1", stop="END", prev=4):
    """One target stop of a trip, its previous scheduled stop_sequence being prev."""
    return pd.DataFrame({"trip_id": [trip], "stop_id": [stop], "prev_sequence": [float(prev)]})


def test_first_position_within_the_radius_gives_the_arrival():
    """Positions 300 m, 120 m, 60 m and 10 m away: with R = 75 m the arrival is the 60 m
    position's vehicle timestamp; with R = 150 m the 120 m one; with R = 5 m none."""
    positions = pd.DataFrame(
        [
            pos(100, "T1", 300, 4),
            pos(220, "T1", 120, 4),
            pos(340, "T1", 60, 4),
            pos(460, "T1", 10, 4),
        ]
    )
    switches = px.switch_times(positions)
    assert px.proximity_arrivals(positions, target(), COORDS, switches, 75)[0] == 310_000
    assert px.proximity_arrivals(positions, target(), COORDS, switches, 150)[0] == 190_000
    assert np.isnan(px.proximity_arrivals(positions, target(), COORDS, switches, 5)[0])


def test_position_before_the_previous_stop_is_ignored():
    """A route that starts where it ends: the bus sits 20 m from END at the start (heading to
    stop 2) and comes back 40 m away when heading to stop 5 (past stop 4): the later one counts."""
    positions = pd.DataFrame([pos(100, "T1", 20, 2), pos(700, "T1", 500, 4), pos(900, "T1", 40, 5)])
    out = px.proximity_arrivals(positions, target(prev=4), COORDS, px.switch_times(positions), 75)
    assert out[0] == 870_000


def test_vehicle_switching_trips_before_reaching_the_stop_leaves_it_unresolved():
    """V1 reports T2 from poll 400 on; a later T1 position near END (a stale trip_id) does not
    count. T2's own positions never resolve T1."""
    rows = [
        pos(100, "T1", 400, 4),
        pos(400, "T2", 30, 1),
        pos(520, "T1", 20, 5),
        pos(640, "T2", 900, 2),
    ]
    positions = pd.DataFrame(rows)
    switches = px.switch_times(positions)
    assert switches["T1"] == 400_000 and switches["T2"] == np.inf
    assert np.isnan(px.proximity_arrivals(positions, target(), COORDS, switches, 75)[0])


def test_switch_times_are_per_vehicle():
    """Another vehicle's next trip is not a switch for T1."""
    positions = pd.DataFrame([pos(100, "T1", 400, 4), pos(200, "T9", 30, 1, vehicle="V2")])
    assert px.switch_times(positions) == {"T1": np.inf, "T9": np.inf}


def test_previous_sequences_and_first_last_flags():
    """prev_sequence is the previous scheduled stop_sequence; first and last are flagged."""
    schedule = pd.DataFrame(
        {"trip_id": ["T", "T", "T"], "stop_sequence": [3, 1, 7], "stop_id": ["b", "a", "c"]}
    )
    s = px.previous_sequences(schedule)
    assert s["stop_sequence"].tolist() == [1, 3, 7]
    assert np.isnan(s["prev_sequence"][0]) and s["prev_sequence"].tolist()[1:] == [1.0, 3.0]
    assert s["is_first"].tolist() == [True, False, False]
    assert s["is_last"].tolist() == [False, False, True]


def test_gate_picks_the_best_radius_and_applies_both_thresholds():
    """Best R = the highest coverage among radii with median abs <= 90 s; it passes only with
    coverage >= 70%."""
    rows = [
        {"radius_m": 50, "abs_median_s": 30, "coverage": 0.17},
        {"radius_m": 100, "abs_median_s": 31, "coverage": 0.25},
        {"radius_m": 200, "abs_median_s": 95, "coverage": 0.90},
    ]
    best, passed = validate.gate(rows)
    assert best["radius_m"] == 100 and not passed
    rows[1]["coverage"] = 0.75
    assert validate.gate(rows) == (rows[1], True)
    best, passed = validate.gate([{"radius_m": 75, "abs_median_s": 120, "coverage": 0.9}])
    assert best["radius_m"] == 75 and not passed


def test_summary_statistics_by_hand():
    """Coverage over all middle stops; signed and absolute quantiles over resolved ones."""
    diffs = np.array([10.0, -20.0, np.nan, 40.0])
    s = validate.summarise(diffs, np.array([True, False]), 75)
    assert s["coverage"] == 0.75 and s["signed_median_s"] == 10 and s["abs_median_s"] == 20
    assert s["final_stop_coverage"] == 0.5


def test_validation_refuses_days_outside_the_train_window(tmp_path):
    """Calibration or held-out days are refused; train days are accepted."""
    with pytest.raises(ValueError):
        validate.check_train_days([date(2026, 11, 26)], REPO, tmp_path)
    validate.check_train_days([date(2026, 11, 18)], REPO, tmp_path)
