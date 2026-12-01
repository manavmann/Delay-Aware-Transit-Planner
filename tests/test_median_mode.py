"""Tests for median-delay planning (planner/delays.py) with a stub delay model."""

import importlib.util
import json
import os
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from planner_feeds import FIVE_WAYS, FRI, STOPS, TZ, hms, make_feed

from transit.features.build import FEATURE_COLUMNS
from transit.planner import astar, delays, graph, kpaths

REPO = Path(__file__).resolve().parents[1]


class StubModel:
    """Predicts q50 from a {(route_id, stop_id) or stop_id: seconds} table (default 0), with
    fixed spreads around it, and records the rows it was asked about."""

    def __init__(self, medians: dict, default: float = 0.0):
        """Store the medians."""
        self.medians = medians
        self.default = default
        self.calls: list[pd.DataFrame] = []

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Return an (n, 5) array of q05..q95."""
        self.calls.append(rows)
        q50 = np.array(
            [
                self.medians.get((r, s), self.medians.get(s, self.default))
                for r, s in zip(rows["route_id"], rows["stop_id"], strict=True)
            ],
            dtype=float,
        )
        return np.column_stack([q50 - 60, q50 - 30, q50, q50 + 30, q50 + 60])


def median_graph(model, trips=FIVE_WAYS, rail=()):
    """Build a MedianGraph for FRI; routes listed in rail are treated as rail."""
    feed = make_feed(STOPS, trips)
    rail_ids = {f"R{r}" for r in rail}
    bus_ids = set(feed.routes["route_id"]) - rail_ids
    transfers = graph.build_transfers(feed.stops, 400, 1.2, 60)
    stops = set(feed.stops["stop_id"])
    return delays.build_median_graph(feed, FRI, bus_ids, rail_ids, stops, transfers, model)


def plan(mg, k=5, dominance=True):
    """Plan O -> D at 7:58 on the median graph with scheduled times mapped back."""
    return kpaths.plan_k(
        mg.graph,
        "10000",
        "10003",
        hms("7:58"),
        k=k,
        tz=TZ,
        whole_station=False,
        scheduled_times=mg.scheduled_times,
        dominance=dominance,
    )


def test_median_mode_shifts_arrivals_by_the_model_median():
    """+120 s at D and +60 s at X: expected = scheduled + median; scheduled_* unchanged."""
    model = StubModel({"D": 120, "X": 60})
    result = plan(median_graph(model))
    first = result.itineraries[0]["legs"][0]
    assert first["route_short_name"] == "1"
    assert first["scheduled_departure"] == "2026-11-13T08:00:00-07:00"
    assert first["expected_departure"] == "2026-11-13T08:00:00-07:00"
    assert first["scheduled_arrival"] == "2026-11-13T08:20:00-07:00"
    assert first["expected_arrival"] == "2026-11-13T08:22:00-07:00"
    assert result.itineraries[0]["total_travel_time_s"] == hms("8:22") - hms("7:58")
    transfer = result.itineraries[1]["legs"]
    assert [leg["expected_arrival"][11:16] for leg in transfer] == ["08:11", "08:27"]
    assert [leg["scheduled_arrival"][11:16] for leg in transfer] == ["08:10", "08:25"]
    assert len(model.calls) == 1  # predicted once for the whole day


def test_median_mode_can_reorder_itineraries():
    """A route 1 median of +10 min at D (8:30) drops it behind the 2+3 transfer (8:25) and
    route 4 (8:28)."""
    result = plan(median_graph(StubModel({("R1", "D"): 600})), k=3)
    firsts = [it["legs"][0]["route_short_name"] for it in result.itineraries]
    assert firsts == ["2", "4", "1"]
    assert result.itineraries[2]["legs"][0]["expected_arrival"][11:16] == "08:30"


# Route 1 arrives 8:20; route 2 then route 3 at X arrives 8:18 on the schedule.
TIE_TRIPS = [
    ("A1", "1", [("O", "8:00"), ("D", "8:20")]),
    ("B", "2", [("O", "8:02"), ("X", "8:10")]),
    ("C", "3", [("X", "8:12"), ("D", "8:18")]),
]


def test_dominance_compares_expected_arrivals_in_median_mode():
    """A +2 min median on route 3 at D makes both ways expected at 8:20; the 1-transfer one is
    then dominated. On the schedule (no shift) they arrive at different times and both stay."""
    shifted = median_graph(StubModel({("R3", "D"): 120}), trips=TIE_TRIPS)
    result = plan(shifted)
    assert [it["legs"][0]["route_short_name"] for it in result.itineraries] == ["1"]
    kept = plan(shifted, dominance=False)
    assert [it["n_transfers"] for it in kept.itineraries] == [0, 1]
    transfer = kept.itineraries[1]["legs"][-1]
    assert transfer["scheduled_arrival"][11:16] == "08:18"
    assert transfer["expected_arrival"][11:16] == "08:20"
    unshifted = plan(median_graph(StubModel({}), trips=TIE_TRIPS))
    assert [it["n_transfers"] for it in unshifted.itineraries] == [1, 0]


def test_prediction_rows_are_planning_time_inputs_only():
    """The model sees exactly the feature input columns, with the right calendar values."""
    model = StubModel({})
    median_graph(model)
    rows = model.calls[0]
    assert list(rows.columns) == list(FEATURE_COLUMNS)
    f_row = rows[(rows["route_id"] == "R5") & (rows["stop_id"] == "Y")].iloc[0]
    assert f_row["stop_frac"] == 0.5 and f_row["minutes_since_trip_start"] == 14.0
    assert f_row["hour_local"] == 8 and f_row["day_of_week"] == FRI.weekday()
    assert not f_row["is_holiday"]
    holiday = delays.prediction_rows(
        delays.planner_stop_times(make_feed(STOPS, FIVE_WAYS), FRI, {"R1"}, set()),
        date(2026, 11, 11),
    )
    assert holiday["is_holiday"].all()


def test_rail_keeps_its_schedule():
    """Rail trips are not sent to the model and are not shifted."""
    model = StubModel({}, default=300)
    mg = median_graph(model, rail=["1"])
    assert "R1" not in set(model.calls[0]["route_id"])
    a1 = mg.times.loc[["A1"]]
    assert (a1["arr_shift"] == a1["arrival_s"]).all()
    b = mg.times.loc[["B"]]
    assert (b["arr_shift"] == b["arrival_s"] + 300).all()


def test_shift_keeps_times_in_order_and_non_negative():
    """A negative median cannot put a stop before the previous departure or before 0."""
    st = pd.DataFrame(
        {
            "trip_id": ["T", "T", "T", "U"],
            "arrival_s": [100, 200, 300, 10],
            "departure_s": [130, 200, 300, 10],
        }
    )
    out = delays.shift_times(st, np.array([0, -150, 20, -50]))
    assert out["arr_shift"].tolist() == [100, 130, 320, 0]
    assert out["dep_shift"].tolist() == [130, 130, 320, 0]


def test_heuristic_stays_admissible_with_negative_medians():
    """Early buses (negative medians) raise the graph's max speed, so A* still equals Dijkstra."""
    mg = median_graph(StubModel({"D": -240, "X": -120}))
    g = mg.graph
    o, d = [g.stop_ids.index("O")], [g.stop_ids.index("D")]
    exact = astar.find_path(g, o, d, hms("7:58"), use_heuristic=False)
    assert astar.find_path(g, o, d, hms("7:58")).arrival == exact.arrival
    h = astar.heuristic_s(g, d)
    assert h[o[0]] <= exact.arrival - hms("7:58")


def test_walk_leg_scheduled_times_follow_the_previous_ride():
    """A walk after a ride starts at that ride's scheduled arrival and keeps its length."""
    mg = median_graph(StubModel({"D": 120}))
    g = mg.graph
    a1 = g.trip_ids.index("A1")
    o, d = g.stop_ids.index("O"), g.stop_ids.index("D")
    legs = [["ride", a1, o, hms("8:00"), d, hms("8:22")], ["walk", None, d, hms("8:22"), o, 30]]
    legs[1][5] = hms("8:22") + 300
    assert mg.scheduled_times(legs) == [
        (hms("8:00"), hms("8:20")),
        (hms("8:20"), hms("8:25")),
    ]


def test_find_model_newest_explicit_and_missing(tmp_path):
    """Newest quantile_*.json wins; an explicit path must exist; none at all fails clearly."""
    with pytest.raises(FileNotFoundError, match="needs a trained quantile model"):
        delays.find_model(tmp_path / "models")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        delays.find_model(tmp_path, tmp_path / "nope.json")
    old, new = tmp_path / "quantile_a_val.json", tmp_path / "quantile_b_val.json"
    old.write_text("{}")
    new.write_text("{}")
    os.utime(old, (1, 1))
    assert delays.find_model(tmp_path) == new
    assert delays.find_model(tmp_path, old) == old


def load_plan_trip():
    """Import scripts/plan_trip.py."""
    spec = importlib.util.spec_from_file_location("plan_trip", REPO / "scripts" / "plan_trip.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["plan_trip"] = module
    spec.loader.exec_module(module)
    return module


ARGS = ["--from", "10000", "--to", "10003", "--date", "2026-11-13", "--time", "07:58"]


def test_plan_trip_median_without_model_fails_clearly(tmp_path, monkeypatch, capsys):
    """No model under <repo>/data/models: exit 1 with the path, and no schedule fallback."""
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    plan_trip = load_plan_trip()
    monkeypatch.setattr(plan_trip, "find_repo_root", lambda: tmp_path)
    called = []
    monkeypatch.setattr(plan_trip, "load_graph", lambda *a: called.append(a))
    assert plan_trip.main(ARGS + ["--cost", "median"]) == 1
    err = capsys.readouterr().err
    assert "needs a trained quantile model" in err and str(tmp_path / "data" / "models") in err
    assert not called  # never planned on the schedule instead


def test_plan_trip_median_prints_expected_times(monkeypatch, capsys):
    """With a model, the JSON legs carry expected_* times."""
    plan_trip = load_plan_trip()
    mg = median_graph(StubModel({"D": 120}))
    monkeypatch.setattr(delays, "find_model", lambda models_dir, path: Path("stub.json"))
    monkeypatch.setattr(delays, "load_median_graph", lambda cfg, root, day, path: mg)
    assert plan_trip.main(ARGS + ["--cost", "median", "--k", "2", "--exact-stop"]) == 0
    out = capsys.readouterr().out
    itineraries, _ = json.JSONDecoder().raw_decode(out)
    assert itineraries[0]["legs"][0]["expected_arrival"] == "2026-11-13T08:22:00-07:00"
    assert "cost median" in out and "(expected 08:22)" in out
