"""Tests for the evaluation replay (src/transit/eval/replay.py) on hand-built feeds and labels."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from planner_feeds import FIVE_WAYS, FRI, STOPS, TZ, build, hms, make_feed

from transit.decision import montecarlo as mc
from transit.eval import replay as rp
from transit.planner import delays, graph


def replay_table(feed, observed: dict, rail=(), impute=False) -> rp.ReplayTimetable:
    """ReplayTimetable for FRI. observed: {(trip_id, stop_id): "H:MM"} labels; routes in rail
    are SkyTrain."""
    routes = set(feed.routes["route_id"])
    rail_ids = {f"R{r}" for r in rail}
    st = delays.planner_stop_times(feed, FRI, routes - rail_ids, rail_ids)
    obs = pd.DataFrame(
        [
            {
                "trip_id": trip,
                "stop_sequence": int(
                    st[(st["trip_id"] == trip) & (st["stop_id"] == stop)]["stop_sequence"].iloc[0]
                ),
                "observed_s": float(hms(t)),
            }
            for (trip, stop), t in observed.items()
        ],
        columns=["trip_id", "stop_sequence", "observed_s"],
    )
    return rp.build_replay_timetable(st, obs, impute)


def ride(a, b, trip, dep):
    """A ride leg planned on trip from a to b, departing a at dep (H:MM)."""
    return mc.Leg("ride", a, b, trip, hms(dep))


def test_observed_seconds_use_the_service_day_clock():
    """A label at 16:05 UTC on 2026-11-13 is 09:05 local (UTC-7), 32,700 s on the planner clock;
    one after local midnight counts past 24:00."""
    labels = pd.DataFrame(
        {
            "trip_id": ["T", "T"],
            "stop_sequence": [2, 3],
            "observed_arrival_utc": pd.to_datetime(
                ["2026-11-13 16:05:00", "2026-11-14 08:10:00"], utc=True
            ),
        }
    )
    out = rp.observed_seconds(labels, FRI, TZ)
    assert out["observed_s"].tolist() == [hms("9:05"), hms("25:10")]


def test_replay_follows_observed_times():
    """Route 1 leaves O (its first stop, never labelled) on schedule at 8:00 and was observed
    at D at 8:27, not its scheduled 8:20."""
    rt = replay_table(make_feed(STOPS, FIVE_WAYS), {("A1", "D"): "8:27"})
    out = rp.replay(rt, [ride("O", "D", "A1", "8:00")], hms("7:58"), 120)
    assert out.replayable and out.arrival_s == hms("8:27")
    assert out.missed == [False] and out.first_stop_departures == 1


def test_observed_arrival_is_also_the_departure_at_a_mid_route_stop():
    """Route 5 passes Y (mid-route) at 8:15 by the schedule. Observed there at 8:17, a rider at
    Y from 8:14 boards and reaches D when observed (8:40). Observed at 8:13 it had already left,
    and with no later trip the rider never arrives."""
    feed = make_feed(STOPS, FIVE_WAYS)
    legs = [ride("Y", "D", "F", "8:15")]
    late = replay_table(feed, {("F", "Y"): "8:17", ("F", "D"): "8:40"})
    out = rp.replay(late, legs, hms("8:14"), 120)
    assert out.arrival_s == hms("8:40") and out.missed == [False]
    early = replay_table(feed, {("F", "Y"): "8:13", ("F", "D"): "8:33"})
    gone = rp.replay(early, legs, hms("8:14"), 120)
    assert gone.replayable and np.isinf(gone.arrival_s) and gone.missed == [True]


# B reaches X; route 3 leaves X (its first stop) at 8:13 (C1), 8:18 (C2) and 8:23 (C3).
CONNECT_STOPS = {"O": 0.0, "X": 0.05, "D": 0.1}
CONNECT = [
    ("B", "2", [("O", "8:00"), ("X", "8:10")]),
    ("C1", "3", [("X", "8:13"), ("D", "8:25")]),
    ("C2", "3", [("X", "8:18"), ("D", "8:30")]),
    ("C3", "3", [("X", "8:23"), ("D", "8:35")]),
]
CONNECT_LEGS = [ride("O", "X", "B", "8:00"), ride("X", "D", "C1", "8:13")]


def test_missed_connection_takes_the_next_trip_that_actually_ran():
    """B was observed at X at 8:13; with the 2-minute transfer the rider is ready at 8:15, after
    C1 left. C2 has no label at all that day (did not run), so the rider takes C3, observed at D
    at 8:36. That is one missed transfer."""
    feed = make_feed(CONNECT_STOPS, CONNECT)
    labels = {("B", "X"): "8:13", ("C1", "D"): "8:25", ("C3", "D"): "8:36"}
    out = rp.replay(replay_table(feed, labels), CONNECT_LEGS, hms("7:58"), 120)
    assert out.replayable and out.arrival_s == hms("8:36")
    assert out.missed == [False, True]


def test_minimum_transfer_time_decides_the_connection():
    """B observed at X at 8:11: ready at 8:13 with a 2-minute transfer (C1 at 8:13 is made), but
    not with a 3-minute one."""
    feed = make_feed(CONNECT_STOPS, CONNECT)
    labels = {("B", "X"): "8:11", ("C1", "D"): "8:26", ("C2", "D"): "8:31"}
    rt = replay_table(feed, labels)
    made = rp.replay(rt, CONNECT_LEGS, hms("7:58"), 120)
    assert made.arrival_s == hms("8:26") and made.missed == [False, False]
    missed = rp.replay(rt, CONNECT_LEGS, hms("7:58"), 180)
    assert missed.arrival_s == hms("8:31") and missed.missed == [False, True]


def test_missing_labels_make_the_request_unreplayable_not_a_crash():
    """A fallback trip that ran but has no label at the alighting stop, or a planned trip with
    no label at all, gives replayable=False with the reason."""
    feed = make_feed(CONNECT_STOPS, CONNECT)
    labels = {("B", "X"): "8:13", ("C1", "D"): "8:25", ("C2", "X"): "8:19"}
    out = rp.replay(replay_table(feed, labels), CONNECT_LEGS, hms("7:58"), 120)
    assert not out.replayable and np.isnan(out.arrival_s)
    assert out.reason == "no label for trip C2 at stop D"
    no_trip = rp.replay(replay_table(feed, {("C1", "D"): "8:25"}), CONNECT_LEGS, hms("7:58"), 120)
    assert not no_trip.replayable and no_trip.reason == "planned trip B has no labels that day"


def test_skytrain_legs_run_on_schedule_without_labels():
    """Route 3 as SkyTrain: no labels needed, scheduled times used."""
    feed = make_feed(CONNECT_STOPS, CONNECT)
    rt = replay_table(feed, {("B", "X"): "8:10"}, rail=["3"])
    out = rp.replay(rt, CONNECT_LEGS, hms("7:58"), 120)
    assert out.replayable and out.arrival_s == hms("8:25")


def test_last_stop_imputation_is_optional_and_counted():
    """Route 5's last stop D has no label. Off: unreplayable. On: the last observed stop (Y at
    8:18, 3 min late) plus the scheduled run Y-D (20 min) gives 8:38."""
    feed = make_feed(STOPS, FIVE_WAYS)
    labels = {("F", "Y"): "8:18"}
    legs = [ride("O", "D", "F", "8:01")]
    strict = rp.replay(replay_table(feed, labels), legs, hms("7:58"), 120)
    assert not strict.replayable and strict.reason == "no label for trip F at stop D"
    imputed = rp.replay(replay_table(feed, labels, impute=True), legs, hms("7:58"), 120)
    assert imputed.arrival_s == hms("8:38") and imputed.imputed_last_stops == 1
    nothing = rp.replay(replay_table(feed, {}, impute=True), legs, hms("7:58"), 120)
    assert not nothing.replayable  # no label at all on the trip


# --- requests ------------------------------------------------------------------------------

DAY_STOPS = {"O": 0.0, "M": 0.05, "D": 0.1}
DAY_TRIPS = [
    (
        f"T{h}{m}",
        "1",
        [("O", f"{h}:{m:02d}"), ("M", f"{h}:{m + 10:02d}"), ("D", f"{h}:{m + 20:02d}")],
    )
    for h in range(5, 23)
    for m in (0, 30)
]


def test_requests_are_seeded_on_weekdays_with_the_documented_deadline():
    """Requests: different hubs, departure on a whole minute 06:00-21:00, deadline = departure +
    fastest scheduled travel + 5..30 whole minutes; the same seed gives the same requests and a
    weekend graph is never used."""
    g = build(make_feed(DAY_STOPS, DAY_TRIPS))
    sat = date(2026, 11, 14)
    reqs, redrawn = rp.make_requests({FRI: g, sat: g}, 40, seed=5, rail_routes=set())
    again, _ = rp.make_requests({FRI: g, sat: g}, 40, seed=5, rail_routes=set())
    assert reqs == again and len(reqs) == 40
    assert {r.service_date for r in reqs} == {FRI}
    for r in reqs:
        assert r.origin != r.destination and r.depart_s % 60 == 0
        assert hms("6:00") <= r.depart_s <= hms("21:00")
        assert 5 * 60 <= r.deadline_s - r.depart_s - r.fastest_s <= 30 * 60
        o, d = g.stop_index(r.origin), g.stop_index(r.destination)
        path_s = rp.find_path(g, [o], [d], r.depart_s).arrival - r.depart_s
        assert r.fastest_s == path_s
    assert redrawn["same_hub"] > 0  # O-O style draws were redrawn
    other, _ = rp.make_requests({FRI: g}, 40, seed=6, rail_routes=set())
    assert other != reqs
    with pytest.raises(ValueError):
        rp.make_requests({sat: g}, 1, seed=5, rail_routes=set())


def test_hub_is_the_name_before_the_bay():
    """Bays of one exchange share a hub."""
    assert rp.hub("SFU Transit Exchange @ Bay 1") == rp.hub("SFU Transit Exchange @ Bay 3")
    assert rp.hub("Stop O") == "Stop O"


# --- three planners on one request ------------------------------------------------------------


class ZeroModel:
    """A delay model predicting zero for every quantile."""

    def predict(self, rows):
        """Return zeros (n, 5)."""
        return np.zeros((len(rows), 5))


def five_ways_context(labels: dict) -> rp.DayContext:
    """DayContext on FIVE_WAYS with no predicted delays and the given labels."""
    feed = make_feed(STOPS, FIVE_WAYS)
    routes = set(feed.routes["route_id"])
    transfers = graph.build_transfers(feed.stops, 400, 1.2, 60)
    median = delays.build_median_graph(feed, FRI, routes, set(), set(), transfers, ZeroModel())
    st = delays.planner_stop_times(feed, FRI, routes, set())
    tt = mc.build_timetable(st, np.zeros((len(st), 5)))
    return rp.DayContext(build(feed), median, tt, replay_table(feed, labels))


FIVE_WAYS_LABELS = {
    ("A1", "D"): "8:31",  # route 1 ran 11 min late
    ("B", "X"): "8:10",
    ("C", "D"): "8:24",
    ("E", "D"): "8:28",
    ("F", "Y"): "8:15",
    ("F", "D"): "8:35",
    ("G", "D"): "8:40",
    ("A2", "D"): "8:30",
}


def test_evaluate_request_rows_for_the_three_planners():
    """All three planners plan O to D at 7:58 for an 8:30 deadline. Schedule-only and mean-delay
    (no predicted delay) pick route 1 (8:20 scheduled), which really arrived 8:31: late. The
    risk-aware planner sees five on-time options with P = 1 and takes the earliest median
    arrival, also route 1. Each row carries the replay outcome."""
    ctx = five_ways_context(FIVE_WAYS_LABELS)
    req = rp.Request(0, FRI, "10000", "10003", hms("7:58"), hms("8:30"), hms("0:22"))
    rows = rp.evaluate_request(ctx, req, rp.Settings(scenarios=200))
    assert [r["planner"] for r in rows] == list(rp.PLANNERS)
    for r in rows:
        assert r["found"] and r["replayable"] and r["routes"] == "1"
        assert r["arrival_s"] == hms("8:31") and not r["on_time"]
        assert r["slack_s"] == -60 and r["travel_s"] == hms("0:33")
    assert rows[2]["p_on_time"] == 1.0 and rows[0]["p_on_time"] is None


def test_unknown_stop_is_a_row_not_a_crash():
    """A request a planner cannot plan gives found=False rows."""
    ctx = five_ways_context(FIVE_WAYS_LABELS)
    req = rp.Request(0, FRI, "10000", "99999", hms("7:58"), hms("8:30"), 0)
    rows = rp.evaluate_request(ctx, req, rp.Settings(scenarios=50))
    assert [r["found"] for r in rows] == [False] * 3
    assert all(not r["replayable"] and r["reason"].startswith("no itinerary") for r in rows)


def test_results_do_not_depend_on_the_number_of_workers():
    """Two worker processes give the same rows, in the same order, as one."""
    ctx = five_ways_context(FIVE_WAYS_LABELS)
    reqs = [
        rp.Request(i, FRI, "10000", "10003", hms(t), hms("8:45"), 0)
        for i, t in enumerate(["7:50", "7:58", "8:01", "8:04"])
    ]
    settings = rp.Settings(scenarios=100)
    serial = rp.run_all({FRI: ctx}, reqs, settings, workers=1)
    parallel = rp.run_all({FRI: ctx}, reqs, settings, workers=2)
    drop = ("plan_s",)
    clean = [{k: v for k, v in r.items() if k not in drop} for r in serial]
    assert clean == [{k: v for k, v in r.items() if k not in drop} for r in parallel]
