"""Tests for penalised A* and the k-itinerary search (kpaths.py) on tiny hand-built graphs."""

import random

import pytest
from planner_feeds import FIVE_WAYS, STOPS, TZ, build, ends, hms, make_feed

from transit.planner import astar, kpaths


def routes_of(g, path):
    """Return the route sequence of a path as a string like '2+3'."""
    return "+".join(kpaths.route_sequence(g, path))


def test_penalty_method_finds_k_distinct_itineraries_sorted_by_true_arrival():
    """All five ways are found, sorted by their true (unpenalised) arrival times."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    found = kpaths.k_paths(g, *ends(g), hms("7:58"), k=5)
    assert found.method == "penalty" and not found.yen_tried
    assert [routes_of(g, p) for p in found.paths] == ["1", "2+3", "4", "5", "6"]
    arrivals = ["8:20", "8:25", "8:28", "8:35", "8:40"]
    assert [p.arrival for p in found.paths] == [hms(a) for a in arrivals]
    assert found.searches <= kpaths.MAX_SEARCHES
    assert len({kpaths.leg_signature(g, p) for p in found.paths}) == 5


def test_route_segment_penalty_skips_the_same_route_one_bus_later():
    """The later route-1 trip (same legs) is never kept as a second itinerary."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    paths, _ = kpaths.k_paths_penalty(g, *ends(g), hms("7:58"), k=5)
    trips = [g.trip_ids[step[1]] for p in paths for step in p.steps if step[0] == "ride"]
    assert "A2" not in trips


def test_penalised_cost_is_never_below_the_true_travel_time():
    """With random factors >= 1, the search cost g is >= the true arrival, and the reported
    clock times are the schedule's own times."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    rng = random.Random(1)
    for _ in range(20):
        factors = {e: rng.uniform(1.0, 3.0) for e in range(len(g.ride_dst))}
        path = astar.find_path(g, *ends(g), hms("7:58"), ride_factor=factors)
        assert path.cost >= path.arrival
        for kind, _, _, ta, _, tb in path.steps:
            if kind == "ride":
                assert ta in g.node_time and tb in g.node_time and tb >= ta
    result = kpaths.plan_k(g, "10000", "10003", hms("7:58"), k=5, tz=TZ, whole_station=False)
    assert [it["total_travel_time_s"] for it in result.itineraries] == [
        hms(a) - hms("7:58") for a in ["8:20", "8:25", "8:28", "8:35", "8:40"]
    ]


def test_heuristic_stays_admissible_under_penalties():
    """h(stop) <= the penalised optimal cost from that stop, and A* matches Dijkstra."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    rng = random.Random(2)
    checked = 0
    for goal in range(len(g.stop_ids)):
        h = astar.heuristic_s(g, [goal])
        for origin in range(len(g.stop_ids)):
            if origin == goal:
                continue
            factors = {e: rng.uniform(1.0, 4.0) for e in range(len(g.ride_dst))}
            depart = hms("7:58")
            try:
                exact = astar.find_path(
                    g, [origin], [goal], depart, use_heuristic=False, ride_factor=factors
                )
            except astar.NoPathError:
                continue
            assert h[origin] <= exact.cost - depart
            fast = astar.find_path(g, [origin], [goal], depart, ride_factor=factors)
            assert fast.cost == pytest.approx(exact.cost)
            checked += 1
    assert checked >= 5


def test_penalty_below_one_is_rejected():
    """A factor below 1 could make a path look faster than it is, so it is refused."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    with pytest.raises(ValueError, match="penalty must be >= 1"):
        kpaths.k_paths_penalty(g, *ends(g), hms("7:58"), penalty=0.9)


def test_yen_fallback_when_penalties_only_give_duplicates():
    """With penalty 1 every search returns the same path; Yen's finds the five ways instead."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    found = kpaths.k_paths(g, *ends(g), hms("7:58"), k=5, penalty=1.0)
    assert found.yen_tried and found.method == "yen"
    assert [routes_of(g, p) for p in found.paths] == ["1", "2+3", "4", "5", "6"]
    assert found.searches == 2


def test_yen_alone_returns_distinct_legs_in_arrival_order():
    """Yen's skips the later route-1 trip (same legs) and keeps arrival order."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    paths = kpaths.k_paths_yen(g, *ends(g), hms("7:58"), k=3)
    assert [routes_of(g, p) for p in paths] == ["1", "2+3", "4"]


def test_same_route_sequence_triggers_yen_but_ties_keep_penalty():
    """Two itineraries on the same routes (2 then 3) but different route-3 trips, transferring
    at different stops, make the set weak; Yen's is tried, and as it cannot do better the
    penalty set is kept."""
    stops = {"O": 0.0, "X1": 0.03, "X2": 0.06, "D": 0.1}
    trips = [
        ("P", "2", [("O", "8:00"), ("X1", "8:05"), ("X2", "8:10")]),
        ("Q1", "3", [("X1", "8:07"), ("D", "8:20")]),
        ("Q2", "3", [("X2", "8:12"), ("D", "8:22")]),
    ]
    g = build(make_feed(stops, trips))
    found = kpaths.k_paths(g, *ends(g), hms("7:58"), k=2)
    assert len(found.paths) == 2 and found.yen_tried and found.method == "penalty"
    assert [kpaths.trip_sequence(g, p) for p in found.paths] == [("P", "Q1"), ("P", "Q2")]
    assert kpaths.diversity(g, found.paths) == (1, 2, 2)


# SFU -> Metrotown at 08:00: the 145 leaves bay O at 8:08 and reaches the next stop S2 (300 m
# away, a 5 min 10 s walk) at 8:10, then Production P at 8:29; the train leaves P at 8:35 for
# Metrotown D. Walking to S2 to catch the same 145 is not a different itinerary. Route 50 is a
# slow one-seat alternative.
SFU_STOPS = {"O": 0.0, "S2": 0.0041, "P": 0.06, "D": 0.12}
SFU_TRIPS = [
    ("T145", "145", [("O", "8:08"), ("S2", "8:10"), ("P", "8:29")]),
    ("EXPO", "999", [("P", "8:35"), ("D", "8:58")]),
    ("T50", "50", [("O", "8:04"), ("D", "9:20")]),
]


def sfu_paths():
    """Return (graph, path boarding the 145 at O, path walking to S2 to board the same 145)."""
    g = build(make_feed(SFU_STOPS, SFU_TRIPS))
    origin, goal = ends(g)
    direct = astar.find_path(g, origin, goal, hms("8:00"))
    first_node = g.first_node_at(origin[0], hms("8:00"))
    no_boarding_at_o = {(astar.START, ("start", first_node))}
    walked = astar.find_path(g, origin, goal, hms("8:00"), banned=no_boarding_at_o)
    return g, direct, walked


def test_walking_one_stop_to_board_the_same_trip_is_a_duplicate():
    """Same trips (145, then the train) but a different boarding stop: rejected as a repeat,
    and the version without the walk is the one kept."""
    g, direct, walked = sfu_paths()
    assert walked.steps[0][0] == "walk" and g.stop_ids[walked.steps[0][4]] == "S2"
    assert kpaths.trip_sequence(g, walked) == kpaths.trip_sequence(g, direct) == ("T145", "EXPO")
    assert kpaths.leg_signature(g, walked) != kpaths.leg_signature(g, direct)
    assert walked.arrival == direct.arrival and walked.tiebreak[1] > direct.tiebreak[1]
    assert kpaths.same_itinerary(g, walked, direct)
    kept = [direct]
    assert not kpaths.add_distinct(g, kept, walked) and kept == [direct]
    kept = [walked]
    assert not kpaths.add_distinct(g, kept, direct) and kept == [direct]  # less walking wins


def test_penalty_search_does_not_return_the_walk_to_the_same_bus():
    """End to end: the penalised search does find the walk variant, but it is not kept."""
    g, direct, walked = sfu_paths()
    paths, searches = kpaths.k_paths_penalty(g, *ends(g), hms("8:00"), k=3)
    assert [kpaths.trip_sequence(g, p) for p in paths] == [("T145", "EXPO"), ("T50",)]
    assert all(step[0] == "ride" for p in paths for step in p.steps)
    assert searches > len(paths)
    yen = kpaths.k_paths_yen(g, *ends(g), hms("8:00"), k=3)
    assert [kpaths.trip_sequence(g, p) for p in yen] == [("T145", "EXPO"), ("T50",)]
    assert kpaths.diversity(g, [direct, walked]) == (1, 2, 1)


def test_single_route_gives_one_itinerary_within_the_search_cap():
    """Only one way exists (two trips of one route): one itinerary, at most 15 searches."""
    g = build(make_feed({"O": 0.0, "D": 0.1}, FIVE_WAYS[:2]))
    found = kpaths.k_paths(g, *ends(g), hms("7:58"), k=5)
    assert len(found.paths) == 1 and found.yen_tried and found.method == "penalty"
    assert found.searches == kpaths.MAX_SEARCHES


def test_plan_k_returns_contract_itineraries():
    """Each itinerary follows the planner contract; expected_* are null in schedule mode."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    result = kpaths.plan_k(g, "10000", "10003", hms("7:58"), k=3, tz=TZ, whole_station=False)
    assert result.method == "penalty" and len(result.itineraries) == 3
    first = result.itineraries[0]
    assert first["requested_departure"] == "2026-11-13T07:58:00-07:00"
    assert first["p_on_time"] is None and first["arrival_quantiles"] is None
    leg = first["legs"][0]
    assert leg["route_short_name"] == "1" and leg["trip_id"] == "A1"
    assert leg["scheduled_arrival"] == "2026-11-13T08:20:00-07:00"
    assert leg["expected_departure"] is None and leg["expected_arrival"] is None
    second = result.itineraries[1]
    assert second["n_transfers"] == 1 and len(second["legs"]) == 2


def test_plan_k_no_path_names_the_stops():
    """No itinerary after the last bus raises NoPathError with both stop names."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    with pytest.raises(astar.NoPathError, match="Stop O .*Stop D"):
        kpaths.plan_k(g, "10000", "10003", hms("9:00"), tz=TZ, whole_station=False)
