"""Tests for penalised A* and the k-itinerary search (kpaths.py) on tiny hand-built graphs."""

import random

import pytest
from planner_feeds import (
    FIVE_WAYS,
    METRO_STOPS,
    METRO_TRIPS,
    STOPS,
    TZ,
    build,
    ends,
    hms,
    make_feed,
)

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


def fake_path(arrival: str, boardings: int, walk_s: int) -> astar.Path:
    """Return a Path whose only information is its arrival, boardings and walk seconds."""
    return astar.Path(states=[astar.START], trans=[], info=[(hms(arrival), 0, (boardings, walk_s))])


@pytest.mark.parametrize(
    ("p", "q", "expected"),
    [
        (("8:58", 2, 79), ("8:58", 3, 389), True),  # same arrival, fewer transfers, less walk
        (("8:58", 1, 79), ("8:58", 2, 79), True),  # better on transfers only
        (("8:58", 2, 0), ("8:58", 2, 79), True),  # better on walking only
        (("8:58", 2, 79), ("8:58", 2, 79), False),  # equal on both
        (("8:58", 1, 389), ("8:58", 2, 79), False),  # fewer transfers but more walking
        (("8:58", 2, 79), ("9:00", 2, 79), False),  # earlier, otherwise equal: not compared
        (("8:58", 1, 0), ("9:10", 3, 600), False),  # better on everything, other arrival
    ],
)
def test_dominates_only_compares_itineraries_with_the_same_arrival(p, q, expected):
    """Same arrival, no more transfers (boardings - 1) and no more walking, and better on one."""
    assert kpaths.dominates(fake_path(*p), fake_path(*q)) is expected
    assert not (
        kpaths.dominates(fake_path(*p), fake_path(*q))
        and kpaths.dominates(fake_path(*q), fake_path(*p))
    )


def test_transfers_count_one_seat_and_walk_only_alike():
    """A walk-only path (0 boardings) and a one-seat ride both have 0 transfers."""
    walk_only, one_seat = fake_path("9:00", 0, 600), fake_path("9:00", 1, 600)
    assert kpaths.criteria(walk_only) == kpaths.criteria(one_seat) == (0, 600)
    assert not kpaths.dominates(walk_only, one_seat)


def test_non_dominated_drops_only_same_arrival_losers_and_keeps_order():
    """Only the beaten path at the shared arrival time goes; the others keep their order."""
    fast = fake_path("8:58", 2, 79)
    beaten = fake_path("8:58", 3, 389)
    later_worse = fake_path("9:10", 4, 900)
    one_seat = fake_path("9:20", 1, 0)
    paths = [beaten, later_worse, fast, one_seat]
    assert kpaths.non_dominated(paths) == [later_worse, fast, one_seat]
    assert kpaths.non_dominated([]) == []


ROUTES_1 = ("T145", "EXPO1")
ROUTES_2 = ("T145", "MIL", "EXPO2")


def metro_graph():
    """Return the SFU -> Metrotown graph (planner_feeds) and its (origins, goals)."""
    g = build(make_feed(METRO_STOPS, METRO_TRIPS))
    return g, ends(g)


def test_sfu_metrotown_second_itinerary_is_found_without_the_rule():
    """Without the rule, the penalised search returns #2 second, right after #1."""
    g, (origin, goal) = metro_graph()
    paths, searches = kpaths.k_paths_penalty(g, origin, goal, hms("8:00"), k=3)
    assert [kpaths.trip_sequence(g, p) for p in paths] == [ROUTES_1, ROUTES_2, ("T144", "T110")]
    assert searches == 3
    first, second = paths[0], paths[1]
    assert first.arrival == second.arrival == hms("8:58")
    assert second.steps[0][0] == "walk"  # walks to S2 for the same 145
    assert not kpaths.same_itinerary(g, first, second)  # the duplicate rule lets it through


def test_sfu_metrotown_dominated_itinerary_is_dropped_and_backfilled():
    """#1 (1 transfer, 79 s of walking) dominates #2 (same 8:58 arrival, 2 transfers, 389 s of
    walking). The rule drops #2 and the search goes on to fill k = 3 with route 50."""
    g, (origin, goal) = metro_graph()
    dominated = kpaths.k_paths_penalty(g, origin, goal, hms("8:00"), k=3)[0]
    first, second = dominated[0], dominated[1]
    assert kpaths.criteria(first) == (1, 79) and kpaths.criteria(second) == (2, 389)
    assert kpaths.dominates(first, second)

    paths, searches = kpaths.k_paths_penalty(g, origin, goal, hms("8:00"), k=3, dominance=True)
    assert [kpaths.trip_sequence(g, p) for p in paths] == [ROUTES_1, ("T144", "T110"), ("T50",)]
    assert searches == 4  # one more search than without the rule, to backfill
    assert not any(kpaths.dominates(p, q) for p in paths for q in paths)

    found = kpaths.k_paths(g, origin, goal, hms("8:00"), k=3)
    assert found.method == "penalty" and not found.yen_tried
    assert [kpaths.trip_sequence(g, p) for p in found.paths] == [
        ROUTES_1,
        ("T144", "T110"),
        ("T50",),
    ]


def test_sfu_metrotown_plan_k_keeps_only_the_one_transfer_version():
    """End to end: plan_k at 08:00 has #1 first and no 2-transfer itinerary arriving 8:58."""
    g, _ = metro_graph()
    result = kpaths.plan_k(g, "10000", "10006", hms("8:00"), k=3, tz=TZ, whole_station=False)
    arrivals = [it["legs"][-1]["scheduled_arrival"][11:16] for it in result.itineraries]
    assert arrivals == ["08:58", "09:10", "09:20"]
    assert [it["n_transfers"] for it in result.itineraries] == [1, 1, 0]
    assert [leg["route_short_name"] for leg in result.itineraries[0]["legs"]] == [
        "145",
        None,
        "Expo",
    ]
    kept = kpaths.plan_k(
        g, "10000", "10006", hms("8:00"), k=3, tz=TZ, whole_station=False, dominance=False
    )
    assert [it["n_transfers"] for it in kept.itineraries] == [1, 2, 1]


def test_later_itineraries_are_never_dropped_by_the_rule():
    """The five ways arrive at five different times, so the rule changes nothing, even though
    route 1 is earlier with no more transfers or walking than any of the others."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    on = kpaths.k_paths(g, *ends(g), hms("7:58"), k=5)
    off = kpaths.k_paths(g, *ends(g), hms("7:58"), k=5, dominance=False)
    assert [routes_of(g, p) for p in on.paths] == [routes_of(g, p) for p in off.paths]
    assert on.searches == off.searches and on.method == off.method == "penalty"


# Two ways from O to D, both arriving 8:20: route 1 direct, or route 2 then route 3 at X.
TIE_STOPS = {"O": 0.0, "X": 0.05, "D": 0.1}
TIE_TRIPS = [
    ("A", "1", [("O", "8:00"), ("D", "8:20")]),
    ("B", "2", [("O", "8:02"), ("X", "8:10")]),
    ("C", "3", [("X", "8:12"), ("D", "8:20")]),
]


def test_backfill_stops_at_the_search_cap():
    """When the only alternative is dominated, the search runs to the 15-search cap and
    returns fewer than k."""
    g = build(make_feed(TIE_STOPS, TIE_TRIPS))
    paths, searches = kpaths.k_paths_penalty(g, *ends(g), hms("7:58"), k=5, dominance=True)
    assert [routes_of(g, p) for p in paths] == ["1"]
    assert searches == kpaths.MAX_SEARCHES


def test_k_paths_with_the_rule_returns_no_dominated_path_from_yen_either():
    """Same 8:20 arrival, 1 transfer vs none: only route 1 survives; Yen's is tried and applies
    the rule too."""
    g = build(make_feed(TIE_STOPS, TIE_TRIPS))
    found = kpaths.k_paths(g, *ends(g), hms("7:58"), k=5)
    assert found.yen_tried and [routes_of(g, p) for p in found.paths] == ["1"]
    yen = kpaths.k_paths_yen(g, *ends(g), hms("7:58"), k=5, dominance=True)
    assert [routes_of(g, p) for p in yen] == ["1"]
    assert [routes_of(g, p) for p in kpaths.k_paths_yen(g, *ends(g), hms("7:58"), k=5)] == [
        "1",
        "2+3",
    ]


def test_keep_applies_the_duplicate_rule_then_dominance():
    """keep() first merges repeats of one itinerary, then drops dominated ones."""
    g, direct, walked = sfu_paths()
    assert kpaths.keep(g, [walked, direct], dominance=False) == [direct]
    g, (origin, goal) = metro_graph()
    paths = kpaths.k_paths_penalty(g, origin, goal, hms("8:00"), k=3)[0]
    assert len(kpaths.keep(g, paths, dominance=False)) == 3
    assert [kpaths.trip_sequence(g, p) for p in kpaths.keep(g, paths, dominance=True)] == [
        ROUTES_1,
        ("T144", "T110"),
    ]
