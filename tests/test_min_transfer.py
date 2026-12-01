"""Tests for the planner's minimum transfer time (astar.find_path, kpaths, plan_k)."""

from planner_feeds import FRI, TZ, build, ends, hms, make_feed

from transit.planner import astar, delays, kpaths
from transit.planner.graph import build_transfers

# B (route 2) reaches X at 8:10. C1 (route 3) leaves X at 8:11, C2 at 8:12, C3 at 8:13.
STOPS = {"O": 0.0, "X": 0.05, "D": 0.1}
TRIPS = [
    ("B", "2", [("O", "8:00"), ("X", "8:10")]),
    ("C1", "3", [("X", "8:11"), ("D", "8:20")]),
    ("C2", "3", [("X", "8:12"), ("D", "8:21")]),
    ("C3", "3", [("X", "8:13"), ("D", "8:22")]),
]


def trips_of(g, path):
    """Return the trip_ids a path rides, in order (one entry per leg)."""
    return [g.trip_ids[leg[1]] for leg in astar.to_legs(path.steps) if leg[0] == "ride"]


def test_same_stop_transfer_needs_the_minimum_time():
    """Default 120 s: the 8:11 bus (60 s) is too soon, the 8:12 one (120 s) is fine."""
    g = build(make_feed(STOPS, TRIPS))
    path = astar.find_path(g, *ends(g), hms("7:58"))
    assert trips_of(g, path) == ["B", "C2"] and path.arrival == hms("8:21")
    longer = astar.find_path(g, *ends(g), hms("7:58"), min_transfer_s=180)
    assert trips_of(g, longer) == ["B", "C3"]
    none = astar.find_path(g, *ends(g), hms("7:58"), min_transfer_s=0)
    assert trips_of(g, none) == ["B", "C1"]


def test_staying_on_the_same_trip_is_not_a_transfer():
    """A trip that stops at X on its way to D is ridden through without any wait."""
    trips = [("T", "1", [("O", "8:00"), ("X", "8:10"), ("D", "8:20")])]
    g = build(make_feed(STOPS, trips))
    path = astar.find_path(g, *ends(g), hms("7:58"), min_transfer_s=600)
    assert trips_of(g, path) == ["T"] and path.arrival == hms("8:20")


# X2 is 37 m from X (a 31 s walk + 60 s buffer = 91 s); Y2 is 220 m from X (184 + 60 = 244 s).
WALK_STOPS = {"O": 0.0, "X": 0.05, "X2": 0.0505, "Y2": 0.053, "D": 0.1}


def walk_s(feed, a, b):
    """Return the walking transfer time between two stops."""
    t = build_transfers(feed.stops, 400, 1.2, 60)
    return int(t[(t["from_stop_id"] == a) & (t["to_stop_id"] == b)]["walk_s"].iloc[0])


def test_walking_transfer_takes_the_longer_of_walk_and_minimum():
    """Short walk (91 s): boarding waits for the 120 s minimum. Long walk (244 s): the walk
    time itself governs, as before."""
    short = make_feed(
        WALK_STOPS,
        [
            ("B", "2", [("O", "8:00"), ("X", "8:10")]),
            ("S1", "4", [("X2", "8:11"), ("D", "8:20")]),  # 60 s after: neither walk nor min
            ("S2", "4", [("X2", "8:12"), ("D", "8:21")]),  # 120 s: both
        ],
    )
    assert walk_s(short, "X", "X2") == 91
    g = build(short)
    path = astar.find_path(g, *ends(g), hms("7:58"))
    assert trips_of(g, path) == ["B", "S2"]
    walk = [s for s in path.steps if s[0] == "walk"][0]
    assert walk[5] - walk[3] == 91  # the step shows the real walk; boarding waits for 120 s
    with_zero = astar.find_path(g, *ends(g), hms("7:58"), min_transfer_s=0)
    assert trips_of(g, with_zero) == ["B", "S2"]  # 60 s is under the 91 s walk anyway

    long = make_feed(
        WALK_STOPS,
        [
            ("B", "2", [("O", "8:00"), ("X", "8:10")]),
            ("L1", "5", [("Y2", "8:13"), ("D", "8:20")]),  # 180 s: over the minimum, under walk
            ("L2", "5", [("Y2", "8:15"), ("D", "8:22")]),  # 300 s
        ],
    )
    assert walk_s(long, "X", "Y2") > 180
    g2 = build(long)
    assert trips_of(g2, astar.find_path(g2, *ends(g2), hms("7:58"))) == ["B", "L2"]


def test_walk_to_the_destination_after_alighting_is_not_a_transfer():
    """Getting off at X and walking 91 s to the destination X2 takes just the walk."""
    trips = [
        ("B", "2", [("O", "8:00"), ("X", "8:10")]),
        ("Z", "9", [("X2", "9:00"), ("D", "9:10")]),  # only so X2 is in the graph
    ]
    g = build(make_feed(WALK_STOPS, trips))
    path = astar.find_path(g, *ends(g, goal="X2"), hms("7:58"))
    assert path.arrival == hms("8:10") + 91


def test_k_paths_and_plan_k_pass_the_minimum_on():
    """The penalty search, Yen's and plan_k all use min_transfer_s."""
    g = build(make_feed(STOPS, TRIPS))
    strict = kpaths.k_paths(g, *ends(g), hms("7:58"), k=3, min_transfer_s=180)
    assert all(trips_of(g, p)[1] == "C3" for p in strict.paths)
    yen = kpaths.k_paths_yen(g, *ends(g), hms("7:58"), k=3, min_transfer_s=180)
    assert all(trips_of(g, p)[1] not in ("C1", "C2") for p in yen)
    result = kpaths.plan_k(g, "10000", "10002", hms("7:58"), k=1, tz=TZ, whole_station=False)
    assert result.itineraries[0]["legs"][1]["trip_id"] == "C2"


def test_minimum_transfer_applies_in_median_mode():
    """Median mode plans on shifted times; a 60 s predicted gap is still too short."""

    class Shift:
        """Predicts +60 s at X for route 2 (B reaches X at 8:11), 0 elsewhere."""

        def predict(self, rows):
            import numpy as np

            late = ((rows["route_id"] == "R2") & (rows["stop_id"] == "X")).to_numpy()
            q50 = np.where(late, 60.0, 0.0)
            return np.column_stack([q50 - 60, q50 - 30, q50, q50 + 30, q50 + 60])

    feed = make_feed(STOPS, TRIPS)
    bus = set(feed.routes["route_id"])
    transfers = build_transfers(feed.stops, 400, 1.2, 60)
    mg = delays.build_median_graph(feed, FRI, bus, set(), set(), transfers, Shift())
    result = kpaths.plan_k(
        mg.graph,
        "10000",
        "10002",
        hms("7:58"),
        k=1,
        tz=TZ,
        whole_station=False,
        scheduled_times=mg.scheduled_times,
    )
    assert result.itineraries[0]["legs"][1]["trip_id"] == "C3"  # 8:11 + 120 s = 8:13
