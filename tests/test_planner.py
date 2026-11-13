"""Tests for the schedule graph, A* search and plan_trip CLI, on tiny hand-built feeds."""

import importlib.util
import math
import zipfile
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from transit.planner import astar, graph
from transit.planner.graph import FEED_COLUMNS, Feed

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plan_trip", REPO / "scripts" / "plan_trip.py")
plan_trip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan_trip)

FRI = date(2026, 11, 13)
TZ = ZoneInfo("America/Vancouver")
# Stops on latitude 49; 0.01 degrees of longitude is about 730 m, so only B and B2 (110 m apart)
# are within walking distance of each other.
STOPS = {"A": 0.0, "B": 0.01, "B2": 0.0115, "C": 0.02, "D": 0.03}
CODES = {stop: f"5000{i}" for i, stop in enumerate(STOPS)}


def hms(text):
    """Return seconds after midnight for an H:MM or H:MM:SS string."""
    return plan_trip.parse_clock(text)


def table(name, rows):
    """Build a GTFS table with the planner's columns from row dicts (missing values are None)."""
    return pd.DataFrame(rows, columns=FEED_COLUMNS[name], dtype=object)


def make_feed(trips, stops=None, calendar_dates=()):
    """Return a Feed. trips: (trip_id, route_id, [(stop, arrival, departure?, pickup?, drop?)]).

    Stop sequences are 2, 10, 31, ... so they are neither consecutive nor in string order.
    """
    stops = stops or [
        {
            "stop_id": s,
            "stop_code": CODES[s],
            "stop_name": f"Stop {s}",
            "stop_lat": "49.0",
            "stop_lon": str(lon),
            "location_type": "0",
        }
        for s, lon in STOPS.items()
    ]
    stop_times, trip_rows = [], []
    for trip_id, route_id, calls in trips:
        trip_rows.append({"trip_id": trip_id, "route_id": route_id, "service_id": "WK"})
        for i, call in enumerate(calls):
            stop, arr, dep, pickup, drop = (list(call) + [None, None, None])[:5]
            # GTFS times are H:MM:SS; the tables below write H:MM for brevity.
            arr, dep = (t + ":00" if t and t.count(":") == 1 else t for t in (arr, dep))
            stop_times.append(
                {
                    "trip_id": trip_id,
                    "arrival_time": arr,
                    "departure_time": dep or arr,
                    "stop_id": stop,
                    "stop_sequence": str([2, 10, 31, 40, 52][i]),
                    "pickup_type": pickup,
                    "drop_off_type": drop,
                }
            )
    weekdays = dict.fromkeys(["monday", "tuesday", "wednesday", "thursday", "friday"], "1")
    return Feed(
        stops=table("stops.txt", stops),
        routes=table(
            "routes.txt",
            [
                {"route_id": r, "route_short_name": r[1:], "route_long_name": ""}
                for r in ["R1", "R2", "R3"]
            ]
            + [{"route_id": "RAIL", "route_long_name": "Expo Line"}],
        ),
        trips=table("trips.txt", trip_rows),
        # Reverse the rows so the graph must sort by stop_sequence itself.
        stop_times=table("stop_times.txt", stop_times[::-1]),
        calendar=table(
            "calendar.txt",
            [
                {
                    "service_id": "WK",
                    **weekdays,
                    "saturday": "0",
                    "sunday": "0",
                    "start_date": "20260101",
                    "end_date": "20261231",
                }
            ],
        ),
        calendar_dates=table("calendar_dates.txt", list(calendar_dates)),
    )


def build(feed, day=FRI, rail_stops=()):
    """Build a graph with routes 1-3 as buses and Expo Line as rail."""
    bus, rail = graph.planner_route_ids(feed, ["1", "2", "3"], ["Expo Line"])
    transfers = graph.build_transfers(feed.stops, 400, 1.2, 60)
    return graph.build_graph(feed, day, bus, rail, set(rail_stops), transfers)


def plan(g, origin, destination, depart):
    """Plan between two stop letters at an H:MM time, using exact stops."""
    return astar.plan(g, CODES[origin], CODES[destination], hms(depart), TZ, whole_station=False)


NETWORK = [
    ("T1", "R1", [("A", "8:00"), ("B", "8:10"), ("C", "8:20")]),
    ("T2", "R2", [("C", "8:25"), ("D", "8:35")]),
    ("T3", "R3", [("A", "8:00"), ("D", "9:30")]),  # slow one-seat ride
    ("T5", "R2", [("B2", "8:11"), ("D", "8:30")]),  # leaves before a walk from B can reach it
    ("T6", "R2", [("B2", "8:15"), ("D", "8:40")]),
]


def test_parse_gtfs_time_handles_hours_past_24():
    """25:10:00 is 90600 s after midnight of the service day."""
    times = graph.parse_gtfs_time(pd.Series(["5:05:00", "25:10:00", " 24:00:00"]))
    assert times.tolist() == [18300, 90600, 86400]


def test_active_service_ids_applies_calendar_dates():
    """Weekday service runs Friday, a removal cancels it and an addition adds another service."""
    assert graph.active_service_ids(make_feed([]), FRI) == {"WK"}
    assert graph.active_service_ids(make_feed([]), date(2026, 11, 14)) == set()
    changes = [
        {"service_id": "WK", "date": "20261113", "exception_type": "2"},
        {"service_id": "HOL", "date": "20261113", "exception_type": "1"},
    ]
    assert graph.active_service_ids(make_feed([], calendar_dates=changes), FRI) == {"HOL"}


def test_build_transfers_pairs_within_distance_both_ways():
    """Only B and B2 are within 400 m; walk_s = ceil(distance / 1.2 + 60)."""
    stops = make_feed([]).stops
    stops.loc[len(stops)] = {
        "stop_id": "STN",
        "stop_lat": "49.0",
        "stop_lon": "0.01",
        "location_type": "1",
    }  # a station, not a boarding point
    transfers = graph.build_transfers(stops, 400, 1.2, 60)
    assert set(zip(transfers["from_stop_id"], transfers["to_stop_id"], strict=True)) == {
        ("B", "B2"),
        ("B2", "B"),
    }
    distance = graph.haversine_m(49.0, 0.01, 49.0, 0.0115)
    assert transfers["walk_s"].tolist() == [math.ceil(distance / 1.2 + 60)] * 2


def test_station_platforms_and_route_ids():
    """Platforms come from the named parent station; rail routes are matched by long name."""
    stops = table(
        "stops.txt",
        [
            {"stop_id": "S1", "stop_name": "Metrotown Station", "location_type": "1"},
            {
                "stop_id": "P1",
                "stop_name": "Metrotown Station @ Platform 1",
                "location_type": "0",
                "parent_station": "S1",
            },
            {
                "stop_id": "E1",
                "stop_name": "Entrance",
                "location_type": "2",
                "parent_station": "S1",
            },
        ],
    )
    assert graph.station_platforms(stops, ["Metrotown Station", "Nowhere"]) == {"P1"}
    assert graph.planner_route_ids(make_feed([]), ["1", "99"], ["Expo Line"]) == ({"R1"}, {"RAIL"})


def test_graph_orders_by_stop_sequence_and_keeps_only_listed_rail_stops():
    """Rows are reversed and sequences non-consecutive; rail skips stops not kept."""
    g = build(
        make_feed(NETWORK + [("X1", "RAIL", [("A", "8:00"), ("B", "8:05"), ("D", "8:12")])]),
        rail_stops={"A", "D"},
    )
    steps = astar.search(g, [g.stop_index(CODES["A"])], [g.stop_index(CODES["C"])], hms("7:59"))
    assert [(s[2], s[4]) for s in steps] == [
        (g.stop_index(CODES["A"]), g.stop_index(CODES["B"])),
        (g.stop_index(CODES["B"]), g.stop_index(CODES["C"])),
    ]
    itinerary = plan(g, "A", "D", "7:59")
    assert [leg["route_short_name"] for leg in itinerary["legs"]] == ["Expo Line"]
    assert itinerary["legs"][0]["scheduled_arrival"] == "2026-11-13T08:12:00-07:00"


def test_shortest_path_found():
    """A transfer at C (arrive 8:35) beats the slow one-seat ride (arrive 9:30)."""
    itinerary = plan(build(make_feed(NETWORK)), "A", "D", "7:55")
    assert [leg["route_short_name"] for leg in itinerary["legs"]] == ["1", "2"]
    assert itinerary["legs"][-1]["scheduled_arrival"] == "2026-11-13T08:35:00-07:00"
    assert itinerary["total_travel_time_s"] == 40 * 60
    assert itinerary["n_transfers"] == 1
    assert itinerary["p_on_time"] is None and itinerary["arrival_quantiles"] is None


def test_walk_transfer_respects_walking_time():
    """Walking B to B2 takes 152 s, so the 8:11 bus is missed and the 8:15 one is taken."""
    feed = make_feed([NETWORK[0], NETWORK[3], NETWORK[4]])
    itinerary = plan(build(feed), "A", "D", "7:55")
    modes = [(leg["mode"], leg["route_short_name"]) for leg in itinerary["legs"]]
    assert modes == [("ride", "1"), ("walk", None), ("ride", "2")]
    assert itinerary["legs"][1]["scheduled_arrival"] == "2026-11-13T08:12:32-07:00"
    assert itinerary["legs"][2]["scheduled_departure"] == "2026-11-13T08:15:00-07:00"
    legs = itinerary["legs"]
    assert all(
        a["scheduled_arrival"] <= b["scheduled_departure"]
        for a, b in zip(legs[:-1], legs[1:], strict=True)
    )


def test_walk_straight_to_destination():
    """A destination reached on foot is reached at arrival + walk time, not at its next bus."""
    itinerary = plan(build(make_feed(NETWORK)), "A", "B2", "7:55")
    assert [leg["mode"] for leg in itinerary["legs"]] == ["ride", "walk"]
    assert itinerary["legs"][-1]["scheduled_arrival"] == "2026-11-13T08:12:32-07:00"


def test_heuristic_never_overestimates_and_astar_matches_dijkstra():
    """For every stop pair and start time, h <= true remaining time and A* equals Dijkstra."""
    g = build(make_feed(NETWORK))
    stops = range(len(g.stop_ids))
    checked = 0
    for goal in stops:
        h = astar.heuristic_s(g, [goal])
        for origin in stops:
            for depart in ["7:50", "8:00", "8:05", "8:12"]:
                if origin == goal:
                    continue
                try:
                    exact = astar.search(g, [origin], [goal], hms(depart), use_heuristic=False)
                except astar.NoPathError:
                    with pytest.raises(astar.NoPathError):
                        astar.search(g, [origin], [goal], hms(depart))
                    continue
                arrival = exact[-1][5]
                assert h[origin] <= arrival - hms(depart)
                assert astar.search(g, [origin], [goal], hms(depart))[-1][5] == arrival
                checked += 1
    assert checked > 10


def test_max_speed_is_fastest_edge():
    """The heuristic speed is the fastest ride edge (A to D, 2190 m in 90 min, is slower)."""
    g = build(make_feed(NETWORK))
    a_to_b = graph.haversine_m(49.0, 0.0, 49.0, 0.01) / 600
    assert g.max_speed_mps == pytest.approx(max(a_to_b, 1.2))


def test_times_past_midnight():
    """A 24:30 -> 25:10 trip is planned and reported as 01:10 on the next calendar day."""
    g = build(make_feed([("T7", "R1", [("A", "24:30:00"), ("B", "25:10:00")])]))
    itinerary = plan(g, "A", "B", "24:20")
    assert itinerary["requested_departure"] == "2026-11-14T00:20:00-07:00"
    assert itinerary["legs"][0]["scheduled_arrival"] == "2026-11-14T01:10:00-07:00"
    assert itinerary["total_travel_time_s"] == 50 * 60
    assert "01:10 (+1d)" in plan_trip.format_itinerary(itinerary)


def test_no_path_returns_clear_message():
    """Nothing runs from D, so planning from D raises NoPathError naming both stops."""
    with pytest.raises(astar.NoPathError, match=r"No itinerary from Stop D \(50004\) to Stop A"):
        plan(build(make_feed(NETWORK)), "D", "A", "8:00")
    with pytest.raises(astar.NoPathError, match="same stop"):
        plan(build(make_feed(NETWORK)), "A", "A", "8:00")
    with pytest.raises(KeyError, match="99999 is not served"):
        astar.plan(build(make_feed(NETWORK)), "99999", CODES["A"], hms("8:00"))


def test_pickup_and_drop_off_restrictions():
    """No boarding where pickup_type is 1; no getting off where drop_off_type is 1."""
    no_pickup = make_feed([("T8", "R1", [("A", "8:00", None, "1"), ("B", "8:10")])])
    with pytest.raises(astar.NoPathError):
        plan(build(no_pickup), "A", "B", "7:55")
    no_drop = make_feed(
        [("T9", "R1", [("A", "8:00"), ("B", "8:10", None, None, "1"), ("C", "8:20")])]
    )
    with pytest.raises(astar.NoPathError):
        plan(build(no_drop), "A", "B", "7:55")
    assert plan(build(no_drop), "A", "C", "7:55")["legs"][0]["alight_stop_name"] == "Stop C"


def test_dwell_stays_on_one_leg():
    """A trip that waits at B (arrive 8:10, leave 8:13) is still one leg."""
    g = build(make_feed([("T1", "R1", [("A", "8:00"), ("B", "8:10", "8:13"), ("C", "8:20")])]))
    itinerary = plan(g, "A", "C", "7:55")
    assert len(itinerary["legs"]) == 1 and itinerary["n_transfers"] == 0


def test_whole_station_uses_any_bay():
    """With whole_station, a stop sharing the hub name counts as the origin."""
    stops = [
        {
            "stop_id": s,
            "stop_code": CODES[s],
            "stop_name": name,
            "stop_lat": "49.0",
            "stop_lon": str(STOPS[s]),
            "location_type": "0",
        }
        for s, name in [("A", "Hub @ Bay 1"), ("C", "Hub @ Bay 2"), ("D", "Far @ Bay 1")]
    ]
    g = build(make_feed([NETWORK[1], NETWORK[2]], stops=stops))
    assert g.station_stops(g.stop_index(CODES["A"])) == [
        g.stop_index(CODES["A"]),
        g.stop_index(CODES["C"]),
    ]
    itinerary = astar.plan(g, CODES["A"], CODES["D"], hms("8:00"), TZ)
    assert itinerary["legs"][0]["board_stop_name"] == "Hub @ Bay 2"


def test_to_legs_merges_same_trip_rides():
    """Consecutive rides on one trip merge; a walk splits legs."""
    steps = [
        ("ride", 0, 1, 10, 2, 20),
        ("ride", 0, 2, 20, 3, 30),
        ("walk", None, 3, 30, 4, 90),
        ("ride", 1, 4, 100, 5, 200),
    ]
    assert astar.to_legs(steps) == [
        ["ride", 0, 1, 10, 3, 30],
        ["walk", None, 3, 30, 4, 90],
        ["ride", 1, 4, 100, 5, 200],
    ]


def test_next_weekday_and_parse_clock():
    """Thursday -> Friday, Friday -> Monday; clock times may pass 24:00 and are validated."""
    assert graph.next_weekday(date(2026, 11, 12)) == FRI
    assert graph.next_weekday(FRI) == date(2026, 11, 16)
    assert plan_trip.parse_clock("25:10") == 90600
    assert plan_trip.parse_clock("08:00:30") == 28830
    with pytest.raises(Exception, match="HH:MM"):
        plan_trip.parse_clock("8:75")


def test_load_graph_builds_then_uses_cache(tmp_path):
    """load_graph builds from the saved zip, caches graph and transfers, then reloads them."""
    feed = make_feed(NETWORK)
    zip_path = tmp_path / "data" / "static" / "2026-11-12" / "google_transit.zip"
    zip_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name in FEED_COLUMNS:
            frame = getattr(feed, name.removesuffix(".txt"))
            archive.writestr(name, frame.to_csv(index=False))
    cfg = {
        "target_routes": {"all": ["1", "2", "3"]},
        "paths": {"static_dir": "data/static"},
        "planner": {
            "rail_routes": ["Expo Line"],
            "rail_stations": [],
            "max_walk_m": 400,
            "walk_speed_mps": 1.2,
            "transfer_buffer_s": 60,
            "cache_dir": "cache",
        },
    }
    built, cached = graph.load_graph(cfg, tmp_path, FRI)
    again, cached_again = graph.load_graph(cfg, tmp_path, FRI)
    assert (cached, cached_again) == (False, True)
    assert vars(again).keys() == vars(built).keys()
    assert again.node_time == built.node_time and again.version == "2026-11-12"
    assert list(zip_path.parent.glob("transfers_*.parquet"))
    with pytest.raises(FileNotFoundError):
        graph.load_graph(cfg, tmp_path, date(2026, 1, 5))


def test_local_time_uses_noon_minus_12h():
    """Service-day seconds map to local wall time with the UTC-7 offset."""
    moment = astar.local_time(FRI, hms("25:10"), TZ)
    assert moment.isoformat() == "2026-11-14T01:10:00-07:00"
