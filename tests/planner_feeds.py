"""Hand-built GTFS feeds and graphs shared by the planner tests (k-paths, CLI, median mode)."""

from datetime import date
from zoneinfo import ZoneInfo

import pandas as pd

from transit.planner import graph
from transit.planner.graph import FEED_COLUMNS, Feed

FRI = date(2026, 11, 13)
TZ = ZoneInfo("America/Vancouver")


def hms(text: str) -> int:
    """Return seconds after midnight for H:MM."""
    h, m = text.split(":")
    return int(h) * 3600 + int(m) * 60


def table(name, rows):
    """Build a GTFS table with the planner's columns from row dicts."""
    return pd.DataFrame(rows, columns=FEED_COLUMNS[name], dtype=object)


def make_feed(stops: dict[str, float], trips) -> Feed:
    """Return a Feed. stops: id -> longitude (all at latitude 49; 0.01 deg is about 730 m).

    trips: (trip_id, route number, [(stop, H:MM), ...]); arrival = departure at every stop.
    """
    stop_rows = [
        {
            "stop_id": s,
            "stop_code": str(10000 + i),
            "stop_name": f"Stop {s}",
            "stop_lat": "49.0",
            "stop_lon": str(lon),
            "location_type": "0",
        }
        for i, (s, lon) in enumerate(stops.items())
    ]
    stop_times, trip_rows, routes = [], [], set()
    for trip_id, route, calls in trips:
        routes.add(route)
        trip_rows.append({"trip_id": trip_id, "route_id": f"R{route}", "service_id": "WK"})
        for seq, (stop, t) in enumerate(calls, start=1):
            stop_times.append(
                {
                    "trip_id": trip_id,
                    "arrival_time": t + ":00",
                    "departure_time": t + ":00",
                    "stop_id": stop,
                    "stop_sequence": str(seq),
                }
            )
    days = dict.fromkeys(["monday", "tuesday", "wednesday", "thursday", "friday"], "1")
    calendar = {"service_id": "WK", **days, "saturday": "0", "sunday": "0"}
    return Feed(
        stops=table("stops.txt", stop_rows),
        routes=table(
            "routes.txt",
            [{"route_id": f"R{r}", "route_short_name": r} for r in sorted(routes)],
        ),
        trips=table("trips.txt", trip_rows),
        stop_times=table("stop_times.txt", stop_times),
        calendar=table(
            "calendar.txt", [{**calendar, "start_date": "20260101", "end_date": "20261231"}]
        ),
        calendar_dates=table("calendar_dates.txt", []),
    )


def build(feed: Feed) -> graph.Graph:
    """Build the graph for FRI with every route as a bus route."""
    bus = set(feed.routes["route_id"])
    transfers = graph.build_transfers(feed.stops, 400, 1.2, 60)
    return graph.build_graph(feed, FRI, bus, set(), set(), transfers)


STOPS = {"O": 0.0, "Y": 0.03, "X": 0.05, "D": 0.1}
# Five distinct ways from O to D, arriving 8:20, 8:25, 8:28, 8:35 and 8:40. Route 1 also has a
# later trip, which only differs by departure time (same legs).
FIVE_WAYS = [
    ("A1", "1", [("O", "8:00"), ("D", "8:20")]),
    ("A2", "1", [("O", "8:10"), ("D", "8:30")]),
    ("B", "2", [("O", "8:02"), ("X", "8:10")]),
    ("C", "3", [("X", "8:12"), ("D", "8:25")]),
    ("E", "4", [("O", "8:05"), ("D", "8:28")]),
    ("F", "5", [("O", "8:01"), ("Y", "8:15"), ("D", "8:35")]),
    ("G", "6", [("O", "8:03"), ("D", "8:40")]),
]


# SFU -> Metrotown at 08:00, as on the real network (2026-11-30). #1 rides the 145 from bay O to
# Production P (8:08-8:29), walks to platform P2 and takes the Expo Line 8:35-8:58: 1 transfer,
# one short platform walk. #2 walks to S2 (5 min 10 s) to catch the same 145 at 8:10, walks to
# P2, rides the Millennium Line to Lougheed L (8:34-8:36) and the Expo Line from there
# (8:38-8:58, the 2-minute minimum transfer): same arrival, 2 transfers, more walking. The
# 144 + 110 via City Hall C (9:10, 1 transfer, no walk) and the one-seat route 50 (9:20) arrive
# later. Stop codes 10000 (O) to 10006 (D).
METRO_STOPS = {
    "O": 0.0,
    "S2": 0.0041,
    "C": 0.03,
    "P": 0.06,
    "P2": 0.0603,
    "L": 0.085,
    "D": 0.12,
}
METRO_TRIPS = [
    ("T145", "145", [("O", "8:08"), ("S2", "8:10"), ("P", "8:29")]),
    ("EXPO1", "Expo", [("P2", "8:35"), ("D", "8:58")]),
    ("MIL", "Millennium", [("P2", "8:34"), ("L", "8:36")]),
    ("EXPO2", "Expo", [("L", "8:38"), ("D", "8:58")]),
    ("T144", "144", [("O", "8:12"), ("C", "8:45")]),
    ("T110", "110", [("C", "8:47"), ("D", "9:10")]),
    ("T50", "50", [("O", "8:04"), ("D", "9:20")]),
]


def ends(g, origin="O", goal="D"):
    """Return ([origin index], [goal index]) for stop ids."""
    return [g.stop_ids.index(origin)], [g.stop_ids.index(goal)]
