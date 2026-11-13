"""A* earliest-arrival search on the time-expanded schedule graph (schedule only).

Cost is clock time, so g(node) is the node's time. The heuristic is the straight-line distance to
the nearest destination stop divided by the fastest edge speed in the graph. Every edge takes at
least distance / that speed, so the heuristic never overestimates and is consistent: the first
time a destination stop is popped, its arrival time is the earliest possible.

Search states are (node, mode):
- FREE_WALK: at the stop, just off a vehicle (or at the origin); may walk to a nearby stop;
- FREE: at the stop after waiting or walking; walking again is never earlier than walking
  straight away, so it is not allowed;
- trip index >= 0: still on that trip because drop-off is not allowed at this stop.
Boarding needs pickup allowed. Ties on arrival time go to fewer boardings, then less walking.

The output follows the planner contract in docs/contracts.md.
"""

from __future__ import annotations

import heapq
import math
from datetime import date, datetime, time, timedelta, timezone
from itertools import count
from zoneinfo import ZoneInfo

import numpy as np

from transit.planner.graph import Graph, haversine_m

FREE_WALK = -1
FREE = -2
GOAL = (-1, FREE)  # pseudo-state: reached a destination stop on foot
NO_TRIP = -1


class NoPathError(Exception):
    """No itinerary reaches the destination on the service date."""


def heuristic_s(graph: Graph, goal_stops: list[int]) -> list[float]:
    """Return, per stop, straight-line distance to the nearest goal stop / max speed (seconds)."""
    if math.isinf(graph.max_speed_mps):
        return [0.0] * len(graph.stop_ids)
    dist = np.min(
        [
            haversine_m(graph.stop_lat, graph.stop_lon, graph.stop_lat[g], graph.stop_lon[g])
            for g in goal_stops
        ],
        axis=0,
    )
    return (dist / graph.max_speed_mps).tolist()


def search(
    graph: Graph,
    origin_stops: list[int],
    goal_stops: list[int],
    depart_s: int,
    use_heuristic: bool = True,
) -> list[tuple]:
    """Return the earliest-arrival path as steps, or raise NoPathError.

    Each step is ("ride", trip, from_stop, from_time, to_stop, to_time) or
    ("walk", None, from_stop, from_time, to_stop, to_time). With use_heuristic=False this is
    plain Dijkstra (used by the tests to check A*).
    """
    goals = set(goal_stops)
    if goals & set(origin_stops):
        raise NoPathError("origin and destination are the same stop or station")
    h = heuristic_s(graph, goal_stops) if use_heuristic else [0.0] * len(graph.stop_ids)
    node_stop, node_time = graph.node_stop, graph.node_time
    tie = count()
    heap: list[tuple] = []
    closed: dict[tuple, tuple] = {}

    def push(t, cost, state, parent, step, last_trip):
        """Queue a state with priority (arrival-time bound, boardings, walk seconds)."""
        f = t + (0.0 if state == GOAL else h[node_stop[state[0]]])
        heapq.heappush(heap, (f, cost, next(tie), t, state, parent, step, last_trip))

    def push_walks(stop, t, cost, parent):
        """Queue walks from a stop at time t: straight to a goal, or to the next event there."""
        for other, walk_s in graph.walks[stop]:
            step = ("walk", None, stop, t, other, t + walk_s)
            walked = (cost[0], cost[1] + walk_s)
            if other in goals:
                push(t + walk_s, walked, GOAL, parent, step, NO_TRIP)
                continue
            node = graph.first_node_at(other, t + walk_s)
            if node is not None:
                push(node_time[node], walked, (node, FREE), parent, step, NO_TRIP)

    for stop in origin_stops:
        node = graph.first_node_at(stop, depart_s)
        if node is not None:
            push(node_time[node], (0, 0), (node, FREE), None, None, NO_TRIP)
        push_walks(stop, depart_s, (0, 0), None)

    while heap:
        _, cost, _, t, state, parent, step, last_trip = heapq.heappop(heap)
        if state in closed:
            continue
        node, mode = state
        if mode == FREE and (node, FREE_WALK) in closed:
            continue
        closed[state] = (parent, step)
        if state == GOAL or (mode < 0 and node_stop[node] in goals):
            return _path(closed, state)
        for e in range(graph.ride_start[node], graph.ride_start[node + 1]):
            trip = graph.ride_trip[e]
            if mode >= 0 and trip != mode:
                continue
            boarding = trip != last_trip
            if boarding and not graph.ride_board_ok[e]:
                continue
            dst = graph.ride_dst[e]
            next_mode = FREE_WALK if graph.ride_alight_ok[e] else trip
            step = ("ride", trip, node_stop[node], t, node_stop[dst], node_time[dst])
            push(node_time[dst], (cost[0] + boarding, cost[1]), (dst, next_mode), state, step, trip)
        if mode >= 0:
            continue
        nxt = node + 1
        if nxt < graph.n_nodes and node_stop[nxt] == node_stop[node]:
            push(node_time[nxt], cost, (nxt, FREE), state, None, last_trip)
        if mode == FREE_WALK:
            push_walks(node_stop[node], t, cost, state)
    raise NoPathError("no itinerary reaches the destination on this service date")


def _path(closed: dict, state: tuple) -> list[tuple]:
    """Follow parent links back from the final state and return the ride and walk steps."""
    steps = []
    while state is not None:
        parent, step = closed[state]
        if step is not None:
            steps.append(step)
        state = parent
    return steps[::-1]


def to_legs(steps: list[tuple]) -> list[list]:
    """Merge consecutive ride steps on the same trip into one leg; walks are their own legs."""
    legs: list[list] = []
    for kind, trip, a, ta, b, tb in steps:
        if kind == "ride" and legs and legs[-1][0] == "ride" and legs[-1][1] == trip:
            legs[-1][4:6] = [b, tb]
        else:
            legs.append([kind, trip, a, ta, b, tb])
    return legs


def local_time(service_date: date, seconds: int, tz: ZoneInfo) -> datetime:
    """Return the moment `seconds` after the service day's reference time (noon - 12 h)."""
    noon = datetime.combine(service_date, time(12), tzinfo=tz)
    return (noon.astimezone(timezone.utc) + timedelta(seconds=seconds - 12 * 3600)).astimezone(tz)


def plan(
    graph: Graph,
    origin_code: str,
    destination_code: str,
    depart_s: int,
    tz: ZoneInfo | None = None,
    whole_station: bool = True,
) -> dict:
    """Plan the earliest-arriving itinerary and return it as a planner-contract dict.

    With whole_station, every stop sharing the name before " @ " (all bays and platforms of a
    hub) counts as the origin or destination. Raises NoPathError or KeyError (unknown stop).
    """
    tz = tz or ZoneInfo("America/Vancouver")
    origin = graph.stop_index(origin_code)
    destination = graph.stop_index(destination_code)
    origins = graph.station_stops(origin) if whole_station else [origin]
    goals = graph.station_stops(destination) if whole_station else [destination]
    try:
        steps = search(graph, origins, goals, depart_s)
    except NoPathError as exc:
        raise NoPathError(
            f"No itinerary from {graph.stop_names[origin]} ({origin_code}) to "
            f"{graph.stop_names[destination]} ({destination_code}) leaving after "
            f"{local_time(graph.service_date, depart_s, tz):%H:%M} on {graph.service_date}: {exc}."
        ) from None

    def iso(seconds: int) -> str:
        """Format a service-day time as ISO 8601 with the local offset."""
        return local_time(graph.service_date, seconds, tz).isoformat(timespec="seconds")

    legs = [
        {
            "mode": kind,
            "route_short_name": graph.trip_routes[trip] if kind == "ride" else None,
            "trip_id": graph.trip_ids[trip] if kind == "ride" else None,
            "board_stop_name": graph.stop_names[a],
            "alight_stop_name": graph.stop_names[b],
            "scheduled_departure": iso(ta),
            "scheduled_arrival": iso(tb),
        }
        for kind, trip, a, ta, b, tb in to_legs(steps)
    ]
    rides = sum(leg["mode"] == "ride" for leg in legs)
    return {
        "service_date": graph.service_date.isoformat(),
        "origin": {"stop_code": str(origin_code), "stop_name": graph.stop_names[origin]},
        "destination": {
            "stop_code": str(destination_code),
            "stop_name": graph.stop_names[destination],
        },
        "requested_departure": iso(depart_s),
        "legs": legs,
        "total_travel_time_s": int(steps[-1][5] - depart_s),
        "n_transfers": max(rides - 1, 0),
        "p_on_time": None,
        "arrival_quantiles": None,
    }
