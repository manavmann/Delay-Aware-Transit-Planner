"""A* earliest-arrival search on the time-expanded schedule graph (schedule only).

Cost is clock time, so g(node) is the node's time. The heuristic is the straight-line distance to
the nearest destination stop divided by the fastest edge speed in the graph. Every edge takes at
least distance / that speed, so the heuristic never overestimates and is consistent: the first
time a destination stop is popped, its arrival time is the earliest possible.

Search states are (node, mode):
- FREE_WALK: just got off a vehicle at this stop. From here the rider can only reach the
  destination, board another vehicle at the first event at this stop at least min_transfer_s
  later (a "transfer" move), or walk to a nearby stop (taking at least min_transfer_s);
- FREE: at the stop, free to board, after the transfer time, a walk, or at the origin; walking
  again is never earlier than walking straight away, so it is not allowed;
- trip index >= 0: on board that trip (every ride edge leads here, so a rider can stay on; it
  is the only option where drop-off is not allowed).
Boarding needs pickup allowed. Ties on arrival time go to fewer boardings, then less walking.
The minimum transfer time defaults to MIN_TRANSFER_S (configs/routes.yaml planner.min_transfer_s
in the scripts).

find_path can also run with ride-edge cost factors (kpaths.py uses them to steer later searches
away from routes already used) and with banned transitions or a mid-path start state (Yen's
k-shortest paths). The search then orders states by a cost g that is separate from the clock
time t: a ride edge adds factor * (its duration), waiting and walking add their duration. With
every factor >= 1, g is never below the clock time, so the heuristic is still a lower bound on
the remaining cost and stays consistent.

The output follows the planner contract in docs/contracts.md.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from itertools import count
from zoneinfo import ZoneInfo

import numpy as np

from transit.planner.graph import Graph, haversine_m

FREE_WALK = -1
FREE = -2
GOAL = (-1, FREE)  # pseudo-state: reached a destination stop on foot
START = (-2, FREE)  # pseudo-state: at the origin before the first move
NO_TRIP = -1
MIN_TRANSFER_S = 120  # least time between getting off one vehicle and boarding another


@dataclass
class Path:
    """One search result.

    states[0] is START (or the spur start state); trans[i] = (key, step) moves from states[i] to
    states[i + 1]. key is ("start", node), ("walk", from_stop, to_stop), ("ride", edge) or
    ("wait",); step is the ride/walk step (see search) or None. info[i] = (clock time, cost g,
    (boardings, walk seconds), last trip) at states[i], so a search can restart there.
    """

    states: list[tuple]
    trans: list[tuple]
    info: list[tuple]

    @property
    def steps(self) -> list[tuple]:
        """Return the ride and walk steps in travel order."""
        return [step for _, step in self.trans if step is not None]

    @property
    def keys(self) -> tuple:
        """Return the transition keys, which identify the path exactly."""
        return tuple(key for key, _ in self.trans)

    @property
    def arrival(self) -> int:
        """Return the clock time at the destination (true, never penalised)."""
        return int(self.info[-1][0])

    @property
    def cost(self) -> float:
        """Return the search cost g at the destination (the arrival time when unpenalised)."""
        return float(self.info[-1][1])

    @property
    def tiebreak(self) -> tuple:
        """Return (boardings, walk seconds) at the destination."""
        return self.info[-1][2]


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
    return find_path(graph, origin_stops, goal_stops, depart_s, use_heuristic=use_heuristic).steps


def find_path(
    graph: Graph,
    origin_stops: list[int],
    goal_stops: list[int],
    depart_s: int,
    *,
    use_heuristic: bool = True,
    ride_factor: Mapping[int, float] | None = None,
    banned: frozenset | set = frozenset(),
    start: tuple | None = None,
    min_transfer_s: int = MIN_TRANSFER_S,
) -> Path:
    """Return the lowest-cost path as a Path, or raise NoPathError.

    min_transfer_s is the least time between getting off one vehicle and boarding another, at
    the same stop or (if the walk is shorter) after walking to a nearby one. Staying on the same
    trip, and walks from the origin or to the destination, are not transfers.

    ride_factor maps a ride edge index to a cost multiplier (>= 1; missing edges use 1). banned
    holds (state, key) transitions that may not be taken. start = (state, clock time, cost g,
    (boardings, walk s), last trip) begins the search at that state instead of the origin
    (origin_stops and depart_s are then unused). Clock times in the result are always true
    schedule times; only the search order uses the factors.
    """
    goals = set(goal_stops)
    if start is None and goals & set(origin_stops):
        raise NoPathError("origin and destination are the same stop or station")
    h = heuristic_s(graph, goal_stops) if use_heuristic else [0.0] * len(graph.stop_ids)
    factor = ride_factor or {}
    node_stop, node_time = graph.node_stop, graph.node_time
    tie = count()
    heap: list[tuple] = []
    closed: dict[tuple, tuple] = {}

    def push(t, g, cost, state, parent, step, key, last_trip):
        """Queue a state with priority (cost bound, boardings, walk seconds)."""
        if (parent, key) in banned:
            return
        f = g + (0.0 if state == GOAL else h[node_stop[state[0]]])
        heapq.heappush(heap, (f, cost, next(tie), g, t, state, parent, step, key, last_trip))

    def push_walks(stop, t, g, cost, parent, min_s=0):
        """Queue walks from a stop at time t: straight to a goal, or to the next event there.

        A walk to another vehicle takes at least min_s (the minimum transfer time); a walk to
        the destination is not a transfer and takes its walking time.
        """
        for other, walk_s in graph.walks[stop]:
            step = ("walk", None, stop, t, other, t + walk_s)
            key = ("walk", stop, other)
            walked = (cost[0], cost[1] + walk_s)
            if other in goals:
                push(t + walk_s, g + walk_s, walked, GOAL, parent, step, key, NO_TRIP)
                continue
            node = graph.first_node_at(other, t + max(walk_s, min_s))
            if node is not None:
                arrive = node_time[node]
                push(arrive, g + arrive - t, walked, (node, FREE), parent, step, key, NO_TRIP)

    if start is None:
        closed[START] = (None, None, None, depart_s, depart_s, (0, 0), NO_TRIP)
        for stop in origin_stops:
            node = graph.first_node_at(stop, depart_s)
            if node is not None:
                t0 = node_time[node]
                push(t0, t0, (0, 0), (node, FREE), START, None, ("start", node), NO_TRIP)
            push_walks(stop, depart_s, depart_s, (0, 0), START)
    else:
        state0, t0, g0, cost0, trip0 = start
        heapq.heappush(heap, (g0, cost0, next(tie), g0, t0, state0, None, None, None, trip0))

    while heap:
        _, cost, _, g, t, state, parent, step, key, last_trip = heapq.heappop(heap)
        if state in closed:
            continue
        node, mode = state
        closed[state] = (parent, step, key, t, g, cost, last_trip)
        if state == GOAL or (mode < 0 and node_stop[node] in goals):
            return _trace(closed, state)
        if mode == FREE_WALK:
            # Just off a vehicle: board another one no sooner than min_transfer_s later at this
            # stop, or walk (taking at least min_transfer_s) to a nearby one.
            stop = node_stop[node]
            ready = graph.first_node_at(stop, t + min_transfer_s)
            if ready is not None:
                t2 = node_time[ready]
                push(t2, g + t2 - t, cost, (ready, FREE), state, None, ("transfer", node), NO_TRIP)
            push_walks(stop, t, g, cost, state, min_transfer_s)
            continue
        for e in range(graph.ride_start[node], graph.ride_start[node + 1]):
            trip = graph.ride_trip[e]
            if mode >= 0 and trip != mode:
                continue
            boarding = trip != last_trip
            if boarding and not graph.ride_board_ok[e]:
                continue
            dst = graph.ride_dst[e]
            t2 = node_time[dst]
            step = ("ride", trip, node_stop[node], t, node_stop[dst], t2)
            g2 = g + factor.get(e, 1.0) * (t2 - t)
            ride_cost = (cost[0] + boarding, cost[1])
            # Stay aboard (to ride on), and, where drop-off is allowed, get off.
            push(t2, g2, ride_cost, (dst, trip), state, step, ("ride", e), trip)
            if graph.ride_alight_ok[e]:
                push(t2, g2, ride_cost, (dst, FREE_WALK), state, step, ("ride", e), trip)
        if mode >= 0:
            continue
        nxt = node + 1
        if nxt < graph.n_nodes and node_stop[nxt] == node_stop[node]:
            t2 = node_time[nxt]
            push(t2, g + t2 - t, cost, (nxt, FREE), state, None, ("wait",), last_trip)
    raise NoPathError("no itinerary reaches the destination on this service date")


def _trace(closed: dict, state: tuple) -> Path:
    """Follow parent links back from the final state and return the Path."""
    states, trans, info = [], [], []
    while state is not None:
        parent, step, key, t, g, cost, last_trip = closed[state]
        states.append(state)
        info.append((t, g, cost, last_trip))
        if key is not None:
            trans.append((key, step))
        state = parent
    return Path(states=states[::-1], trans=trans[::-1], info=info[::-1])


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
    origins, goals = endpoints(graph, origin_code, destination_code, whole_station)
    try:
        steps = search(graph, origins, goals, depart_s)
    except NoPathError as exc:
        raise no_path_error(graph, origin_code, destination_code, depart_s, tz, exc) from None
    return itinerary(graph, origin_code, destination_code, depart_s, steps, tz)


def endpoints(
    graph: Graph, origin_code: str, destination_code: str, whole_station: bool = True
) -> tuple[list[int], list[int]]:
    """Return (origin stops, goal stops) for two stop_codes; KeyError if one is unknown.

    With whole_station every bay or platform of the hub (same name before " @ ") counts.
    """
    origin = graph.stop_index(origin_code)
    destination = graph.stop_index(destination_code)
    if not whole_station:
        return [origin], [destination]
    return graph.station_stops(origin), graph.station_stops(destination)


def no_path_error(
    graph: Graph, origin_code: str, destination_code: str, depart_s: int, tz: ZoneInfo, exc
) -> NoPathError:
    """Return a NoPathError naming both stops, the departure time and the date."""
    origin = graph.stop_names[graph.stop_index(origin_code)]
    destination = graph.stop_names[graph.stop_index(destination_code)]
    return NoPathError(
        f"No itinerary from {origin} ({origin_code}) to {destination} ({destination_code}) "
        f"leaving after {local_time(graph.service_date, depart_s, tz):%H:%M} on "
        f"{graph.service_date}: {exc}."
    )


def itinerary(
    graph: Graph,
    origin_code: str,
    destination_code: str,
    depart_s: int,
    steps: list[tuple],
    tz: ZoneInfo,
    scheduled: list[tuple[int, int]] | None = None,
) -> dict:
    """Return one planner-contract itinerary for a path's steps.

    Without scheduled, the step times are schedule times and expected_* stay null. With
    scheduled (one (departure, arrival) pair in seconds per leg of to_legs(steps)), the step
    times are expected times (median-delay mode): they fill expected_*, scheduled_* come from
    scheduled, and total_travel_time_s uses the expected arrival.
    """

    def iso(seconds: int) -> str:
        """Format a service-day time as ISO 8601 with the local offset."""
        return local_time(graph.service_date, seconds, tz).isoformat(timespec="seconds")

    legs = []
    for i, (kind, trip, a, ta, b, tb) in enumerate(to_legs(steps)):
        sched = scheduled[i] if scheduled is not None else (ta, tb)
        legs.append(
            {
                "mode": kind,
                "route_short_name": graph.trip_routes[trip] if kind == "ride" else None,
                "trip_id": graph.trip_ids[trip] if kind == "ride" else None,
                "board_stop_name": graph.stop_names[a],
                "alight_stop_name": graph.stop_names[b],
                "scheduled_departure": iso(sched[0]),
                "scheduled_arrival": iso(sched[1]),
                "expected_departure": iso(ta) if scheduled is not None else None,
                "expected_arrival": iso(tb) if scheduled is not None else None,
            }
        )
    origin = graph.stop_index(origin_code)
    destination = graph.stop_index(destination_code)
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
