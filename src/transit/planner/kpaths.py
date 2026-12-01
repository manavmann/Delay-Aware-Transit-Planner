"""Up to k distinct itineraries between two stops: iterative penalties, with Yen's as fallback.

Penalty method (k_paths_penalty):
  1. Run A* and keep the best path.
  2. Multiply the cost of every ride edge on the same route segment (route, from stop, to stop)
     as that path's rides by `penalty` (default 1.5). The whole segment is penalised, not only
     the trip that was used, so the next search does not just take the same route one bus later.
  3. Run A* again; keep the result only if it is a new itinerary (same_itinerary): it must not
     ride the same sequence of trips as a kept path (even boarding or alighting elsewhere), nor
     repeat a kept path's (route, board stop, alight stop) legs. A repeat that arrives earlier,
     or as early with less walking, replaces the kept version. Its segments are penalised again
     either way.
  4. Dominance rule (applied after the duplicate rule): drop a kept itinerary if another kept
     one arrives at the same time (the same expected time in median mode) with no more
     transfers and no more walking seconds, and is strictly better on at least one of the two
     (dominates). Itineraries arriving at different times are never compared. A dropped
     itinerary does not count towards k, so the search goes on to backfill; its segments are
     still penalised.
  5. Stop at k kept paths or after max_searches searches.

Penalty factors are >= 1, so they only ever raise costs: the penalised cost of any path is at
least its true travel time, and the straight-line heuristic (distance / fastest edge speed),
which never exceeds the true remaining time, never exceeds the penalised remaining cost either.
A* therefore stays admissible (and consistent) under penalties. Kept paths carry their true,
unpenalised clock times, and the final list is sorted by true arrival time.

Fallback (k_paths_yen): if fewer than k distinct paths come back, or two kept paths use the same
sequence of routes (they differ only by where the transfers happen), Yen's k-shortest paths runs
on the same graph and the more diverse set wins (ties keep the penalty set). Yen's deviates
("spurs") at every state except mid-ride ones (getting off earlier changes only the transfer
stop), and stops after max_paths paths or max_spurs spur searches. With the dominance rule on,
Yen's applies it too and keeps generating paths until k survive it (within the same limits).

k_paths and plan_k apply the dominance rule by default (dominance=False turns it off);
k_paths_penalty and k_paths_yen leave it off unless asked.

plan_k returns planner-contract itineraries (docs/contracts.md) and the method used.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from itertools import count
from zoneinfo import ZoneInfo

import numpy as np

from transit.planner.astar import (
    MIN_TRANSFER_S,
    NoPathError,
    Path,
    endpoints,
    find_path,
    itinerary,
    no_path_error,
    to_legs,
)
from transit.planner.graph import Graph

DEFAULT_K = 5
DEFAULT_PENALTY = 1.5
MAX_SEARCHES = 15
MAX_YEN_PATHS = 15
MAX_YEN_SPURS = 150  # bounds Yen's runtime on long paths with many waiting states


@dataclass
class KPaths:
    """The chosen paths (sorted by true arrival), the method that produced them, and counts."""

    paths: list[Path]
    method: str  # "penalty" or "yen"
    searches: int  # A* searches run by the penalty method
    yen_tried: bool


def leg_signature(graph: Graph, path: Path) -> tuple:
    """Return the ride legs as (route, board stop, alight stop); walks are not included."""
    return tuple(
        (graph.trip_routes[trip], a, b)
        for kind, trip, a, _, b, _ in to_legs(path.steps)
        if kind == "ride"
    )


def trip_sequence(graph: Graph, path: Path) -> tuple:
    """Return the trip_ids ridden, in order (board and alight stops do not matter)."""
    return tuple(graph.trip_ids[trip] for kind, trip, *_ in to_legs(path.steps) if kind == "ride")


def route_sequence(graph: Graph, path: Path) -> tuple:
    """Return the routes ridden, in order."""
    return tuple(route for route, _, _ in leg_signature(graph, path))


def same_itinerary(graph: Graph, p: Path, q: Path) -> bool:
    """True if two paths count as the same itinerary.

    They are the same if they ride the same sequence of trips, even when they board or alight at
    different stops (e.g. walking to catch the same bus one stop later), or if their ride legs
    match as (route, board stop, alight stop) (the same route one bus later).
    """
    return trip_sequence(graph, p) == trip_sequence(graph, q) or leg_signature(
        graph, p
    ) == leg_signature(graph, q)


def _preferred(p: Path, q: Path) -> bool:
    """True if p beats q as the representative of one itinerary: earlier, then less walking."""
    return (p.arrival, p.tiebreak[1]) < (q.arrival, q.tiebreak[1])


def add_distinct(graph: Graph, kept: list[Path], path: Path) -> bool:
    """Add path to kept unless it repeats a kept itinerary; return True if it was new.

    A repeat that arrives earlier (or as early with less walking) than every kept path it
    matches replaces them, so each itinerary keeps its best version.
    """
    matches = [i for i, q in enumerate(kept) if same_itinerary(graph, path, q)]
    if not matches:
        kept.append(path)
        return True
    if all(_preferred(path, kept[i]) for i in matches):
        for i in reversed(matches):
            del kept[i]
        kept.append(path)
    return False


def distinct(graph: Graph, paths: list[Path]) -> list[Path]:
    """Return the distinct itineraries among paths (best version of each), sorted by arrival."""
    kept: list[Path] = []
    for path in paths:
        add_distinct(graph, kept, path)
    return _sort(kept)


def criteria(path: Path) -> tuple[int, int]:
    """Return (transfers, walk seconds) for the dominance rule; lower is better."""
    boardings, walk_s = path.tiebreak
    return max(boardings - 1, 0), walk_s


def dominates(p: Path, q: Path) -> bool:
    """True if p arrives at the same time as q (the expected time in median mode) with no more
    transfers and no more walking, and is strictly better on at least one of the two.

    Itineraries arriving at different times never dominate each other.
    """
    a, b = criteria(p), criteria(q)
    return p.arrival == q.arrival and a != b and all(x <= y for x, y in zip(a, b, strict=True))


def non_dominated(paths: list[Path]) -> list[Path]:
    """Return the paths no other path in the list dominates, in their original order."""
    return [q for q in paths if not any(dominates(p, q) for p in paths)]


def keep(graph: Graph, paths: list[Path], dominance: bool) -> list[Path]:
    """Return the distinct itineraries among paths, minus dominated ones when dominance is on,
    sorted by arrival."""
    kept = distinct(graph, paths)
    return non_dominated(kept) if dominance else kept


def diversity(graph: Graph, paths: list[Path]) -> tuple[int, int, int]:
    """Return (distinct route sequences, distinct routes used, distinct itineraries): higher is
    more diverse. Itineraries are distinct by same_itinerary."""
    sequences = {route_sequence(graph, p) for p in paths}
    routes = {route for seq in sequences for route in seq}
    return len(sequences), len(routes), len(distinct(graph, paths))


def segment_keys(graph: Graph) -> np.ndarray:
    """Return one integer per ride edge identifying its (route, from stop, to stop) segment."""
    n_stops = len(graph.stop_ids)
    route_index = {route: i for i, route in enumerate(sorted(set(graph.trip_routes)))}
    trip_route = np.array([route_index[r] for r in graph.trip_routes], dtype=np.int64)
    src_node = np.repeat(np.arange(graph.n_nodes), np.diff(graph.ride_start))
    node_stop = np.asarray(graph.node_stop, dtype=np.int64)
    src = node_stop[src_node]
    dst = node_stop[np.asarray(graph.ride_dst, dtype=np.int64)]
    route = trip_route[np.asarray(graph.ride_trip, dtype=np.int64)]
    return (route * n_stops + src) * n_stops + dst


def _sort(paths: list[Path]) -> list[Path]:
    """Sort paths by true arrival, then fewer boardings, then less walking."""
    return sorted(paths, key=lambda p: (p.arrival, p.tiebreak))


def k_paths_penalty(
    graph: Graph,
    origins: list[int],
    goals: list[int],
    depart_s: int,
    k: int = DEFAULT_K,
    penalty: float = DEFAULT_PENALTY,
    max_searches: int = MAX_SEARCHES,
    dominance: bool = False,
    min_transfer_s: int = MIN_TRANSFER_S,
) -> tuple[list[Path], int]:
    """Return (up to k distinct paths sorted by true arrival, searches run).

    With dominance on, a path dominated by another kept path (see dominates) is dropped after
    the duplicate rule and the search continues, within max_searches, to fill its place.
    Raises ValueError if penalty < 1 (it would break the heuristic's admissibility) and
    NoPathError if even the first search finds nothing.
    """
    if penalty < 1:
        raise ValueError(f"penalty must be >= 1 so costs only go up, got {penalty}")
    segments = segment_keys(graph)
    segment_factor: dict[int, float] = {}
    edge_factor: dict[int, float] = {}
    kept: list[Path] = []
    searches = 0
    while len(kept) < k and searches < max_searches:
        path = find_path(
            graph,
            origins,
            goals,
            depart_s,
            ride_factor=edge_factor,
            min_transfer_s=min_transfer_s,
        )
        searches += 1
        added = add_distinct(graph, kept, path)
        if dominance:
            kept[:] = non_dominated(kept)
            added = added and any(p is path for p in kept)
        used = {int(segments[key[1]]) for key, _ in path.trans if key[0] == "ride"}
        if not added and (penalty == 1 or not used):
            break  # the next search would return the same path again
        for segment in used:
            segment_factor[segment] = segment_factor.get(segment, 1.0) * penalty
        penalised = np.flatnonzero(np.isin(segments, list(segment_factor)))
        edge_factor = {int(e): segment_factor[int(segments[e])] for e in penalised}
    return _sort(kept), searches


def _spur_points(path: Path) -> list[int]:
    """Return the state indices Yen's may deviate at: every state except mid-ride ones.

    A mid-ride state (the next move stays on the same trip) only allows getting off earlier,
    which changes the transfer stop but not the routes, so it adds no route diversity. Waiting
    states are kept: boarding a different bus there is the main source of alternatives.
    """
    points = []
    for i, (key, _) in enumerate(path.trans):
        prev = path.trans[i - 1][0] if i else None
        same_trip = (
            prev is not None
            and key[0] == "ride"
            and prev[0] == "ride"
            and path.info[i][3] == path.info[i + 1][3]
        )
        if not same_trip:
            points.append(i)
    return points


def k_paths_yen(
    graph: Graph,
    origins: list[int],
    goals: list[int],
    depart_s: int,
    k: int = DEFAULT_K,
    max_paths: int = MAX_YEN_PATHS,
    max_spurs: int = MAX_YEN_SPURS,
    dominance: bool = False,
    min_transfer_s: int = MIN_TRANSFER_S,
) -> list[Path]:
    """Return up to k paths with distinct ride legs from Yen's k-shortest paths (true times).

    Yen's generates paths in order of arrival time; ones that repeat an earlier itinerary
    (same_itinerary) are generated (they are needed to continue) but only the best version of
    each itinerary is returned. With dominance on, dominated itineraries are dropped as well and
    do not count towards k. It stops after max_paths paths or max_spurs spur searches, whichever
    comes first.
    """
    first = find_path(graph, origins, goals, depart_s, min_transfer_s=min_transfer_s)
    accepted = [first]
    candidates: list[tuple] = []
    queued = {first.keys}
    tie = count()
    spurs = 0
    while len(accepted) < max_paths and spurs < max_spurs:
        if len(keep(graph, accepted, dominance)) >= k:
            break
        prev = accepted[-1]
        for i in _spur_points(prev):
            if spurs >= max_spurs:
                break
            spurs += 1
            root_keys = prev.keys[:i]
            spur_state = prev.states[i]
            banned = {
                (spur_state, p.keys[i])
                for p in accepted
                if len(p.keys) > i and p.keys[:i] == root_keys and p.states[i] == spur_state
            }
            start = None if i == 0 else (spur_state, *prev.info[i])
            try:
                spur = find_path(
                    graph,
                    origins,
                    goals,
                    depart_s,
                    banned=banned,
                    start=start,
                    min_transfer_s=min_transfer_s,
                )
            except NoPathError:
                continue
            if i == 0:
                path = spur
            else:
                path = Path(
                    states=prev.states[:i] + spur.states,
                    trans=prev.trans[:i] + spur.trans,
                    info=prev.info[:i] + spur.info,
                )
            if path.keys not in queued:
                queued.add(path.keys)
                heapq.heappush(candidates, (path.arrival, path.tiebreak, next(tie), path))
        if not candidates:
            break
        accepted.append(heapq.heappop(candidates)[3])
    return keep(graph, accepted, dominance)[:k]


def k_paths(
    graph: Graph,
    origins: list[int],
    goals: list[int],
    depart_s: int,
    k: int = DEFAULT_K,
    penalty: float = DEFAULT_PENALTY,
    max_searches: int = MAX_SEARCHES,
    dominance: bool = True,
    min_transfer_s: int = MIN_TRANSFER_S,
) -> KPaths:
    """Return up to k distinct paths: the penalty method, or Yen's when that is more diverse.

    With dominance on (the default), no returned path is dominated by another (see dominates);
    both methods keep searching, within their limits, to replace the ones dropped.
    """
    paths, searches = k_paths_penalty(
        graph, origins, goals, depart_s, k, penalty, max_searches, dominance, min_transfer_s
    )
    weak = len(paths) < k or diversity(graph, paths)[0] < len(paths)
    if not weak:
        return KPaths(paths, "penalty", searches, yen_tried=False)
    yen = k_paths_yen(
        graph, origins, goals, depart_s, k, dominance=dominance, min_transfer_s=min_transfer_s
    )
    if diversity(graph, yen) > diversity(graph, paths):
        return KPaths(yen, "yen", searches, yen_tried=True)
    return KPaths(paths, "penalty", searches, yen_tried=True)


@dataclass
class PlanResult:
    """plan_k output: contract itineraries sorted by arrival, plus how they were found."""

    itineraries: list[dict]
    method: str
    searches: int
    yen_tried: bool
    seconds: float


def plan_k(
    graph: Graph,
    origin_code: str,
    destination_code: str,
    depart_s: int,
    k: int = DEFAULT_K,
    penalty: float = DEFAULT_PENALTY,
    tz: ZoneInfo | None = None,
    whole_station: bool = True,
    scheduled_times=None,
    dominance: bool = True,
    min_transfer_s: int = MIN_TRANSFER_S,
) -> PlanResult:
    """Plan up to k distinct itineraries and return them as planner-contract dicts.

    dominance=False also keeps itineraries another one beats on arrival, transfers and walking.

    scheduled_times (median mode) maps a path's to_legs list to one (scheduled departure,
    scheduled arrival) pair per leg; the graph's times are then expected times. Raises
    NoPathError (message names both stops, the time and the date) or KeyError (unknown stop).
    """
    tz = tz or ZoneInfo("America/Vancouver")
    origins, goals = endpoints(graph, origin_code, destination_code, whole_station)
    started = time.perf_counter()
    try:
        found = k_paths(
            graph,
            origins,
            goals,
            depart_s,
            k,
            penalty,
            dominance=dominance,
            min_transfer_s=min_transfer_s,
        )
    except NoPathError as exc:
        raise no_path_error(graph, origin_code, destination_code, depart_s, tz, exc) from None
    itineraries = []
    for path in found.paths:
        steps = path.steps
        scheduled = scheduled_times(to_legs(steps)) if scheduled_times else None
        itineraries.append(
            itinerary(graph, origin_code, destination_code, depart_s, steps, tz, scheduled)
        )
    return PlanResult(
        itineraries=itineraries,
        method=found.method,
        searches=found.searches,
        yen_tried=found.yen_tried,
        seconds=time.perf_counter() - started,
    )
