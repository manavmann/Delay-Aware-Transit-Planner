"""Plan k itineraries, score each by Monte Carlo against a deadline, and rank them.

plan_reliable fills the planner contract's p_on_time and arrival_quantiles (docs/contracts.md)
plus deadline, p_miss_first_vehicle, transfer_risks and p_never_arrives, and orders the list by
p_on_time, then median arrival. It then drops clutter (drop_clutter): itineraries with more than
max_extra_transfers transfers above the best one's, or whose median arrival is more than
max_later_s after the best one's.

find_latest_safe_departure replans at each candidate time t (safe_departure.py). t is when to be
at the origin stop: the planner only offers first vehicles scheduled at least origin_buffer_s
after t, and the Monte Carlo has the rider waiting from t (so a bus that leaves a little early is
still caught). To stay fast it uses the penalty method only (no Yen's fallback) with k = 3 per
replan; only the best p_on_time matters there.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import numpy as np

from transit.decision import montecarlo as mc
from transit.decision.safe_departure import DEFAULT_CONFIDENCE, SafeDeparture
from transit.decision.safe_departure import latest_safe_departure as search_latest
from transit.planner.astar import (
    MIN_TRANSFER_S,
    NoPathError,
    endpoints,
    itinerary,
    local_time,
    to_legs,
)
from transit.planner.graph import Graph
from transit.planner.kpaths import DEFAULT_K, DEFAULT_PENALTY, KPaths, k_paths, k_paths_penalty

MAX_EXTRA_TRANSFERS = 2  # keep itineraries with at most this many transfers above the best's
MAX_LATER_S = 30 * 60  # keep itineraries arriving (median) at most this long after the best
ORIGIN_BUFFER_S = 120  # be at the origin stop this long before the first vehicle's schedule
SEARCH_K = 3  # itineraries per replan in the latest safe departure search


@dataclass
class ReliablePlan:
    """Ranked contract itineraries with Monte Carlo fields filled, and how they were found."""

    itineraries: list[dict]
    reliabilities: list[mc.Reliability]  # same order as itineraries
    method: str
    seconds: float
    dropped: int = 0  # itineraries removed by drop_clutter
    paths: list = field(default_factory=list)  # planner paths, same order as itineraries

    @property
    def best_p_on_time(self) -> float:
        """The highest p_on_time among the itineraries (0 when there are none)."""
        return self.reliabilities[0].p_on_time if self.reliabilities else 0.0


def _iso(graph: Graph, seconds: float, tz: ZoneInfo) -> str | None:
    """Format a service-day time as ISO 8601, or None for inf (never arrives)."""
    if not np.isfinite(seconds):
        return None
    return local_time(graph.service_date, int(round(seconds)), tz).isoformat(timespec="seconds")


def add_reliability(
    it: dict, rel: mc.Reliability, graph: Graph, deadline_s: int, tz: ZoneInfo
) -> dict:
    """Fill a contract itinerary's Monte Carlo fields from its Reliability (returns it)."""
    rides = [leg for leg in it["legs"] if leg["mode"] == "ride"]
    it["deadline"] = _iso(graph, deadline_s, tz)
    it["p_on_time"] = round(rel.p_on_time, 4)
    it["arrival_quantiles"] = {
        "p05": _iso(graph, rel.arrival_p05, tz),
        "p50": _iso(graph, rel.arrival_p50, tz),
        "p95": _iso(graph, rel.arrival_p95, tz),
    }
    it["p_miss_first_vehicle"] = (
        None if rel.p_miss_first_vehicle is None else round(rel.p_miss_first_vehicle, 4)
    )
    it["transfer_risks"] = [
        {
            "at_stop_name": rides[i + 1]["board_stop_name"],
            "from_route": rides[i]["route_short_name"],
            "to_route": rides[i + 1]["route_short_name"],
            "p_miss": round(p, 4),
        }
        for i, p in enumerate(rel.p_miss_transfers)
    ]
    it["p_never_arrives"] = round(rel.p_never_arrives, 4)
    return it


def drop_clutter(
    n_transfers: list[int],
    median_arrival_s: list[float],
    max_extra_transfers: int | None = MAX_EXTRA_TRANSFERS,
    max_later_s: float | None = MAX_LATER_S,
) -> list[int]:
    """Return the positions to keep of a ranked list (position 0 is the best itinerary).

    Drops an itinerary with more than max_extra_transfers transfers above the best one's, or
    whose median arrival is more than max_later_s after the best one's (one that never arrives
    in most scenarios counts as infinitely late). None turns a rule off. The best is always kept.
    """
    if not n_transfers:
        return []
    best_transfers, best_arrival = n_transfers[0], median_arrival_s[0]
    keep = []
    for i, (transfers, arrival) in enumerate(zip(n_transfers, median_arrival_s, strict=True)):
        if i > 0:
            if max_extra_transfers is not None and transfers > best_transfers + max_extra_transfers:
                continue
            if (
                max_later_s is not None
                and np.isfinite(best_arrival)
                and not arrival <= best_arrival + max_later_s
            ):
                continue
        keep.append(i)
    return keep


def plan_reliable(
    graph: Graph,
    tt: mc.Timetable,
    origin_code: str,
    destination_code: str,
    depart_s: int,
    deadline_s: int,
    *,
    k: int = DEFAULT_K,
    penalty: float = DEFAULT_PENALTY,
    tz: ZoneInfo | None = None,
    whole_station: bool = True,
    scheduled_times=None,
    min_transfer_s: int = MIN_TRANSFER_S,
    n: int = mc.N_SCENARIOS,
    seed: int = mc.SEED,
    dominance: bool = True,
    ready_s: int | None = None,
    yen: bool = True,
    max_extra_transfers: int | None = MAX_EXTRA_TRANSFERS,
    max_later_s: float | None = MAX_LATER_S,
) -> ReliablePlan:
    """Plan up to k itineraries leaving at depart_s and rank them by Monte Carlo p_on_time.

    ready_s is when the rider is at the origin in the simulation (default depart_s); yen=False
    skips the Yen's fallback (penalty method only). After ranking, drop_clutter removes
    itineraries with too many extra transfers or arriving too late (None turns a rule off).
    Raises NoPathError when no itinerary exists, KeyError for an unknown stop.
    """
    tz = tz or ZoneInfo("America/Vancouver")
    started = time.perf_counter()
    origins, goals = endpoints(graph, origin_code, destination_code, whole_station)
    common = dict(dominance=dominance, min_transfer_s=min_transfer_s)
    if yen:
        found = k_paths(graph, origins, goals, depart_s, k, penalty, **common)
    else:
        paths, searches = k_paths_penalty(graph, origins, goals, depart_s, k, penalty, **common)
        found = KPaths(paths, "penalty", searches, yen_tried=False)
    start = depart_s if ready_s is None else ready_s
    rels = mc.assess(tt, graph, found.paths, start, deadline_s, n, seed, min_transfer_s)
    order = mc.rank(rels)
    transfers = [
        max(0, sum(kind == "ride" for kind, *_ in to_legs(found.paths[i].steps)) - 1) for i in order
    ]
    keep = drop_clutter(
        transfers, [rels[i].arrival_p50 for i in order], max_extra_transfers, max_later_s
    )
    itineraries, ordered, kept_paths = [], [], []
    for i in (order[j] for j in keep):
        steps = found.paths[i].steps
        scheduled = scheduled_times(to_legs(steps)) if scheduled_times else None
        it = itinerary(graph, origin_code, destination_code, depart_s, steps, tz, scheduled)
        itineraries.append(add_reliability(it, rels[i], graph, deadline_s, tz))
        ordered.append(rels[i])
        kept_paths.append(found.paths[i])
    return ReliablePlan(
        itineraries,
        ordered,
        found.method,
        time.perf_counter() - started,
        dropped=len(order) - len(keep),
        paths=kept_paths,
    )


@dataclass
class FirstVehicle:
    """The first vehicle of the best itinerary for a given time at the origin stop."""

    route: str
    stop_name: str
    scheduled_departure: str  # ISO 8601


@dataclass
class SafeDepartureAdvice(SafeDeparture):
    """A SafeDeparture whose departure_s is when to be at the origin stop, plus the first vehicle
    of the best itinerary for that time (its scheduled departure is at least origin_buffer_s
    later)."""

    origin_buffer_s: int = ORIGIN_BUFFER_S
    first_vehicle: FirstVehicle | None = None
    first_vehicles: dict[int, FirstVehicle] = field(default_factory=dict)  # per evaluated time


def _first_vehicle(it: dict) -> FirstVehicle:
    """Return the first ride leg of a contract itinerary as a FirstVehicle."""
    leg = next(leg for leg in it["legs"] if leg["mode"] == "ride")
    return FirstVehicle(leg["route_short_name"], leg["board_stop_name"], leg["scheduled_departure"])


def find_latest_safe_departure(
    graph: Graph,
    tt: mc.Timetable,
    origin_code: str,
    destination_code: str,
    earliest_s: int,
    deadline_s: int,
    confidence: float = DEFAULT_CONFIDENCE,
    origin_buffer_s: int = ORIGIN_BUFFER_S,
    search_k: int = SEARCH_K,
    **kwargs,
) -> SafeDepartureAdvice:
    """Return the latest whole-minute time to be at the origin stop whose best itinerary reaches
    p_on_time >= confidence.

    At a candidate time t the planner looks for first vehicles from t + origin_buffer_s on
    (penalty method only, search_k itineraries) and the Monte Carlo has the rider at the stop
    from t. kwargs go to plan_reliable (its k and yen are replaced).
    """
    if origin_buffer_s < 0:
        raise ValueError(f"origin_buffer_s must be >= 0, got {origin_buffer_s}")
    kwargs = {**kwargs, "k": search_k, "yen": False}
    firsts: dict[int, FirstVehicle] = {}

    def evaluate(at_stop_s: int) -> float:
        try:
            plan = plan_reliable(
                graph,
                tt,
                origin_code,
                destination_code,
                at_stop_s + origin_buffer_s,
                deadline_s,
                ready_s=at_stop_s,
                **kwargs,
            )
        except NoPathError:
            return 0.0
        if plan.itineraries:
            firsts[at_stop_s] = _first_vehicle(plan.itineraries[0])
        return plan.best_p_on_time

    found = search_latest(evaluate, earliest_s, deadline_s - origin_buffer_s, confidence)
    return SafeDepartureAdvice(
        found.departure_s,
        found.p_on_time,
        found.confidence,
        found.evaluations,
        origin_buffer_s=origin_buffer_s,
        first_vehicle=None if found.departure_s is None else firsts.get(found.departure_s),
        first_vehicles=firsts,
    )
