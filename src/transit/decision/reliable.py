"""Plan k itineraries, score each by Monte Carlo against a deadline, and rank them.

plan_reliable fills the planner contract's p_on_time and arrival_quantiles (docs/contracts.md)
plus deadline, p_miss_first_vehicle, transfer_risks and p_never_arrives, and orders the list by
p_on_time, then median arrival. find_latest_safe_departure replans at each candidate departure
time (safe_departure.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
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
from transit.planner.kpaths import DEFAULT_K, DEFAULT_PENALTY, k_paths


@dataclass
class ReliablePlan:
    """Ranked contract itineraries with Monte Carlo fields filled, and how they were found."""

    itineraries: list[dict]
    reliabilities: list[mc.Reliability]  # same order as itineraries
    method: str
    seconds: float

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
) -> ReliablePlan:
    """Plan up to k itineraries leaving at depart_s and rank them by Monte Carlo p_on_time.

    Raises NoPathError when no itinerary exists, KeyError for an unknown stop.
    """
    tz = tz or ZoneInfo("America/Vancouver")
    started = time.perf_counter()
    origins, goals = endpoints(graph, origin_code, destination_code, whole_station)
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
    rels = mc.assess(tt, graph, found.paths, depart_s, deadline_s, n, seed, min_transfer_s)
    itineraries, ordered = [], []
    for i in mc.rank(rels):
        steps = found.paths[i].steps
        scheduled = scheduled_times(to_legs(steps)) if scheduled_times else None
        it = itinerary(graph, origin_code, destination_code, depart_s, steps, tz, scheduled)
        itineraries.append(add_reliability(it, rels[i], graph, deadline_s, tz))
        ordered.append(rels[i])
    return ReliablePlan(itineraries, ordered, found.method, time.perf_counter() - started)


def find_latest_safe_departure(
    graph: Graph,
    tt: mc.Timetable,
    origin_code: str,
    destination_code: str,
    earliest_s: int,
    deadline_s: int,
    confidence: float = DEFAULT_CONFIDENCE,
    **kwargs,
) -> SafeDeparture:
    """Return the latest whole-minute departure whose best itinerary reaches p_on_time >=
    confidence, replanning at each candidate time (kwargs go to plan_reliable)."""

    def evaluate(depart_s: int) -> float:
        try:
            return plan_reliable(
                graph, tt, origin_code, destination_code, depart_s, deadline_s, **kwargs
            ).best_p_on_time
        except NoPathError:
            return 0.0

    return search_latest(evaluate, earliest_s, deadline_s, confidence)
