"""Latest safe departure: the latest time one can leave and still arrive on time with confidence.

For a candidate time t (whole minutes), evaluate(t) replans the itineraries for t and returns the
best p_on_time among them (Monte Carlo, montecarlo.py). The latest safe departure is the latest t
in [earliest, latest] with best p_on_time >= confidence. reliable.find_latest_safe_departure uses
t as the time to be at the origin stop, with latest = deadline minus the origin buffer.

Leaving later can only remove options, so best p_on_time is treated as non-increasing in t and
the search bisects over minutes: about log2(window in minutes) evaluations instead of one per
minute. Because the Monte Carlo is seeded per trip, evaluate is deterministic, so the search is
reproducible. Every evaluated time is kept, so a non-monotone stretch (e.g. a later departure
that catches a better connection) can be seen in the result.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

MINUTE = 60
DEFAULT_CONFIDENCE = 0.90


@dataclass
class SafeDeparture:
    """Result of the search. departure_s is None when even the earliest time is not safe."""

    departure_s: int | None
    p_on_time: float | None  # best p_on_time at departure_s
    confidence: float
    evaluations: dict[int, float] = field(default_factory=dict)  # departure_s -> best p_on_time


def latest_safe_departure(
    evaluate: Callable[[int], float],
    earliest_s: int,
    deadline_s: int,
    confidence: float = DEFAULT_CONFIDENCE,
) -> SafeDeparture:
    """Return the latest whole-minute departure in [earliest_s, deadline_s] (earliest_s rounded
    up to a minute) whose best p_on_time is at least confidence, by bisection."""
    if not 0 < confidence <= 1:
        raise ValueError(f"confidence must be in (0, 1], got {confidence}")
    seen: dict[int, float] = {}

    def p(minute: int) -> float:
        t = minute * MINUTE
        if t not in seen:
            seen[t] = float(evaluate(t))
        return seen[t]

    lo = -(-earliest_s // MINUTE)  # first whole minute at or after earliest_s
    hi = deadline_s // MINUTE
    if hi < lo or p(lo) < confidence:
        return SafeDeparture(None, seen.get(lo * MINUTE), confidence, seen)
    if p(hi) >= confidence:
        return SafeDeparture(hi * MINUTE, seen[hi * MINUTE], confidence, seen)
    # Invariant: p(lo) >= confidence > p(hi).
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if p(mid) >= confidence:
            lo = mid
        else:
            hi = mid
    return SafeDeparture(lo * MINUTE, seen[lo * MINUTE], confidence, seen)
