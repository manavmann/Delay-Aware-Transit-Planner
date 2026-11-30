"""Check how diverse the k-itinerary planner's results are on random queries (schedule mode).

Run from the repo root:
    python scripts/check_diversity.py [--date 2026-11-13] [--n 50] [--seed 310] [--k 5]

Picks n random origin-destination pairs among stops served by the target bus routes
(configs/routes.yaml), never two bays of the same hub, each at a random departure time between
06:00 and 21:00 on one weekday service date, and plans them with whole-station matching. Reports:
  - % of queries that returned k distinct itineraries
  - average number of distinct routes used across a query's itineraries
  - how often the penalty method or Yen's produced the result (and how often Yen's was tried)
  - median planning time per query (graph loading excluded)
The seed is fixed, so the same date gives the same queries. Uses no API calls.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from transit.logger.poll import find_repo_root, load_config
from transit.planner.astar import NoPathError
from transit.planner.graph import Graph, load_graph, next_weekday
from transit.planner.kpaths import DEFAULT_K, plan_k

EARLIEST_S = 6 * 3600
LATEST_S = 21 * 3600


@dataclass
class Outcome:
    """One query's result: itineraries found, distinct routes, method and time (None = no path)."""

    n_itineraries: int
    n_routes: int
    method: str | None
    yen_tried: bool
    seconds: float


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --date, --n, --seed and --k."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, help="weekday service date")
    parser.add_argument("--n", type=int, default=50, help="number of queries")
    parser.add_argument("--seed", type=int, default=310, help="random seed")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="itineraries per query")
    args = parser.parse_args(argv)
    if args.date and args.date.weekday() >= 5:
        parser.error(f"{args.date} is not a weekday")
    return args


def target_stops(graph: Graph, route_names: set[str]) -> list[int]:
    """Return stops (with a stop_code) where a target route's trips stop, sorted by index."""
    stops = set()
    for node in range(graph.n_nodes):
        for e in range(graph.ride_start[node], graph.ride_start[node + 1]):
            if graph.trip_routes[graph.ride_trip[e]] in route_names:
                stops.add(graph.node_stop[node])
                stops.add(graph.node_stop[graph.ride_dst[e]])
    return sorted(s for s in stops if graph.stop_codes[s])


def hub(graph: Graph, stop: int) -> str:
    """Return the hub name of a stop (the part of its name before " @ ")."""
    return graph.stop_names[stop].split(" @ ")[0]


def sample_queries(
    graph: Graph, stops: list[int], n: int, rng: random.Random
) -> list[tuple[str, str, int]]:
    """Return n (origin code, destination code, departure seconds) at different hubs."""
    queries = []
    while len(queries) < n:
        a, b = rng.sample(stops, 2)
        if hub(graph, a) == hub(graph, b):
            continue
        depart = rng.randrange(EARLIEST_S, LATEST_S, 60)
        queries.append((graph.stop_codes[a], graph.stop_codes[b], depart))
    return queries


def run_query(graph: Graph, origin: str, destination: str, depart: int, k: int, tz) -> Outcome:
    """Plan one query and summarise it."""
    try:
        result = plan_k(graph, origin, destination, depart, k=k, tz=tz)
    except NoPathError:
        return Outcome(0, 0, None, False, 0.0)
    routes = {
        leg["route_short_name"]
        for it in result.itineraries
        for leg in it["legs"]
        if leg["mode"] == "ride"
    }
    return Outcome(
        len(result.itineraries), len(routes), result.method, result.yen_tried, result.seconds
    )


def summary_lines(outcomes: list[Outcome], k: int) -> list[str]:
    """Return the report lines for a list of query outcomes."""
    found = [o for o in outcomes if o.method is not None]
    n = len(outcomes)
    lines = [f"queries {n}, with an itinerary {len(found)}, no path {n - len(found)}"]
    if not found:
        return lines
    full = sum(o.n_itineraries == k for o in found)
    counts = {c: sum(o.n_itineraries == c for o in found) for c in range(1, k + 1)}
    lines += [
        f"{k} distinct itineraries: {full} of {n} queries = {100 * full / n:.0f}%",
        f"itineraries per query: {counts}",
        f"average distinct routes per query: {statistics.mean(o.n_routes for o in found):.2f}",
        f"method used: penalty {sum(o.method == 'penalty' for o in found)}, "
        f"yen {sum(o.method == 'yen' for o in found)}; "
        f"Yen's tried in {sum(o.yen_tried for o in found)} queries",
        f"median planning time: {statistics.median(o.seconds for o in found):.2f} s "
        f"(max {max(o.seconds for o in found):.2f} s)",
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    """Run the random queries and print the report."""
    args = parse_args(argv)
    root = find_repo_root()
    cfg = load_config(root)
    tz = ZoneInfo(cfg["planner"]["timezone"])
    service_date = args.date or next_weekday(datetime.now(tz).date())
    try:
        graph, _ = load_graph(cfg, root, service_date)
    except FileNotFoundError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    targets = {name for names in cfg["target_routes"].values() for name in names}
    stops = target_stops(graph, targets)
    if len({hub(graph, s) for s in stops}) < 2:
        print("ERROR fewer than two target-route hubs in the graph", file=sys.stderr)
        return 1
    rng = random.Random(args.seed)
    queries = sample_queries(graph, stops, args.n, rng)
    outcomes = [run_query(graph, a, b, t, args.k, tz) for a, b, t in queries]
    print(
        f"diversity check: {service_date} ({service_date:%A}), static GTFS {graph.version}, "
        f"seed {args.seed}, k={args.k}, {len(stops)} target-route stops"
    )
    print("\n".join(summary_lines(outcomes, args.k)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
