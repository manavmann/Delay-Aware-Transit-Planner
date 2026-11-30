"""Plan up to k distinct itineraries between two stops and print them.

Run from the repo root:
    python scripts/plan_trip.py --from 51861 --to 52692 --date 2026-11-13 --time 08:00
    python scripts/plan_trip.py --from 51861 --to 52692 --k 3 --cost median

Stops are given by stop_code (the 5-digit number on the stop sign). By default every bay and
platform of the origin and destination hubs counts (same name before " @ "); --exact-stop turns
that off. Uses the newest static GTFS saved in data/static/ on or before the date. No API calls.
--data-root DIR reads DIR/static (and DIR/models for --cost median) instead of the repo's data/
folder, e.g. the copy made by scripts/pull_data.ps1. The graph cache stays in the repo.

Prints a JSON list of planner-contract itineraries (docs/contracts.md), sorted by arrival, then a
short summary of each and which search method produced them (penalty or Yen's). An itinerary
that arrives at the same time as another but with more transfers or more walking (and no less
of either) is left out; --keep-dominated keeps it.

--cost schedule (default) plans on scheduled times. --cost median shifts every bus arrival and
departure by the delay model's predicted median (q50) and plans on those expected times; the
legs then also carry expected_departure and expected_arrival. It needs a trained quantile model:
--model PATH, or the newest <data root>/models/quantile_*.json. Without one it stops with an error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from transit.logger.poll import find_repo_root, load_config
from transit.planner.astar import NoPathError
from transit.planner.graph import load_graph, next_weekday
from transit.planner.kpaths import DEFAULT_K, DEFAULT_PENALTY, plan_k


def parse_clock(text: str) -> int:
    """Convert HH:MM or HH:MM:SS (hours may be 24 or more) to seconds after midnight."""
    parts = [int(p) for p in text.split(":")]
    if len(parts) not in (2, 3) or any(p < 0 for p in parts) or any(p > 59 for p in parts[1:]):
        raise argparse.ArgumentTypeError(f"time must be HH:MM or HH:MM:SS, got {text!r}")
    hours, minutes, seconds = (parts + [0])[:3]
    return hours * 3600 + minutes * 60 + seconds


def format_itinerary(itinerary: dict) -> str:
    """Return a short human-readable summary of a planner-contract itinerary."""
    service_date = date.fromisoformat(itinerary["service_date"])

    def clock(iso: str) -> str:
        """Show HH:MM, flagging times that fall on the next calendar day."""
        moment = datetime.fromisoformat(iso)
        days = (moment.date() - service_date).days
        return f"{moment:%H:%M}" + (f" (+{days}d)" if days else "")

    lines = [
        f"{itinerary['origin']['stop_name']} -> {itinerary['destination']['stop_name']}, "
        f"{service_date:%a %Y-%m-%d}, leaving after {clock(itinerary['requested_departure'])}"
    ]
    for leg in itinerary["legs"]:
        what = leg["route_short_name"] if leg["mode"] == "ride" else "walk"
        expected = leg.get("expected_arrival")
        lines.append(
            f"  {clock(leg['scheduled_departure']):>13}  {what:<15} {leg['board_stop_name']}"
            f"  ->  {clock(leg['scheduled_arrival'])}  {leg['alight_stop_name']}"
            + (f"  (expected {clock(expected)})" if expected else "")
        )
    last = itinerary["legs"][-1]
    arrival = last.get("expected_arrival") or last["scheduled_arrival"]
    label = "expected arrival" if last.get("expected_arrival") else "arrive"
    lines.append(
        f"{label} {clock(arrival)} | {itinerary['total_travel_time_s'] / 60:.0f} min | "
        f"{itinerary['n_transfers']} transfer(s)"
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(description="Plan up to k itineraries between two stops.")
    parser.add_argument("--from", dest="origin", required=True, help="origin stop_code")
    parser.add_argument("--to", dest="destination", required=True, help="destination stop_code")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="service date (default: next weekday)"
    )
    parser.add_argument("--time", type=parse_clock, default="08:00", help="earliest departure")
    parser.add_argument("--exact-stop", action="store_true", help="use only the given stops")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="itineraries to return")
    parser.add_argument(
        "--cost",
        choices=["schedule", "median"],
        default="schedule",
        help="plan on scheduled times, or on times shifted by the predicted median delay",
    )
    parser.add_argument(
        "--penalty", type=float, default=DEFAULT_PENALTY, help="ride-cost factor per reuse (>= 1)"
    )
    parser.add_argument(
        "--model", type=Path, default=None, help="quantile model JSON for --cost median"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="folder holding static/ (and models/); default: the repo's data/ folder",
    )
    parser.add_argument(
        "--keep-dominated",
        action="store_true",
        help="also keep itineraries another one, arriving at the same time, beats on transfers "
        "and walking",
    )
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be at least 1")
    if args.penalty < 1:
        parser.error("--penalty must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, load the graph and print the itineraries as JSON plus a summary."""
    args = parse_args(argv)
    root = find_repo_root()
    cfg = load_config(root)
    data_root = args.data_root or root / "data"
    if args.data_root is not None:
        cfg["paths"]["static_dir"] = str(Path(args.data_root).resolve() / "static")
    tz = ZoneInfo(cfg["planner"]["timezone"])
    service_date = args.date or next_weekday(datetime.now(tz).date())
    started = time.perf_counter()
    scheduled_times = None
    try:
        if args.cost == "median":
            # Imported here so schedule mode never loads the delay-model stack.
            from transit.planner import delays

            model_path = delays.find_model(data_root / "models", args.model)
            median = delays.load_median_graph(cfg, root, service_date, model_path)
            graph, cached, scheduled_times = median.graph, False, median.scheduled_times
        else:
            graph, cached = load_graph(cfg, root, service_date)
    except FileNotFoundError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    loaded = time.perf_counter()
    try:
        result = plan_k(
            graph,
            args.origin,
            args.destination,
            args.time,
            k=args.k,
            penalty=args.penalty,
            tz=tz,
            whole_station=not args.exact_stop,
            scheduled_times=scheduled_times,
            dominance=not args.keep_dominated,
        )
    except (NoPathError, KeyError) as exc:
        print(exc.args[0] if exc.args else exc, file=sys.stderr)
        return 1
    print(json.dumps(result.itineraries, indent=2))
    for n, itinerary in enumerate(result.itineraries, start=1):
        print(f"\n#{n} " + format_itinerary(itinerary))
    yen_note = " (Yen's tried)" if result.yen_tried and result.method == "penalty" else ""
    print(
        f"\n{len(result.itineraries)} itinerary(ies), cost {args.cost}, method {result.method}"
        f"{yen_note}, {result.searches} penalty searches, {result.seconds:.2f} s; graph "
        f"{'loaded from cache' if cached else 'built'} in {loaded - started:.2f} s "
        f"(static GTFS {graph.version})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
