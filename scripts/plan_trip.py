"""Plan a schedule-only trip between two stops and print the itinerary.

Run from the repo root:
    python scripts/plan_trip.py --from 51861 --to 52692 --date 2026-11-13 --time 08:00

Stops are given by stop_code (the 5-digit number on the stop sign). By default every bay and
platform of the origin and destination hubs counts (same name before " @ "); --exact-stop turns
that off. Uses the newest static GTFS saved in data/static/ on or before the date. No API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

from transit.logger.poll import find_repo_root, load_config
from transit.planner.astar import NoPathError, plan
from transit.planner.graph import load_graph, next_weekday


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
        lines.append(
            f"  {clock(leg['scheduled_departure']):>13}  {what:<15} {leg['board_stop_name']}"
            f"  ->  {clock(leg['scheduled_arrival'])}  {leg['alight_stop_name']}"
        )
    arrival = itinerary["legs"][-1]["scheduled_arrival"]
    lines.append(
        f"arrive {clock(arrival)} | {itinerary['total_travel_time_s'] / 60:.0f} min | "
        f"{itinerary['n_transfers']} transfer(s)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, load the graph and print the itinerary as JSON plus a summary."""
    parser = argparse.ArgumentParser(description="Plan a schedule-only trip between two stops.")
    parser.add_argument("--from", dest="origin", required=True, help="origin stop_code")
    parser.add_argument("--to", dest="destination", required=True, help="destination stop_code")
    parser.add_argument(
        "--date", type=date.fromisoformat, help="service date (default: next weekday)"
    )
    parser.add_argument("--time", type=parse_clock, default="08:00", help="earliest departure")
    parser.add_argument("--exact-stop", action="store_true", help="use only the given stops")
    args = parser.parse_args(argv)

    root = find_repo_root()
    cfg = load_config(root)
    tz = ZoneInfo(cfg["planner"]["timezone"])
    service_date = args.date or next_weekday(datetime.now(tz).date())
    started = time.perf_counter()
    graph, cached = load_graph(cfg, root, service_date)
    loaded = time.perf_counter()
    try:
        itinerary = plan(
            graph, args.origin, args.destination, args.time, tz, whole_station=not args.exact_stop
        )
    except (NoPathError, KeyError) as exc:
        print(exc.args[0] if exc.args else exc, file=sys.stderr)
        return 1
    searched = time.perf_counter()
    print(json.dumps(itinerary, indent=2))
    print()
    print(format_itinerary(itinerary))
    print(
        f"graph {'loaded from cache' if cached else 'built'} in {loaded - started:.2f} s "
        f"(static GTFS {graph.version}); A* search {searched - loaded:.3f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
