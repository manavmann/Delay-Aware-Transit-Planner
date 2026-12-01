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

--deadline HH:MM scores every itinerary by Monte Carlo (src/transit/decision/montecarlo.py, 1,000
scenarios drawn from the quantile model, same model lookup as --cost median): p_on_time, arrival
p05/p50/p95 and the chance of missing each transfer fill the contract fields, and the list is
ranked by p_on_time, then median arrival. Clutter is left out: itineraries with more than
--max-extra-transfers (default 2) transfers above the best one's, or arriving (median) more than
--max-later minutes (default 30) after it; a negative value turns a rule off. It also searches
the latest safe departure: the latest minute after --time to be at the origin stop, at least
--origin-buffer seconds (default 120) before the first vehicle's scheduled departure, at which
the best itinerary still reaches --confidence (default 0.9); the search replans with the penalty
method only, 3 itineraries per replan. The day's stop times and delay quantiles are cached in
<data root>/cache/delay_quantiles/, so later queries on the same date load faster.
--json-out PATH saves the whole result (query, itineraries, latest safe departure, runtimes).

A transfer between two vehicles takes at least --min-transfer seconds (default: planner
min_transfer_s in configs/routes.yaml, 120 s); a walking transfer takes the longer of that and
its walk time.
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
from transit.planner.astar import MIN_TRANSFER_S, NoPathError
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


def format_reliability(itinerary: dict) -> str:
    """Return the Monte Carlo lines of an itinerary (p_on_time, arrival range, transfer risks)."""
    q = itinerary["arrival_quantiles"]

    def hm(iso: str | None) -> str:
        return "never" if iso is None else datetime.fromisoformat(iso).strftime("%H:%M")

    deadline = hm(itinerary["deadline"])
    lines = [
        f"  P(arrive by {deadline}) = {itinerary['p_on_time']:.1%} | arrival p05 {hm(q['p05'])}"
        f", p50 {hm(q['p50'])}, p95 {hm(q['p95'])}"
    ]
    risks = [f"first vehicle missed {itinerary['p_miss_first_vehicle']:.1%}"]
    risks += [
        f"transfer {r['from_route']} -> {r['to_route']} at {r['at_stop_name']} missed "
        f"{r['p_miss']:.1%}"
        for r in itinerary["transfer_risks"]
    ]
    if itinerary["p_never_arrives"]:
        risks.append(f"no later trip to fall back on {itinerary['p_never_arrives']:.1%}")
    return "\n".join(lines + [f"  {r}" for r in risks])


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
    parser.add_argument(
        "--min-transfer",
        type=int,
        default=None,
        help="least seconds between vehicles (default: planner min_transfer_s in the config)",
    )
    parser.add_argument(
        "--deadline", type=parse_clock, default=None, help="arrive by HH:MM (Monte Carlo)"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.9,
        help="p_on_time wanted for the latest safe departure (with --deadline)",
    )
    parser.add_argument(
        "--origin-buffer",
        type=int,
        default=120,
        help="be at the origin stop at least this many seconds before the first vehicle's "
        "scheduled departure (latest safe departure)",
    )
    parser.add_argument(
        "--max-extra-transfers",
        type=int,
        default=2,
        help="leave out itineraries with more transfers than the best one's plus this "
        "(with --deadline; negative: keep all)",
    )
    parser.add_argument(
        "--max-later",
        type=float,
        default=30,
        help="leave out itineraries arriving (median) more than this many minutes after the "
        "best one (with --deadline; negative: keep all)",
    )
    parser.add_argument("--scenarios", type=int, default=1000, help="Monte Carlo scenarios")
    parser.add_argument("--seed", type=int, default=310, help="Monte Carlo seed")
    parser.add_argument("--json-out", type=Path, default=None, help="save the full result here")
    args = parser.parse_args(argv)
    if args.deadline is not None and args.deadline <= args.time:
        parser.error("--deadline must be after --time")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be in (0, 1]")
    if args.scenarios < 1:
        parser.error("--scenarios must be at least 1")
    if args.origin_buffer < 0:
        parser.error("--origin-buffer must be >= 0")
    if args.min_transfer is not None and args.min_transfer < 0:
        parser.error("--min-transfer must be >= 0")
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
    min_transfer = args.min_transfer
    if min_transfer is None:
        min_transfer = int(cfg["planner"].get("min_transfer_s", MIN_TRANSFER_S))
    started = time.perf_counter()
    scheduled_times = None
    timetable = None
    try:
        if args.cost == "median" or args.deadline is not None:
            # Imported here so plain schedule mode never loads the delay-model stack.
            from transit.planner import delays

            model_path = delays.find_model(data_root / "models", args.model)
        if args.cost == "median":
            median = delays.load_median_graph(cfg, root, service_date, model_path)
            graph, cached, scheduled_times = median.graph, False, median.scheduled_times
        else:
            graph, cached = load_graph(cfg, root, service_date)
        if args.deadline is not None:
            from transit.decision import montecarlo

            timetable = montecarlo.load_timetable(
                cfg, root, service_date, model_path, cache_dir=data_root / "cache"
            )
    except FileNotFoundError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    loaded = time.perf_counter()
    if timetable is not None:
        return run_deadline(args, graph, timetable, tz, scheduled_times, min_transfer, started)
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
            min_transfer_s=min_transfer,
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


def run_deadline(args, graph, timetable, tz, scheduled_times, min_transfer, started) -> int:
    """Plan, score by Monte Carlo, find the latest safe departure, print (and save) it all."""
    from transit.decision import reliable

    options = dict(
        k=args.k,
        penalty=args.penalty,
        tz=tz,
        whole_station=not args.exact_stop,
        scheduled_times=scheduled_times,
        min_transfer_s=min_transfer,
        n=args.scenarios,
        seed=args.seed,
        dominance=not args.keep_dominated,
        max_extra_transfers=None if args.max_extra_transfers < 0 else args.max_extra_transfers,
        max_later_s=None if args.max_later < 0 else args.max_later * 60,
    )
    loaded = time.perf_counter()
    try:
        plan = reliable.plan_reliable(
            graph, timetable, args.origin, args.destination, args.time, args.deadline, **options
        )
    except (NoPathError, KeyError) as exc:
        print(exc.args[0] if exc.args else exc, file=sys.stderr)
        return 1
    planned = time.perf_counter()
    safe = reliable.find_latest_safe_departure(
        graph,
        timetable,
        args.origin,
        args.destination,
        args.time,
        args.deadline,
        args.confidence,
        origin_buffer_s=args.origin_buffer,
        **options,
    )
    searched = time.perf_counter()

    def clock(seconds: int | None) -> str | None:
        if seconds is None:
            return None
        return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}"

    def iso_clock(iso: str) -> str:
        return datetime.fromisoformat(iso).strftime("%H:%M")

    print(json.dumps(plan.itineraries, indent=2))
    for n, itinerary in enumerate(plan.itineraries, start=1):
        print(f"\n#{n} " + format_itinerary(itinerary))
        print(format_reliability(itinerary))
    first = safe.first_vehicle
    if safe.departure_s is None:
        best = "n/a" if safe.p_on_time is None else f"{safe.p_on_time:.1%}"
        safe_line = (
            f"latest safe departure: none - even at the stop at {clock(args.time)} the best "
            f"itinerary arrives by {clock(args.deadline)} with only {best} "
            f"(< {args.confidence:.0%})"
        )
    else:
        safe_line = (
            f"latest safe departure: be at {first.stop_name} by {clock(safe.departure_s)} for "
            f"the {first.route} scheduled at {iso_clock(first.scheduled_departure)} (best "
            f"itinerary P(on time) {safe.p_on_time:.1%} >= {args.confidence:.0%}; origin buffer "
            f"{safe.origin_buffer_s} s; {len(safe.evaluations)} times replanned)"
        )
    if plan.dropped:
        safe_line = (
            f"{plan.dropped} itinerary(ies) left out as clutter (more than "
            f"{args.max_extra_transfers} extra transfers or arriving over {args.max_later:g} "
            f"min after the best)\n" + safe_line
        )
    runtime = {
        "load_s": round(loaded - started, 2),
        "plan_and_monte_carlo_s": round(planned - loaded, 2),
        "latest_safe_departure_s": round(searched - planned, 2),
    }
    print(f"\n{safe_line}")
    print(
        f"{len(plan.itineraries)} itinerary(ies), cost {args.cost}, method {plan.method}, "
        f"{args.scenarios} scenarios (seed {args.seed}), min transfer {min_transfer} s; "
        f"load {runtime['load_s']:.2f} s, plan + Monte Carlo "
        f"{runtime['plan_and_monte_carlo_s']:.2f} s, "
        f"latest safe departure {runtime['latest_safe_departure_s']:.2f} s "
        f"(static GTFS {graph.version})"
    )
    if args.json_out is not None:
        record = {
            "query": {
                "from": args.origin,
                "to": args.destination,
                "service_date": graph.service_date.isoformat(),
                "depart_after": clock(args.time),
                "deadline": clock(args.deadline),
                "confidence": args.confidence,
                "cost": args.cost,
                "scenarios": args.scenarios,
                "seed": args.seed,
                "min_transfer_s": min_transfer,
                "origin_buffer_s": args.origin_buffer,
                "max_extra_transfers": args.max_extra_transfers,
                "max_later_min": args.max_later,
                "static_gtfs": graph.version,
            },
            "itineraries": plan.itineraries,
            "dropped_itineraries": plan.dropped,
            "latest_safe_departure": {
                "departure": clock(safe.departure_s),
                "be_at_stop_by": clock(safe.departure_s),
                "first_vehicle": (
                    None
                    if first is None
                    else {
                        "route": first.route,
                        "stop_name": first.stop_name,
                        "scheduled_departure": iso_clock(first.scheduled_departure),
                    }
                ),
                "origin_buffer_s": safe.origin_buffer_s,
                "p_on_time": safe.p_on_time,
                "confidence": safe.confidence,
                "evaluated": {clock(t): round(p, 4) for t, p in sorted(safe.evaluations.items())},
            },
            "runtime_s": runtime,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
