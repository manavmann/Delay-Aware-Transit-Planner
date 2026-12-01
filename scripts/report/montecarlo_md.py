"""Readable markdown summary of one plan_trip.py --deadline --json-out result."""

from __future__ import annotations

from datetime import datetime


def _hm(iso: str | None) -> str:
    """HH:MM of an ISO time, or 'never' for None."""
    return "never" if iso is None else datetime.fromisoformat(iso).strftime("%H:%M")


def _routes(it: dict) -> str:
    """Route sequence of an itinerary, e.g. '145 > Expo Line'."""
    return " > ".join(leg["route_short_name"] for leg in it["legs"] if leg["mode"] == "ride")


def _first_ride(it: dict) -> dict:
    """The first vehicle leg (its departure is when the rider actually leaves on a vehicle)."""
    return next(leg for leg in it["legs"] if leg["mode"] == "ride")


def _risks(it: dict) -> str:
    """First-vehicle and transfer miss probabilities as one cell."""
    parts = [f"first {it['p_miss_first_vehicle']:.0%}"]
    parts += [f"{r['from_route']}>{r['to_route']} {r['p_miss']:.0%}" for r in it["transfer_risks"]]
    return ", ".join(parts)


def summary_md(record: dict, title: str) -> str:
    """Return the markdown summary of a Monte Carlo query record."""
    q, safe, rt = record["query"], record["latest_safe_departure"], record["runtime_s"]
    its = record["itineraries"]
    origin = its[0]["origin"]["stop_name"] if its else q["from"]
    dest = its[0]["destination"]["stop_name"] if its else q["to"]
    if safe["departure"] is None:
        best = "n/a" if safe["p_on_time"] is None else f"{safe['p_on_time']:.1%}"
        safe_text = (
            f"**none**: even leaving at {q['depart_after']} the best itinerary is on time only "
            f"{best} of the time"
        )
    else:
        first = safe.get("first_vehicle")
        bus = (
            f" at {first['stop_name']} for the {first['route']} scheduled at "
            f"{first['scheduled_departure']} ({safe['origin_buffer_s']} s buffer)"
            if first
            else ""
        )
        safe_text = (
            f"be at the stop by **{safe['departure']}**{bus}; best itinerary on time "
            f"{safe['p_on_time']:.1%} >= {safe['confidence']:.0%}"
        )
    lines = [
        f"# {title}",
        "",
        f"{origin} to {dest}, {q['service_date']}, leaving after {q['depart_after']}, deadline "
        f"{q['deadline']}. {q['scenarios']:,} Monte Carlo scenarios (seed {q['seed']}), "
        f"{q['cost']} planning, minimum transfer {q['min_transfer_s']} s, static GTFS "
        f"{q['static_gtfs']}.",
        "",
        f"Latest safe departure at {q['confidence']:.0%} confidence: {safe_text}.",
        "",
        *(
            [
                f"{record['dropped_itineraries']} itinerary(ies) left out as clutter (more than "
                f"{q['max_extra_transfers']} transfers above the best one, or arriving over "
                f"{q['max_later_min']:g} min after it).",
                "",
            ]
            if record.get("dropped_itineraries")
            else []
        ),
        "| rank | routes | first vehicle | scheduled arrival | P(on time) | "
        "arrival p05 / p50 / p95 | P(miss) |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, it in enumerate(its, start=1):
        a = it["arrival_quantiles"]
        lines.append(
            f"| {i} | {_routes(it)} | {_hm(_first_ride(it)['scheduled_departure'])} | "
            f"{_hm(it['legs'][-1]['scheduled_arrival'])} | {it['p_on_time']:.1%} | "
            f"{_hm(a['p05'])} / {_hm(a['p50'])} / {_hm(a['p95'])} | {_risks(it)} |"
        )
    evaluated = ", ".join(f"{t} {p:.0%}" for t, p in safe["evaluated"].items())
    lines += [
        "",
        f"Departure times replanned for the latest safe departure (best P(on time)): {evaluated}.",
        "",
        f"Runtime: load {rt['load_s']:.1f} s (graph and delay quantiles for every stop event), "
        f"plan + Monte Carlo {rt['plan_and_monte_carlo_s']:.1f} s, latest safe departure "
        f"{rt['latest_safe_departure_s']:.1f} s.",
        "",
    ]
    return "\n".join(lines)
