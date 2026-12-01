"""Replay planned itineraries against what the buses actually did (the evaluation harness).

Requests (make_requests): seeded random trips on the chosen weekdays. Origin and destination are
stops of the target bus routes at different hubs (the part of the stop name before " @ "), the
departure is a whole minute from 06:00 to 21:00, and the deadline is the departure plus the
fastest scheduled travel time (A* on the schedule) plus a random whole-minute slack of 5 to 30
minutes. Draws with no scheduled itinerary, or one longer than MAX_TRAVEL_S, are redrawn.

Three planners each pick one itinerary per request (evaluate_request):
- schedule:   earliest scheduled arrival (A* on the schedule graph);
- mean_delay: earliest expected arrival (A* on the graph shifted by the predicted median delay);
- risk_aware: highest Monte Carlo p_on_time against the deadline, then earliest median arrival
  (reliable.plan_reliable, k itineraries).

Replay (replay): the chosen itinerary is ridden on the observed arrival labels of that day
(data/labels/<service_date>.parquet). Rules:
- A bus's time at a stop is its observed arrival there; the observed arrival is also used as its
  departure time (the labels have no separate departure).
- At a trip's first scheduled stop there is never a label (trip_origin rows are dropped because
  the feed only repeats the schedule there). Buses hold at the terminus, so the scheduled
  departure is used there; replays that rely on this are counted (first_stop_departures).
- SkyTrain legs use scheduled times; walks take their walk time.
- The rider is at the origin at the requested departure. To board a leg they must be at the stop
  by the vehicle's departure: after a vehicle, its observed arrival plus the minimum transfer
  time (or plus max(walk, minimum transfer time) after a walk).
- If the planned vehicle has already left, the rider takes the next trip of the same route from
  that stop (to the same alighting stop) that actually ran, i.e. has at least one label that day
  (up to MAX_REPLAY_FALLBACK later trips). That counts as a missed connection. With none left,
  the rider never arrives (late).
- If a needed bus stop has no label (the planned trip, or a fallback trip that ran, at the
  boarding or alighting stop), or the planned trip has no label at all that day (a cancellation
  cannot be told from a logging gap), the request is unreplayable for that planner; the reason is
  kept and counted.
- A trip's last stop is never labelled in the current labels (the label rebuild resolves no stop
  event there), and hubs are often termini. Optionally (impute_last_stop) the arrival at a
  trip's last stop is estimated as the latest observed arrival within the trip's last
  IMPUTE_WINDOW stops plus the scheduled running time from there (conservative: schedules pad
  the run into the terminus). Imputed stops are counted (imputed_last_stops). Off by default.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from transit.decision import montecarlo as mc
from transit.decision import reliable
from transit.planner.astar import NoPathError, endpoints, find_path, local_time, to_legs
from transit.planner.delays import MedianGraph
from transit.planner.graph import Graph

PLANNERS = ("schedule", "mean_delay", "risk_aware")
DEPART_RANGE_S = (6 * 3600, 21 * 3600)
SLACK_RANGE_MIN = (5, 30)
MAX_TRAVEL_S = 3 * 3600
MAX_REPLAY_FALLBACK = 20
MAX_DRAWS_PER_REQUEST = 200
IMPUTE_WINDOW = 5  # stops before a trip's last stop searched for an observed arrival


# --- observed times -------------------------------------------------------------------------


def observed_seconds(labels: pd.DataFrame, service_date: date, tz: ZoneInfo) -> pd.DataFrame:
    """Return trip_id, stop_sequence and observed_s (observed arrival in seconds after the
    service day's reference time, the planner's clock) for each label row."""
    ref = pd.Timestamp(local_time(service_date, 0, tz))
    seconds = (pd.to_datetime(labels["observed_arrival_utc"], utc=True) - ref).dt.total_seconds()
    out = pd.DataFrame(
        {
            "trip_id": labels["trip_id"].astype(str).to_numpy(),
            "stop_sequence": labels["stop_sequence"].astype(np.int64).to_numpy(),
            "observed_s": seconds.to_numpy(np.float64),
        }
    )
    return out.drop_duplicates(["trip_id", "stop_sequence"], keep="last")


@dataclass
class ReplayTimetable:
    """The day's scheduled trips (mc.Timetable) and each bus trip's observed time per stop
    position (NaN where there is no label)."""

    tt: mc.Timetable
    observed: dict[str, np.ndarray]
    impute_last_stop: bool = False

    def ran(self, trip_id: str) -> bool:
        """True for a rail trip, or a bus trip with at least one label that day."""
        trip = self.tt.trips[trip_id]
        return not trip.is_bus or bool(np.isfinite(self.observed[trip_id]).any())


def build_replay_timetable(
    st: pd.DataFrame, observed: pd.DataFrame, impute_last_stop: bool = False
) -> ReplayTimetable:
    """Build a ReplayTimetable from planner_stop_times rows (sorted by trip and stop_sequence)
    and observed_seconds rows; impute_last_stop turns on the last-stop estimate."""
    tt = mc.build_timetable(st, np.zeros((len(st), len(mc.LEVELS))))
    merged = st[["trip_id", "stop_sequence"]].merge(
        observed, on=["trip_id", "stop_sequence"], how="left"
    )
    values = merged["observed_s"].to_numpy(np.float64)
    ids = st["trip_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]]) if len(ids) else np.array([], int)
    ends = np.r_[starts[1:], len(ids)]
    obs = {str(ids[a]): values[a:b] for a, b in zip(starts, ends, strict=True)}
    return ReplayTimetable(tt, obs, impute_last_stop)


# --- replay ---------------------------------------------------------------------------------


class Unreplayable(Exception):
    """A stop event the replay needs has no observed label."""


@dataclass
class Replay:
    """Outcome of riding one itinerary on observed times."""

    replayable: bool
    reason: str | None
    arrival_s: float  # inf = never arrived; nan = unreplayable
    missed: list[bool]  # per ride leg: the planned vehicle was missed
    first_stop_departures: int  # boardings timed by the schedule at a trip's first stop
    imputed_last_stops: int = 0  # alightings at a trip's last stop with an imputed arrival


def impute_last(trip: mc.TripTimes, obs: np.ndarray) -> float:
    """Return the estimated arrival at the trip's last stop: the latest observed arrival within
    the last IMPUTE_WINDOW stops before it plus the scheduled running time from there (NaN if
    none is observed)."""
    last = len(obs) - 1
    for p in range(last - 1, max(last - 1 - IMPUTE_WINDOW, -1), -1):
        if np.isfinite(obs[p]):
            return float(obs[p] + trip.arrival_s[last] - trip.arrival_s[p])
    return float("nan")


def leg_times(rt: ReplayTimetable, trip_id: str, a: int, b: int) -> tuple[float, float, bool, bool]:
    """Return (departure at position a, arrival at position b, used the first-stop schedule,
    imputed the last-stop arrival).

    Raises Unreplayable when a needed bus label is missing.
    """
    trip = rt.tt.trips[trip_id]
    if not trip.is_bus:
        return float(trip.departure_s[a]), float(trip.arrival_s[b]), False, False
    obs = rt.observed[trip_id]
    first = a == 0
    dep = float(trip.departure_s[a]) if first else float(obs[a])
    arr = float(obs[b])
    imputed = False
    if not np.isfinite(arr) and rt.impute_last_stop and b == len(obs) - 1:
        arr, imputed = impute_last(trip, obs), True
    for value, pos in ((dep, a), (arr, b)):
        if not np.isfinite(value):
            raise Unreplayable(f"no label for trip {trip_id} at stop {trip.stop_ids[pos]}")
    return dep, max(arr, dep), first, imputed


def replay_candidates(rt: ReplayTimetable, leg: mc.Leg) -> Iterator[tuple[str, int, int]]:
    """Yield (trip_id, board pos, alight pos): the planned trip, then up to MAX_REPLAY_FALLBACK
    later trips of the same route from the same stop to the alighting stop that actually ran."""
    planned = rt.tt.trips[leg.trip_id]
    pos = mc.leg_positions(planned, leg.from_stop, leg.to_stop, leg.planned_departure_s)
    if pos is None:
        raise ValueError(f"trip {leg.trip_id} does not go from {leg.from_stop} to {leg.to_stop}")
    yield (leg.trip_id, *pos)
    planned_dep = int(planned.departure_s[pos[0]])
    tried = 0
    for dep, trip_id, a in rt.tt.departures.get((planned.route_id, leg.from_stop), []):
        if tried >= MAX_REPLAY_FALLBACK:
            return
        if dep <= planned_dep or trip_id == leg.trip_id or not rt.ran(trip_id):
            continue
        later = mc.leg_positions(rt.tt.trips[trip_id], leg.from_stop, leg.to_stop, dep)
        if later is not None and later[0] == a:
            tried += 1
            yield (trip_id, *later)


def replay(rt: ReplayTimetable, legs: list[mc.Leg], depart_s: int, min_transfer_s: int) -> Replay:
    """Ride the legs on observed times, the rider leaving the origin at depart_s."""
    t = float(depart_s)
    after_vehicle = False
    missed: list[bool] = []
    first_stop = imputed = 0
    try:
        for i, leg in enumerate(legs):
            if leg.kind == "walk":
                to_vehicle = i + 1 < len(legs) and legs[i + 1].kind == "ride"
                if after_vehicle and to_vehicle:
                    t += max(leg.walk_s, min_transfer_s)
                    after_vehicle = False
                else:
                    t += leg.walk_s
                continue
            if not rt.ran(leg.trip_id):
                raise Unreplayable(f"planned trip {leg.trip_id} has no labels that day")
            ready = t + min_transfer_s if after_vehicle else t
            boarded = None
            for k, (trip_id, a, b) in enumerate(replay_candidates(rt, leg)):
                dep, arr, used_schedule, was_imputed = leg_times(rt, trip_id, a, b)
                if dep >= ready:
                    boarded = (k, arr, used_schedule, was_imputed)
                    break
            if boarded is None:
                missed.append(True)
                return Replay(True, None, float("inf"), missed, first_stop, imputed)
            k, t, used_schedule, was_imputed = boarded
            first_stop += used_schedule
            imputed += was_imputed
            missed.append(k > 0)
            after_vehicle = True
    except Unreplayable as exc:
        return Replay(False, str(exc), float("nan"), missed, first_stop, imputed)
    return Replay(True, None, t, missed, first_stop, imputed)


# --- requests -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Request:
    """One evaluation request: stop codes, departure and deadline (service-day seconds)."""

    request_id: int
    service_date: date
    origin: str
    destination: str
    depart_s: int
    deadline_s: int
    fastest_s: int  # fastest scheduled travel time from depart_s (includes the first wait)


def hub(stop_name: str) -> str:
    """Return the hub of a stop: its name before " @ " (all bays of an exchange share it)."""
    return stop_name.split(" @ ")[0]


def bus_stops(graph: Graph, rail_routes: set[str]) -> list[int]:
    """Return the stops (indices) where a target bus route stops, that have a stop_code."""
    counts = np.diff(np.asarray(graph.ride_start))
    src = np.repeat(np.arange(graph.n_nodes), counts)
    is_bus = np.array([graph.trip_routes[t] not in rail_routes for t in graph.ride_trip], bool)
    node_stop = np.asarray(graph.node_stop)
    stops = set(node_stop[src[is_bus]].tolist()) | set(
        node_stop[np.asarray(graph.ride_dst)[is_bus]].tolist()
    )
    return sorted(s for s in stops if graph.stop_codes[s])


def make_requests(
    graphs: dict[date, Graph],
    n: int,
    seed: int,
    rail_routes: set[str],
    min_transfer_s: int = mc.MIN_TRANSFER_S,
) -> tuple[list[Request], dict[str, int]]:
    """Return n seeded requests spread over the graphs' dates (weekdays only), and counts of
    redrawn candidates by reason."""
    days = sorted(d for d in graphs if d.weekday() < 5)
    if not days:
        raise ValueError("no weekday among the evaluation days")
    rng = np.random.default_rng(seed)
    pools = {d: bus_stops(graphs[d], rail_routes) for d in days}
    redrawn = {"same_hub": 0, "no_itinerary": 0, "too_long": 0}
    requests: list[Request] = []
    while len(requests) < n:
        for _ in range(MAX_DRAWS_PER_REQUEST):
            day = days[int(rng.integers(len(days)))]
            g, pool = graphs[day], pools[day]
            o, d = (pool[int(i)] for i in rng.integers(len(pool), size=2))
            depart = int(rng.integers(DEPART_RANGE_S[0] // 60, DEPART_RANGE_S[1] // 60 + 1)) * 60
            slack = int(rng.integers(SLACK_RANGE_MIN[0], SLACK_RANGE_MIN[1] + 1)) * 60
            if hub(g.stop_names[o]) == hub(g.stop_names[d]):
                redrawn["same_hub"] += 1
                continue
            origins, goals = endpoints(g, g.stop_codes[o], g.stop_codes[d], True)
            try:
                path = find_path(g, origins, goals, depart, min_transfer_s=min_transfer_s)
            except NoPathError:
                redrawn["no_itinerary"] += 1
                continue
            fastest = path.arrival - depart
            if fastest > MAX_TRAVEL_S:
                redrawn["too_long"] += 1
                continue
            requests.append(
                Request(
                    len(requests),
                    day,
                    g.stop_codes[o],
                    g.stop_codes[d],
                    depart,
                    depart + fastest + slack,
                    fastest,
                )
            )
            break
        else:
            raise RuntimeError(f"no usable request after {MAX_DRAWS_PER_REQUEST} draws")
    return requests, redrawn


# --- planners and one request ---------------------------------------------------------------


@dataclass
class DayContext:
    """Everything the planners and the replay need for one service date."""

    graph: Graph
    median: MedianGraph
    timetable: mc.Timetable
    replay: ReplayTimetable


@dataclass(frozen=True)
class Settings:
    """Planner settings shared by every request."""

    k: int = 5
    scenarios: int = 500
    seed: int = mc.SEED
    min_transfer_s: int = mc.MIN_TRANSFER_S
    timezone: str = "America/Vancouver"


def _routes(graph: Graph, path) -> str:
    """Return the route sequence of a path, e.g. '145 > Expo Line'."""
    return " > ".join(graph.trip_routes[leg[1]] for leg in to_legs(path.steps) if leg[0] == "ride")


def choose(ctx: DayContext, req: Request, planner: str, s: Settings) -> dict:
    """Run one planner; return its chosen path's graph, path, planned arrival and p_on_time."""
    if planner in ("schedule", "mean_delay"):
        g = ctx.graph if planner == "schedule" else ctx.median.graph
        origins, goals = endpoints(g, req.origin, req.destination, True)
        path = find_path(g, origins, goals, req.depart_s, min_transfer_s=s.min_transfer_s)
        return {"graph": g, "path": path, "planned_arrival_s": path.arrival, "p_on_time": None}
    plan = reliable.plan_reliable(
        ctx.graph,
        ctx.timetable,
        req.origin,
        req.destination,
        req.depart_s,
        req.deadline_s,
        k=s.k,
        tz=ZoneInfo(s.timezone),
        min_transfer_s=s.min_transfer_s,
        n=s.scenarios,
        seed=s.seed,
    )
    best = plan.reliabilities[0]
    return {
        "graph": ctx.graph,
        "path": plan.paths[0],
        "planned_arrival_s": best.arrival_p50,
        "p_on_time": best.p_on_time,
    }


def evaluate_request(ctx: DayContext, req: Request, s: Settings) -> list[dict]:
    """Return one row per planner: the chosen itinerary and how its replay went."""
    rows = []
    for planner in PLANNERS:
        row = {
            "request_id": req.request_id,
            "service_date": req.service_date.isoformat(),
            "origin": req.origin,
            "destination": req.destination,
            "depart_s": req.depart_s,
            "deadline_s": req.deadline_s,
            "fastest_s": req.fastest_s,
            "planner": planner,
        }
        started = time.perf_counter()
        try:
            chosen = choose(ctx, req, planner, s)
        except (NoPathError, KeyError) as exc:
            reason = exc.args[0] if exc.args else type(exc).__name__
            rows.append(
                {**row, "found": False, "replayable": False, "reason": f"no itinerary: {reason}"}
            )
            continue
        except ValueError as exc:  # e.g. a leg its trip does not serve; counted, never hidden
            rows.append(
                {**row, "found": False, "replayable": False, "reason": f"planner error: {exc}"}
            )
            continue
        plan_s = time.perf_counter() - started
        g, path = chosen["graph"], chosen["path"]
        legs = mc.legs_from_path(g, path)
        result = replay(ctx.replay, legs, req.depart_s, s.min_transfer_s)
        arrival = result.arrival_s
        arrived = result.replayable and np.isfinite(arrival)
        rides = sum(leg.kind == "ride" for leg in legs)
        rows.append(
            {
                **row,
                "found": True,
                "replayable": result.replayable,
                "reason": result.reason,
                "routes": _routes(g, path),
                "n_transfers": max(rides - 1, 0),
                "planned_arrival_s": chosen["planned_arrival_s"],
                "p_on_time": chosen["p_on_time"],
                "arrival_s": arrival,
                "never_arrived": bool(result.replayable and not np.isfinite(arrival)),
                "on_time": bool(result.replayable and arrival <= req.deadline_s),
                "slack_s": req.deadline_s - arrival if arrived else np.nan,
                "travel_s": arrival - req.depart_s if arrived else np.nan,
                "missed_first": bool(result.missed[0]) if result.missed else False,
                "missed_transfers": int(sum(result.missed[1:])),
                "first_stop_departures": result.first_stop_departures,
                "imputed_last_stops": result.imputed_last_stops,
                "plan_s": plan_s,
            }
        )
    return rows


# --- loading and running --------------------------------------------------------------------


def load_day_context(
    cfg: dict,
    root: Path,
    data_root: Path,
    day: date,
    model_path: Path,
    impute_last_stop: bool = False,
) -> DayContext:
    """Load the schedule graph, the median graph, the Monte Carlo timetable and the observed
    labels of one service date (static GTFS in effect that day)."""
    from transit.gtfs.static import latest_version
    from transit.planner import delays
    from transit.planner.graph import load_feed, load_graph, planner_route_ids

    tz = ZoneInfo(cfg["planner"]["timezone"])
    graph, _ = load_graph(cfg, root, day)
    median = delays.load_median_graph(cfg, root, day, model_path)
    timetable = mc.load_timetable(cfg, root, day, model_path, cache_dir=Path(data_root) / "cache")
    zip_path = latest_version(Path(root) / cfg["paths"]["static_dir"], day)
    feed = load_feed(zip_path)
    targets = sorted(name for names in cfg["target_routes"].values() for name in names)
    bus, rail = planner_route_ids(feed, targets, cfg["planner"]["rail_routes"])
    st = delays.planner_stop_times(feed, day, bus, rail)
    labels = pd.read_parquet(
        Path(data_root) / "labels" / f"{day}.parquet",
        columns=["trip_id", "stop_sequence", "observed_arrival_utc"],
    )
    rt = build_replay_timetable(st, observed_seconds(labels, day, tz), impute_last_stop)
    return DayContext(graph, median, timetable, rt)


_CONTEXTS: dict[date, DayContext] = {}
_SETTINGS: list[Settings] = []


def init_worker(contexts: dict[date, DayContext], settings: Settings) -> None:
    """Keep the day contexts and settings in this process (pool initializer)."""
    _CONTEXTS.clear()
    _CONTEXTS.update(contexts)
    _SETTINGS[:] = [settings]


def run_request(req: Request) -> list[dict]:
    """Evaluate one request with the contexts given to init_worker."""
    return evaluate_request(_CONTEXTS[req.service_date], req, _SETTINGS[0])


def run_all(
    contexts: dict[date, DayContext], requests: list[Request], settings: Settings, workers: int
) -> list[dict]:
    """Evaluate every request (in worker processes when workers > 1); rows come back in
    request order, so the result does not depend on the number of workers."""
    if workers <= 1:
        init_worker(contexts, settings)
        rows = [row for req in requests for row in run_request(req)]
    else:
        from concurrent.futures import ProcessPoolExecutor

        chunk = max(1, len(requests) // (workers * 8))
        with ProcessPoolExecutor(
            max_workers=workers, initializer=init_worker, initargs=(contexts, settings)
        ) as pool:
            rows = [row for out in pool.map(run_request, requests, chunksize=chunk) for row in out]
    return rows
