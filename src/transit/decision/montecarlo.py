"""Monte Carlo reliability of itineraries: how likely each one is to arrive by a deadline.

For each itinerary we simulate N scenarios (default 1,000), vectorised with numpy:

- Every bus trip gets one random quantile level u per scenario, held at all of its stops, so a
  late bus stays late along its route. The trip's delay at a stop is read from that stop's
  calibrated quantile curve (q05, q25, q50, q75, q95 from predict_delay_quantiles), linear
  between the five points. The tails beyond q05 and q95 come from the model's calibration data
  (transit.models.tails): their probability is the observed share of calibration delays below
  q05 and above q95 (about 3.3% and 7.4% on the real data, not the nominal 5%), and a draw in a
  tail is mapped, by inverse CDF, onto how far real delays went past that end, so delay stays
  non-decreasing in u. A model without tails (older files) uses the nominal 5% and extends the
  end segments linearly instead. Delays are clipped to the label range [-600 s, +3600 s]. SkyTrain
  and walking keep their schedule (the model is trained on bus arrivals only).
- A trip never leaves its first stop early: the departure delay there is clipped at 0. The
  model never sees first stops (trip_origin labels are dropped because the feed only repeats the
  schedule there), so its curves at origins are extrapolation (q05 about -3 min), while buses
  hold at the terminus until their scheduled time.
- u comes from a generator seeded with (seed, trip_id), so results are reproducible and every
  itinerary sees the same draws for a shared trip (common random numbers make the comparison
  between itineraries fairer).
- The rider is ready to board a leg once they reach its stop: at the departure time (plus any
  walk) for the first vehicle; after the previous vehicle's simulated arrival plus the minimum
  transfer time (at the same stop) or plus max(walk, minimum transfer time) (after a walk).
- If the planned vehicle leaves before the rider is ready, the rider takes the next scheduled
  trip of the same route from that stop that also stops at the leg's alighting stop, with its
  own random delay (up to MAX_FALLBACK later trips). That scenario counts as a missed
  connection for the leg. A scenario that cannot board at all never arrives.

Loading (load_timetable) caches each service date's planner stop times and their predicted
quantiles under <data root>/cache/delay_quantiles/, keyed by the static GTFS version, the model
files and the route settings, so a second query on the same date skips the GTFS parse and the
model predictions.

Output per itinerary: p_on_time = P(arrival <= deadline), arrival p05/p50/p95, the miss
probability of the first vehicle and of each transfer. Itineraries are ranked by p_on_time, then
by median arrival.
"""

from __future__ import annotations

import hashlib
import json
import os
import zlib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from transit.gtfs.static import latest_version
from transit.models.conformal import ConformalQuantiles, predict_delay_quantiles
from transit.models.quantile import QUANTILE_COLUMNS, QUANTILES
from transit.models.tails import TAIL_LEVEL, TailExceedances, load_tails
from transit.planner.astar import MIN_TRANSFER_S, to_legs
from transit.planner.astar import Path as PlanPath
from transit.planner.delays import planner_stop_times, prediction_rows
from transit.planner.graph import Graph, load_feed, planner_route_ids

LEVELS = np.asarray(QUANTILES, dtype=np.float64)
N_SCENARIOS = 1000
SEED = 310
MAX_FALLBACK = 6  # later trips tried after missing the planned one
MIN_DELAY_S, MAX_DELAY_S = -600.0, 3600.0  # same range as the labels


def quantile_delay(
    u: np.ndarray, q: np.ndarray, tails: TailExceedances | None = None
) -> np.ndarray:
    """Return the delay at quantile levels u from one curve q (q05, q25, q50, q75, q95).

    The knots sit at levels (lo, 0.25, 0.5, 0.75, 1 - hi), where lo and hi are the tail masses:
    the observed shares of calibration delays below q05 and above q95 (tails.lower_level and
    upper_level), or the nominal 0.05 without tails. Linear between the knots. Above 1 - hi the
    delay is q95 plus the empirical upper exceedance at tail position (u - (1 - hi)) / hi, below
    lo it is q05 minus the lower one at (lo - u) / lo. Without tails (or for a side with none)
    the end segment's slope continues instead. Clipped to [MIN_DELAY_S, MAX_DELAY_S].
    """
    u = np.asarray(u, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    lo = tails.lower_level if tails is not None else TAIL_LEVEL
    hi = tails.upper_level if tails is not None else TAIL_LEVEL
    levels = np.array([lo, LEVELS[1], LEVELS[2], LEVELS[3], 1.0 - hi])
    out = np.interp(u, levels, q)
    low, high = u < levels[0], u > levels[-1]
    if tails is not None and tails.lower is not None:
        out = np.where(low, q[0] - tails.lower_at((lo - u) / lo), out)
    else:
        lo_slope = (q[1] - q[0]) / (levels[1] - levels[0])
        out = np.where(low, q[0] + (u - levels[0]) * lo_slope, out)
    if tails is not None and tails.upper is not None:
        out = np.where(high, q[-1] + tails.upper_at((u - levels[-1]) / hi), out)
    else:
        hi_slope = (q[-1] - q[-2]) / (levels[-1] - levels[-2])
        out = np.where(high, q[-1] + (u - levels[-1]) * hi_slope, out)
    return np.clip(out, MIN_DELAY_S, MAX_DELAY_S)


@dataclass
class TripTimes:
    """One trip's scheduled stop events and their delay quantile curves (zeros for rail)."""

    route_id: str
    stop_ids: np.ndarray
    arrival_s: np.ndarray
    departure_s: np.ndarray
    quantiles: np.ndarray  # (n stops, 5)
    is_bus: bool


@dataclass
class Timetable:
    """The day's scheduled trips with delay quantiles, departures by (route, stop), and the
    model's delay tails (None: linear extrapolation beyond q05 and q95)."""

    trips: dict[str, TripTimes]
    departures: dict[tuple[str, str], list[tuple[int, str, int]]] = field(default_factory=dict)
    tails: TailExceedances | None = None

    def __post_init__(self) -> None:
        """Index every trip's departures by (route_id, stop_id), sorted by time."""
        if self.departures:
            return
        index: dict[tuple[str, str], list[tuple[int, str, int]]] = {}
        for trip_id, t in self.trips.items():
            for pos, stop in enumerate(t.stop_ids):
                index.setdefault((t.route_id, str(stop)), []).append(
                    (int(t.departure_s[pos]), trip_id, pos)
                )
        for value in index.values():
            value.sort()
        self.departures = index


def build_timetable(
    st: pd.DataFrame, quantiles: np.ndarray, tails: TailExceedances | None = None
) -> Timetable:
    """Build a Timetable from planner_stop_times rows, their (n, 5) delay quantiles and the
    model's delay tails.

    st must be sorted by trip and stop_sequence (planner_stop_times is).
    """
    q = np.asarray(quantiles, dtype=np.float64)
    trips = {}
    ids = st["trip_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], len(ids)]
    route = st["route_id"].to_numpy()
    stop = st["stop_id"].astype(str).to_numpy()
    arr, dep = st["arrival_s"].to_numpy(np.int64), st["departure_s"].to_numpy(np.int64)
    bus = st["is_bus"].to_numpy(bool)
    for a, b in zip(starts, ends, strict=True):
        trips[str(ids[a])] = TripTimes(
            route_id=str(route[a]),
            stop_ids=stop[a:b],
            arrival_s=arr[a:b],
            departure_s=dep[a:b],
            quantiles=q[a:b] if bus[a] else np.zeros((b - a, len(LEVELS))),
            is_bus=bool(bus[a]),
        )
    return Timetable(trips, tails=tails)


def stop_event_quantiles(st: pd.DataFrame, service_date: date, model) -> np.ndarray:
    """Return the calibrated delay quantiles (n, 5) of each stop event; zeros for rail rows."""
    q = np.zeros((len(st), len(LEVELS)))
    bus = st["is_bus"].to_numpy(bool)
    if bus.any():
        pred = predict_delay_quantiles(prediction_rows(st[bus], service_date), model)
        q[bus] = pred[list(QUANTILE_COLUMNS)].to_numpy(np.float64)
    return q


CACHE_FORMAT = 1
CACHE_SUBDIR = "delay_quantiles"


def _file_digest(path: Path) -> str:
    """Return the sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantile_cache_path(
    cache_dir: Path, service_date: date, zip_path: Path, model_path: Path, cfg: dict
) -> Path:
    """Return the cache file of a service date's stop times and delay quantiles.

    The name holds the date and the static GTFS version; the digest covers the GTFS zip, the
    model JSON and its booster files, and the route settings, so any change makes a new file.
    """
    model_path = Path(model_path)
    record = json.loads(model_path.read_text(encoding="utf-8"))
    boosters = sorted(record.get("model_files", {}).values())
    key = [
        CACHE_FORMAT,
        str(service_date),
        _file_digest(zip_path),
        _file_digest(model_path),
        [_file_digest(model_path.parent / name) for name in boosters],
        sorted(name for names in cfg["target_routes"].values() for name in names),
        cfg["planner"]["rail_routes"],
    ]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    name = f"{service_date}_{Path(zip_path).parent.name}_{digest}.parquet"
    return Path(cache_dir) / CACHE_SUBDIR / name


def write_cache(path: Path, st: pd.DataFrame, quantiles: np.ndarray) -> None:
    """Save stop times and their quantiles as one parquet file (written whole, then renamed)."""
    table = st.copy()
    for i, column in enumerate(QUANTILE_COLUMNS):
        table[column] = quantiles[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + f".{os.getpid()}.part")
    table.to_parquet(partial, index=False)
    os.replace(partial, path)


def read_cache(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (stop times, (n, 5) quantiles) from a file written by write_cache."""
    table = pd.read_parquet(path)
    quantiles = table[list(QUANTILE_COLUMNS)].to_numpy(np.float64)
    return table.drop(columns=list(QUANTILE_COLUMNS)), quantiles


def load_timetable(
    cfg: dict,
    root: Path,
    service_date: date,
    model_path: Path,
    cache_dir: Path | None = None,
) -> Timetable:
    """Load the static GTFS in effect that day and the quantile model; build the Timetable.

    With cache_dir, the day's stop times and predicted quantiles are read from
    cache_dir/delay_quantiles/ when cached there, and saved there otherwise. The delay tails
    always come from the model JSON.
    """
    settings = cfg["planner"]
    zip_path = latest_version(Path(root) / cfg["paths"]["static_dir"], service_date)
    if zip_path is None:
        raise FileNotFoundError(f"no static GTFS saved on or before {service_date}")
    cache = None
    if cache_dir is not None:
        cache = quantile_cache_path(cache_dir, service_date, zip_path, model_path, cfg)
        if cache.is_file():
            st, quantiles = read_cache(cache)
            return build_timetable(st, quantiles, load_tails(model_path))
    feed = load_feed(zip_path)
    targets = sorted(name for names in cfg["target_routes"].values() for name in names)
    bus, rail = planner_route_ids(feed, targets, settings["rail_routes"])
    st = planner_stop_times(feed, service_date, bus, rail)
    model = ConformalQuantiles.load(model_path)
    quantiles = stop_event_quantiles(st, service_date, model)
    if cache is not None:
        write_cache(cache, st, quantiles)
    return build_timetable(st, quantiles, model.tails)


@dataclass
class Leg:
    """One leg of an itinerary: a ride (trip_id set) or a walk of walk_s seconds."""

    kind: str  # "ride" or "walk"
    from_stop: str
    to_stop: str
    trip_id: str | None = None
    planned_departure_s: int | None = None  # the graph's time at from_stop, to locate the stop
    walk_s: int = 0


def legs_from_path(graph: Graph, path: PlanPath) -> list[Leg]:
    """Return the Monte Carlo legs of a planner path (consecutive steps of one trip merged).

    A ride that starts and ends at the same stop (only a trip's dwell edge, from its arrival to
    its departure there) moves nowhere and is the same as waiting at the stop, so it is left out.
    """
    legs = []
    for kind, trip, a, ta, b, tb in to_legs(path.steps):
        if kind == "ride" and a == b:
            continue
        if kind == "ride":
            legs.append(
                Leg("ride", graph.stop_ids[a], graph.stop_ids[b], graph.trip_ids[trip], int(ta))
            )
        else:
            legs.append(Leg("walk", graph.stop_ids[a], graph.stop_ids[b], walk_s=int(tb - ta)))
    return legs


def trip_levels(trip_id: str, n: int, seed: int) -> np.ndarray:
    """Return the n quantile levels (one per scenario) of a trip, reproducible per seed."""
    rng = np.random.default_rng([seed, zlib.crc32(trip_id.encode("utf-8"))])
    return rng.random(n)


def event_delays(
    trip: TripTimes, pos: int, u: np.ndarray, tails: TailExceedances | None = None
) -> np.ndarray:
    """Return the trip's delay at stop position pos for each scenario's level u (0 for rail)."""
    if not trip.is_bus:
        return np.zeros(len(u))
    return quantile_delay(u, trip.quantiles[pos], tails)


def leg_positions(trip: TripTimes, from_stop: str, to_stop: str, near_s: int | None):
    """Return (board position, alight position) of a leg in a trip, or None if it does not
    serve from_stop and then to_stop. A trip visiting from_stop twice uses the visit whose
    departure is closest to near_s."""
    boards = np.flatnonzero(trip.stop_ids == from_stop)
    if len(boards) == 0:
        return None
    if near_s is not None and len(boards) > 1:
        boards = boards[np.argsort(np.abs(trip.departure_s[boards] - near_s), kind="stable")]
    for a in boards:
        later = np.flatnonzero(trip.stop_ids[a + 1 :] == to_stop)
        if len(later):
            return int(a), int(a + 1 + later[0])
    return None


def candidates(tt: Timetable, leg: Leg) -> list[tuple[str, int, int]]:
    """Return (trip_id, board pos, alight pos) for the planned trip, then up to MAX_FALLBACK
    later trips of the same route from the same stop that also stop at the alighting stop."""
    planned = tt.trips[leg.trip_id]
    pos = leg_positions(planned, leg.from_stop, leg.to_stop, leg.planned_departure_s)
    if pos is None:
        raise ValueError(f"trip {leg.trip_id} does not go from {leg.from_stop} to {leg.to_stop}")
    out = [(leg.trip_id, *pos)]
    planned_dep = int(planned.departure_s[pos[0]])
    for dep, trip_id, a in tt.departures.get((planned.route_id, leg.from_stop), []):
        if len(out) > MAX_FALLBACK:
            break
        if dep <= planned_dep or trip_id == leg.trip_id:
            continue
        later = leg_positions(tt.trips[trip_id], leg.from_stop, leg.to_stop, dep)
        if later is not None and later[0] == a:
            out.append((trip_id, *later))
    return out


@dataclass
class Simulation:
    """Simulated arrival times (inf = never arrived) and per-ride-leg miss flags."""

    arrival_s: np.ndarray  # (n,)
    missed: list[np.ndarray]  # one (n,) bool array per ride leg: planned vehicle missed
    boarded_trip: list[np.ndarray]  # one (n,) int array per ride leg: index into candidates


def simulate(
    tt: Timetable,
    legs: list[Leg],
    depart_s: int,
    n: int = N_SCENARIOS,
    seed: int = SEED,
    min_transfer_s: int = MIN_TRANSFER_S,
) -> Simulation:
    """Simulate n scenarios of one itinerary leaving the origin at depart_s."""
    levels: dict[str, np.ndarray] = {}

    def u_of(trip_id: str) -> np.ndarray:
        if trip_id not in levels:
            levels[trip_id] = trip_levels(trip_id, n, seed)
        return levels[trip_id]

    t = np.full(n, float(depart_s))
    after_vehicle = False  # True right after getting off a vehicle
    missed, boarded_trip = [], []
    for i, leg in enumerate(legs):
        if leg.kind == "walk":
            to_vehicle = i + 1 < len(legs) and legs[i + 1].kind == "ride"
            if after_vehicle and to_vehicle:
                t = t + max(leg.walk_s, min_transfer_s)
                after_vehicle = False
                continue
            t = t + leg.walk_s
            continue
        ready = t + min_transfer_s if after_vehicle else t
        arrive = np.full(n, np.inf)
        boarded = np.zeros(n, dtype=bool)
        which = np.full(n, -1)
        for k, (trip_id, a, b) in enumerate(candidates(tt, leg)):
            trip, u = tt.trips[trip_id], u_of(trip_id)
            dep_delay = event_delays(trip, a, u, tt.tails)
            if a == 0:  # terminus: never leaves early (see the module docstring)
                dep_delay = np.maximum(dep_delay, 0.0)
            dep = trip.departure_s[a] + dep_delay
            arr = np.maximum(trip.arrival_s[b] + event_delays(trip, b, u, tt.tails), dep)
            take = ~boarded & (dep >= ready)
            arrive[take] = arr[take]
            which[take] = k
            boarded |= take
            if boarded.all():
                break
        missed.append(which != 0)
        boarded_trip.append(which)
        t = arrive
        after_vehicle = True
    return Simulation(arrival_s=t, missed=missed, boarded_trip=boarded_trip)


@dataclass
class Reliability:
    """Monte Carlo summary of one itinerary."""

    p_on_time: float
    arrival_p05: float  # seconds after midnight of the service date; inf if not reached
    arrival_p50: float
    arrival_p95: float
    p_miss_first_vehicle: float | None
    p_miss_transfers: list[float]  # one per transfer (ride legs after the first)
    p_never_arrives: float


def summarise(sim: Simulation, deadline_s: int) -> Reliability:
    """Return the reliability numbers of a simulation against a deadline."""
    arr = sim.arrival_s
    # inverted_cdf returns sample values (no interpolation), so scenarios that never arrive
    # (inf) give inf rather than NaN.
    p05, p50, p95 = (float(np.quantile(arr, p, method="inverted_cdf")) for p in (0.05, 0.5, 0.95))
    misses = [float(m.mean()) for m in sim.missed]
    return Reliability(
        p_on_time=float((arr <= deadline_s).mean()),
        arrival_p05=p05,
        arrival_p50=p50,
        arrival_p95=p95,
        p_miss_first_vehicle=misses[0] if misses else None,
        p_miss_transfers=misses[1:],
        p_never_arrives=float(np.isinf(arr).mean()),
    )


def assess(
    tt: Timetable,
    graph: Graph,
    paths: list[PlanPath],
    depart_s: int,
    deadline_s: int,
    n: int = N_SCENARIOS,
    seed: int = SEED,
    min_transfer_s: int = MIN_TRANSFER_S,
) -> list[Reliability]:
    """Return the Reliability of each planner path (same order as paths)."""
    return [
        summarise(
            simulate(tt, legs_from_path(graph, p), depart_s, n, seed, min_transfer_s), deadline_s
        )
        for p in paths
    ]


def rank(reliabilities: list[Reliability]) -> list[int]:
    """Return the order of itineraries: highest p_on_time first, then earliest median arrival."""
    return sorted(
        range(len(reliabilities)),
        key=lambda i: (-reliabilities[i].p_on_time, reliabilities[i].arrival_p50),
    )
