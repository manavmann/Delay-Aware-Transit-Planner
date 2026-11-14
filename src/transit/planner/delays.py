"""Median-delay planning: a schedule graph whose bus times are shifted by predicted median delay.

For one service date, every stop event of an active bus trip on the planner's routes gets the
delay model's predicted median delay (q50 from predict_delay_quantiles, docs/contracts.md) from
planning-time features only (route, stop, position in the trip, hour, weekday, holiday). Its
arrival and departure are both shifted by that median, so a trip never leaves a stop before it
reaches it. Times are then made non-decreasing along each trip (a negative median at one stop
cannot put the bus there before it left the previous stop) and kept at or after 0. SkyTrain keeps
its schedule: the model is trained on bus arrivals only.

The time-expanded graph is then rebuilt from the shifted times. Rebuilding recomputes the fastest
edge speed, so the A* heuristic stays admissible even where medians are negative (early buses).
MedianGraph.scheduled_times maps each leg of a path back to its scheduled times, so itineraries
show both (scheduled_* and expected_*).

The model is loaded once per query. There is no silent fallback: without a model file,
find_model raises FileNotFoundError saying where it looked.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from transit.features.build import holiday_flags, trip_positions
from transit.gtfs.static import latest_version
from transit.models.conformal import ConformalQuantiles, predict_delay_quantiles
from transit.planner.graph import (
    Feed,
    Graph,
    active_service_ids,
    build_graph,
    load_feed,
    load_transfers,
    parse_gtfs_time,
    planner_route_ids,
    station_platforms,
)

MODEL_GLOB = "quantile_*.json"


def find_model(models_dir: Path, model_path: Path | None = None) -> Path:
    """Return the quantile model JSON to use: model_path, else the newest in models_dir.

    Raises FileNotFoundError with the place it looked when there is none.
    """
    if model_path is not None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"quantile model {model_path} does not exist; --cost median needs a model "
                "trained by scripts/train_quantile.py"
            )
        return Path(model_path)
    found = sorted(Path(models_dir).glob(MODEL_GLOB), key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError(
            f"--cost median needs a trained quantile model, but there is no {MODEL_GLOB} in "
            f"{models_dir}. Train one with scripts/train_quantile.py or pass --model PATH. "
            "(Median mode never falls back to schedule times.)"
        )
    return found[-1]


def planner_stop_times(
    feed: Feed, service_date: date, bus_route_ids: set[str], rail_route_ids: set[str]
) -> pd.DataFrame:
    """Return the timed stop_times of trips active that day on the planner's routes.

    Columns: trip_id, route_id, stop_id, stop_sequence (int), arrival_s, departure_s, is_bus, and
    row, the row's index in feed.stop_times. Sorted by trip and stop_sequence.
    """
    trips = feed.trips[
        feed.trips["service_id"].isin(active_service_ids(feed, service_date))
        & feed.trips["route_id"].isin(bus_route_ids | rail_route_ids)
    ]
    st = feed.stop_times[feed.stop_times["trip_id"].isin(set(trips["trip_id"]))]
    st = st[st["arrival_time"].notna() & st["departure_time"].notna()]
    st = st.reset_index(names="row").merge(trips[["trip_id", "route_id"]], on="trip_id")
    out = pd.DataFrame(
        {
            "row": st["row"].to_numpy(),
            "trip_id": st["trip_id"].to_numpy(),
            "route_id": st["route_id"].to_numpy(),
            "stop_id": st["stop_id"].to_numpy(),
            "stop_sequence": st["stop_sequence"].astype(np.int64).to_numpy(),
            "arrival_s": parse_gtfs_time(st["arrival_time"]) if len(st) else np.empty(0, int),
            "departure_s": parse_gtfs_time(st["departure_time"]) if len(st) else np.empty(0, int),
            "is_bus": st["route_id"].isin(bus_route_ids).to_numpy(),
        }
    )
    return out.sort_values(["trip_id", "stop_sequence"], kind="stable").reset_index(drop=True)


def prediction_rows(st: pd.DataFrame, service_date: date) -> pd.DataFrame:
    """Return the model's planning-time input columns for each row of planner_stop_times."""
    positions = trip_positions(st[["trip_id", "stop_sequence", "arrival_s"]])
    merged = st[["trip_id", "stop_sequence"]].merge(
        positions, on=["trip_id", "stop_sequence"], how="left"
    )
    n = len(st)
    return pd.DataFrame(
        {
            "route_id": st["route_id"].to_numpy(),
            "stop_id": st["stop_id"].to_numpy(),
            "stop_sequence": st["stop_sequence"].to_numpy(np.int32),
            "stop_frac": merged["stop_frac"].to_numpy(np.float64),
            # Seconds after local midnight of the service day; 25:10 is hour 1, as in features.
            "hour_local": ((st["arrival_s"].to_numpy() // 3600) % 24).astype(np.int8),
            "day_of_week": np.full(n, service_date.weekday(), dtype=np.int8),
            "is_holiday": np.full(n, bool(holiday_flags([service_date])[0])),
            "minutes_since_trip_start": merged["minutes_since_trip_start"].to_numpy(np.float64),
        },
        index=st.index,
    )


def median_delays(st: pd.DataFrame, service_date: date, model) -> np.ndarray:
    """Return the predicted median delay (seconds) per row; 0 for rail rows (not predicted)."""
    delays = np.zeros(len(st))
    bus = st["is_bus"].to_numpy(bool)
    if bus.any():
        rows = prediction_rows(st[bus], service_date)
        delays[bus] = predict_delay_quantiles(rows, model)["q50"].to_numpy(np.float64)
    return delays


def shift_times(st: pd.DataFrame, delay_s: np.ndarray) -> pd.DataFrame:
    """Return st with arr_shift and dep_shift: times plus delay, non-decreasing along each trip.

    The order within a trip is arrival, departure, next arrival, ... (st must be sorted by trip
    and stop_sequence). Shifted times are rounded to whole seconds and never negative.
    """
    d = np.round(np.asarray(delay_s, dtype=np.float64))
    pairs = np.column_stack([st["arrival_s"].to_numpy() + d, st["departure_s"].to_numpy() + d])
    flat = pd.Series(np.maximum(pairs.ravel(), 0.0))
    trips = np.repeat(st["trip_id"].to_numpy(), 2)
    flat = flat.groupby(trips, sort=False).cummax().to_numpy().reshape(-1, 2).astype(np.int64)
    return st.assign(arr_shift=flat[:, 0], dep_shift=flat[:, 1])


def gtfs_clock(seconds: np.ndarray) -> np.ndarray:
    """Format seconds after midnight as H:MM:SS strings (hours may exceed 24)."""
    s = np.asarray(seconds, dtype=np.int64)
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    return np.array([f"{a}:{b:02d}:{c:02d}" for a, b, c in zip(h, m, sec, strict=True)])


def shifted_feed(feed: Feed, shifted: pd.DataFrame) -> Feed:
    """Return a copy of feed whose planner stop_times use the shifted times."""
    stop_times = feed.stop_times.copy()
    rows = shifted["row"].to_numpy()
    stop_times.loc[rows, "arrival_time"] = gtfs_clock(shifted["arr_shift"].to_numpy())
    stop_times.loc[rows, "departure_time"] = gtfs_clock(shifted["dep_shift"].to_numpy())
    return Feed(
        stops=feed.stops,
        routes=feed.routes,
        trips=feed.trips,
        stop_times=stop_times,
        calendar=feed.calendar,
        calendar_dates=feed.calendar_dates,
        version=feed.version,
    )


@dataclass
class MedianGraph:
    """A graph on expected (median-shifted) times, plus each stop event's scheduled times."""

    graph: Graph
    times: pd.DataFrame  # indexed by trip_id: stop_id, arrival_s, departure_s, arr/dep_shift

    def _scheduled(self, trip: int, stop: int, expected: int) -> int:
        """Return the scheduled time of the trip's event at stop whose shifted time is nearest."""
        rows = self.times.loc[[self.graph.trip_ids[trip]]]
        rows = rows[rows["stop_id"] == self.graph.stop_ids[stop]]
        shifted = rows[["arr_shift", "dep_shift"]].to_numpy()
        scheduled = rows[["arrival_s", "departure_s"]].to_numpy()
        i, j = np.unravel_index(np.argmin(np.abs(shifted - expected)), shifted.shape)
        return int(scheduled[i, j])

    def scheduled_times(self, legs: list[list]) -> list[tuple[int, int]]:
        """Return (scheduled departure, scheduled arrival) per leg of astar.to_legs.

        A ride uses its trip's scheduled times at the board and alight stops. A walk starts at
        the previous leg's scheduled arrival (or its own start if it is the first leg) and lasts
        as long as the walk itself.
        """
        out: list[tuple[int, int]] = []
        for kind, trip, a, ta, b, tb in legs:
            if kind == "ride":
                out.append((self._scheduled(trip, a, ta), self._scheduled(trip, b, tb)))
            else:
                start = out[-1][1] if out else ta
                out.append((start, start + (tb - ta)))
        return out


def build_median_graph(
    feed: Feed,
    service_date: date,
    bus_route_ids: set[str],
    rail_route_ids: set[str],
    rail_stop_ids: set[str],
    transfers: pd.DataFrame,
    model,
    walk_speed_mps: float = 1.2,
) -> MedianGraph:
    """Predict medians for the day's bus stop events, shift them and build the graph."""
    st = planner_stop_times(feed, service_date, bus_route_ids, rail_route_ids)
    shifted = shift_times(st, median_delays(st, service_date, model))
    graph = build_graph(
        shifted_feed(feed, shifted),
        service_date,
        bus_route_ids,
        rail_route_ids,
        rail_stop_ids,
        transfers,
        walk_speed_mps=walk_speed_mps,
    )
    times = shifted.set_index("trip_id")[
        ["stop_id", "arrival_s", "departure_s", "arr_shift", "dep_shift"]
    ]
    return MedianGraph(graph=graph, times=times)


def load_median_graph(cfg: dict, root: Path, service_date: date, model_path: Path) -> MedianGraph:
    """Load the model once and build the median graph from the static GTFS in effect that day."""
    settings = cfg["planner"]
    zip_path = latest_version(root / cfg["paths"]["static_dir"], service_date)
    if zip_path is None:
        raise FileNotFoundError(f"no static GTFS saved on or before {service_date}")
    model = ConformalQuantiles.load(model_path)
    feed = load_feed(zip_path)
    targets = sorted(name for names in cfg["target_routes"].values() for name in names)
    bus, rail = planner_route_ids(feed, targets, settings["rail_routes"])
    return build_median_graph(
        feed,
        service_date,
        bus,
        rail,
        station_platforms(feed.stops, settings["rail_stations"]),
        load_transfers(zip_path, feed, settings),
        model,
        walk_speed_mps=settings["walk_speed_mps"],
    )
