"""Time-expanded schedule graph for one service date, built from a saved static GTFS zip.

Nodes are (stop, time) events from stop_times.txt for trips active on the date. Edges:
- ride: from a trip's departure at one kept stop to its arrival at the next kept stop (ordered by
  stop_sequence, which need not be consecutive), plus a dwell edge from arrival to departure at
  the same stop when they differ;
- wait: to the next event at the same stop;
- walk: to the first event at a stop within max_walk_m that is at or after
  arrival + distance / walk speed + buffer.

Node ids are sorted by (stop, time), so the wait edge from node n is n + 1 when it is at the same
stop, and the events at a stop form one contiguous id range. Wait and walk edges are therefore not
stored; the search derives them from that ordering and the per-stop walk lists.

Times are seconds after midnight of the service date (local), so 25:10:00 is 90600.

Build the graph for a date with: python -m transit.planner.graph [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import pickle
import zipfile
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from transit.gtfs.static import latest_version
from transit.schemas import TRANSFERS_SCHEMA

log = logging.getLogger("transit.planner.graph")

EARTH_RADIUS_M = 6_371_000.0
# Larger than any GTFS time in seconds (about 55 h), so stop_index * TIME_KEY + time is unique.
TIME_KEY = 200_000
# Bump when the Graph layout changes, so old cached pickles are rebuilt.
GRAPH_FORMAT = 2

FEED_COLUMNS = {
    "stops.txt": [
        "stop_id",
        "stop_code",
        "stop_name",
        "stop_lat",
        "stop_lon",
        "location_type",
        "parent_station",
    ],
    "routes.txt": ["route_id", "route_short_name", "route_long_name"],
    "trips.txt": ["trip_id", "route_id", "service_id"],
    "stop_times.txt": [
        "trip_id",
        "arrival_time",
        "departure_time",
        "stop_id",
        "stop_sequence",
        "pickup_type",
        "drop_off_type",
    ],
    "calendar.txt": [
        "service_id",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "start_date",
        "end_date",
    ],
    "calendar_dates.txt": ["service_id", "date", "exception_type"],
}


@dataclass
class Feed:
    """The GTFS tables the planner needs, as string DataFrames (columns as in FEED_COLUMNS)."""

    stops: pd.DataFrame
    routes: pd.DataFrame
    trips: pd.DataFrame
    stop_times: pd.DataFrame
    calendar: pd.DataFrame
    calendar_dates: pd.DataFrame
    version: str = "unversioned"


@dataclass
class Graph:
    """Time-expanded graph for one service date. See the module docstring for the layout."""

    service_date: date
    version: str
    stop_ids: list[str]
    stop_codes: list[str]
    stop_names: list[str]
    stop_lat: np.ndarray
    stop_lon: np.ndarray
    node_stop: list[int]
    node_time: list[int]
    stop_first_node: list[int]  # events at stop s are nodes stop_first_node[s]..[s + 1] - 1
    ride_start: list[int]  # ride edges leaving node n are ride_start[n]..ride_start[n + 1] - 1
    ride_dst: list[int]
    ride_trip: list[int]
    ride_board_ok: list[bool]  # pickup allowed at the edge's start stop
    ride_alight_ok: list[bool]  # drop-off allowed at the edge's end stop
    trip_ids: list[str]
    trip_routes: list[str]  # route_short_name, or route_long_name when there is none
    walks: list[list[tuple[int, int]]]  # per stop: (other stop, walk_s)
    max_speed_mps: float

    @property
    def n_nodes(self) -> int:
        """Return the number of (stop, time) nodes."""
        return len(self.node_time)

    def stop_index(self, stop_code: str) -> int:
        """Return the index of the stop with this rider-facing stop_code; KeyError if absent."""
        try:
            return self.stop_codes.index(str(stop_code))
        except ValueError:
            raise KeyError(
                f"stop {stop_code} is not served by the planner network on {self.service_date}"
            ) from None

    def first_node_at(self, stop: int, time_s: int) -> int | None:
        """Return the first node at a stop at or after time_s, or None if there is none."""
        lo, hi = self.stop_first_node[stop], self.stop_first_node[stop + 1]
        i = bisect_left(self.node_time, time_s, lo, hi)
        return i if i < hi else None

    def station_stops(self, stop: int) -> list[int]:
        """Return all stops whose name has the same part before " @ " (e.g. every bay at a hub)."""
        prefix = self.stop_names[stop].split(" @ ")[0]
        return [i for i, name in enumerate(self.stop_names) if name.split(" @ ")[0] == prefix]


def _read_table(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    """Read one GTFS table as strings; a missing file or optional column becomes empty."""
    columns = FEED_COLUMNS[name]
    if name not in archive.namelist():
        return pd.DataFrame(columns=columns, dtype=str)
    with archive.open(name) as f:
        table = pd.read_csv(f, dtype=str, usecols=lambda c: c.strip() in columns)
    table.columns = [c.strip() for c in table.columns]
    return table.reindex(columns=columns)


def load_feed(zip_path: Path) -> Feed:
    """Read the planner's GTFS tables straight from a static GTFS zip."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        tables = {name: _read_table(archive, name) for name in FEED_COLUMNS}
    return Feed(
        stops=tables["stops.txt"],
        routes=tables["routes.txt"],
        trips=tables["trips.txt"],
        stop_times=tables["stop_times.txt"],
        calendar=tables["calendar.txt"],
        calendar_dates=tables["calendar_dates.txt"],
        version=zip_path.parent.name,
    )


def parse_gtfs_time(values: pd.Series) -> np.ndarray:
    """Convert H:MM:SS strings (hours may be 24 or more) to seconds after midnight."""
    parts = values.astype(str).str.strip().str.split(":", expand=True).astype(int)
    return (parts[0] * 3600 + parts[1] * 60 + parts[2]).to_numpy(dtype=np.int64)


def haversine_m(lat1, lon1, lat2, lon2):
    """Return the great-circle distance in metres between points given in degrees."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def active_service_ids(feed: Feed, day: date) -> set[str]:
    """Return the service_ids running on a date (calendar.txt, then calendar_dates.txt changes)."""
    ymd = day.strftime("%Y%m%d")
    cal = feed.calendar
    weekday = day.strftime("%A").lower()
    running = cal[(cal[weekday] == "1") & (cal["start_date"] <= ymd) & (cal["end_date"] >= ymd)]
    services = set(running["service_id"])
    changes = feed.calendar_dates[feed.calendar_dates["date"] == ymd]
    services |= set(changes.loc[changes["exception_type"] == "1", "service_id"])
    services -= set(changes.loc[changes["exception_type"] == "2", "service_id"])
    return services


def route_labels(routes: pd.DataFrame) -> dict[str, str]:
    """Map route_id to route_short_name, falling back to route_long_name (SkyTrain has none)."""
    short = routes["route_short_name"].fillna("").str.strip()
    long_ = routes["route_long_name"].fillna("").str.strip()
    return dict(zip(routes["route_id"], short.where(short != "", long_), strict=True))


def planner_route_ids(
    feed: Feed, short_names: list[str], rail_names: list[str]
) -> tuple[set[str], set[str]]:
    """Return (bus route_ids for the public route numbers, rail route_ids for the long names)."""
    short = feed.routes["route_short_name"].fillna("").str.strip()
    long_ = feed.routes["route_long_name"].fillna("").str.strip()
    bus = set(feed.routes.loc[short.isin(short_names), "route_id"])
    rail = set(feed.routes.loc[(short == "") & long_.isin(rail_names), "route_id"])
    missing = set(short_names) - set(short) | set(rail_names) - set(long_[short == ""])
    if missing:
        log.warning("planner routes not in static GTFS %s: %s", feed.version, sorted(missing))
    return bus, rail


def station_platforms(stops: pd.DataFrame, station_names: list[str]) -> set[str]:
    """Return the stop_ids of the boarding points (location_type 0) of the named stations."""
    stations = stops[(stops["location_type"] == "1") & stops["stop_name"].isin(station_names)]
    missing = set(station_names) - set(stations["stop_name"])
    if missing:
        log.warning("stations not in stops.txt: %s", sorted(missing))
    is_stop = stops["location_type"].fillna("0").isin(["0", ""])
    return set(stops.loc[is_stop & stops["parent_station"].isin(stations["stop_id"]), "stop_id"])


def build_transfers(
    stops: pd.DataFrame, max_walk_m: float, walk_speed_mps: float, buffer_s: int
) -> pd.DataFrame:
    """Return walking transfers between stops within max_walk_m, in both directions.

    walk_s = ceil(straight-line distance / walk_speed_mps + buffer_s). Only boarding points
    (location_type 0 or blank) are used. Columns follow TRANSFERS_SCHEMA.
    """
    is_stop = stops["location_type"].fillna("0").isin(["0", ""])
    pts = stops.loc[is_stop, ["stop_id", "stop_lat", "stop_lon"]].dropna()
    pts = pts.assign(lat=pts["stop_lat"].astype(float), lon=pts["stop_lon"].astype(float))
    pts = pts.sort_values("lat").reset_index(drop=True)
    lat, lon = pts["lat"].to_numpy(), pts["lon"].to_numpy()
    # Any stop within max_walk_m is within this many degrees of latitude.
    window = np.degrees(max_walk_m / EARTH_RADIUS_M)
    upper = np.searchsorted(lat, lat + window, side="right")
    src, dst, dist = [], [], []
    for i in range(len(pts)):
        j = np.arange(i + 1, upper[i])
        d = haversine_m(lat[i], lon[i], lat[j], lon[j])
        keep = d <= max_walk_m
        src.append(np.full(keep.sum(), i))
        dst.append(j[keep])
        dist.append(d[keep])
    src, dst, dist = (np.concatenate(x) if x else np.array([]) for x in (src, dst, dist))
    ids = pts["stop_id"].to_numpy()
    walk_s = np.ceil(dist / walk_speed_mps + buffer_s).astype(np.int32)
    out = pd.DataFrame(
        {
            "from_stop_id": np.concatenate([ids[src.astype(int)], ids[dst.astype(int)]]),
            "to_stop_id": np.concatenate([ids[dst.astype(int)], ids[src.astype(int)]]),
            "walk_s": np.concatenate([walk_s, walk_s]),
        }
    )
    return out.sort_values(["from_stop_id", "to_stop_id"]).reset_index(drop=True)


def load_transfers(zip_path: Path, feed: Feed, settings: dict) -> pd.DataFrame:
    """Return the transfer table for a static version, cached as parquet next to its zip."""
    max_m, speed, buffer = (
        settings["max_walk_m"],
        settings["walk_speed_mps"],
        settings["transfer_buffer_s"],
    )
    cache = Path(zip_path).parent / f"transfers_{max_m}m_{speed}mps_{buffer}s.parquet"
    if cache.is_file():
        return pq.read_table(cache).to_pandas()
    transfers = build_transfers(feed.stops, max_m, speed, buffer)
    table = pa.Table.from_pandas(transfers, schema=TRANSFERS_SCHEMA, preserve_index=False)
    pq.write_table(table, cache)
    log.info("saved %d transfers to %s", len(transfers), cache.name)
    return transfers


def build_graph(
    feed: Feed,
    service_date: date,
    bus_route_ids: set[str],
    rail_route_ids: set[str],
    rail_stop_ids: set[str],
    transfers: pd.DataFrame,
    walk_speed_mps: float = 1.2,
) -> Graph:
    """Build the time-expanded graph for one service date.

    Keeps every stop of active bus trips on bus_route_ids, and only the rail_stop_ids stops of
    active trips on rail_route_ids. A rail trip then rides straight between kept stations.
    """
    services = active_service_ids(feed, service_date)
    trips = feed.trips[
        feed.trips["service_id"].isin(services)
        & feed.trips["route_id"].isin(bus_route_ids | rail_route_ids)
    ]
    st = feed.stop_times[feed.stop_times["trip_id"].isin(set(trips["trip_id"]))]
    st = st.merge(trips[["trip_id", "route_id"]], on="trip_id")
    on_rail = st["route_id"].isin(rail_route_ids)
    st = st[
        (~on_rail | st["stop_id"].isin(rail_stop_ids)) & st["stop_id"].isin(feed.stops["stop_id"])
    ]
    untimed = st["arrival_time"].isna() | st["departure_time"].isna()
    if untimed.any():
        log.warning("dropped %d stop_times without times", int(untimed.sum()))
        st = st[~untimed]
    st = st.assign(seq=st["stop_sequence"].astype(int)).sort_values(["trip_id", "seq"])

    stops = feed.stops.set_index("stop_id").loc[sorted(set(st["stop_id"]))]
    stop_pos = pd.Series(np.arange(len(stops)), index=stops.index)
    stop_idx = stop_pos.loc[st["stop_id"]].to_numpy()
    arr = parse_gtfs_time(st["arrival_time"])
    dep = parse_gtfs_time(st["departure_time"])
    keys = np.unique(np.concatenate([stop_idx * TIME_KEY + arr, stop_idx * TIME_KEY + dep]))
    arr_node = np.searchsorted(keys, stop_idx * TIME_KEY + arr)
    dep_node = np.searchsorted(keys, stop_idx * TIME_KEY + dep)
    node_stop, node_time = keys // TIME_KEY, keys % TIME_KEY

    trip_ids = sorted(set(st["trip_id"]))
    trip_pos = pd.Series(np.arange(len(trip_ids)), index=trip_ids)
    trip_idx = trip_pos.loc[st["trip_id"]].to_numpy()
    board_ok = st["pickup_type"].fillna("0").to_numpy() != "1"
    alight_ok = st["drop_off_type"].fillna("0").to_numpy() != "1"

    hop = trip_idx[:-1] == trip_idx[1:]
    dwell = dep > arr
    src = np.concatenate([dep_node[:-1][hop], arr_node[dwell]])
    dst = np.concatenate([arr_node[1:][hop], dep_node[dwell]])
    trip = np.concatenate([trip_idx[:-1][hop], trip_idx[dwell]])
    board = np.concatenate([board_ok[:-1][hop], board_ok[dwell]])
    alight = np.concatenate([alight_ok[1:][hop], alight_ok[dwell]])
    backwards = node_time[dst] < node_time[src]
    if backwards.any():
        log.warning("dropped %d ride edges that go back in time", int(backwards.sum()))
        src, dst, trip, board, alight = (x[~backwards] for x in (src, dst, trip, board, alight))
    order = np.argsort(src, kind="stable")
    src, dst, trip, board, alight = (x[order] for x in (src, dst, trip, board, alight))

    lat = stops["stop_lat"].astype(float).to_numpy()
    lon = stops["stop_lon"].astype(float).to_numpy()
    max_speed = _max_speed(node_stop, node_time, src, dst, lat, lon, walk_speed_mps)

    walks: list[list[tuple[int, int]]] = [[] for _ in range(len(stops))]
    kept = transfers[
        transfers["from_stop_id"].isin(stop_pos.index)
        & transfers["to_stop_id"].isin(stop_pos.index)
    ]
    for a, b, w in zip(
        stop_pos.loc[kept["from_stop_id"]],
        stop_pos.loc[kept["to_stop_id"]],
        kept["walk_s"],
        strict=True,
    ):
        walks[int(a)].append((int(b), int(w)))

    labels = route_labels(feed.routes)
    route_of_trip = dict(zip(trips["trip_id"], trips["route_id"], strict=True))
    return Graph(
        service_date=service_date,
        version=feed.version,
        stop_ids=list(stops.index),
        stop_codes=stops["stop_code"].fillna("").astype(str).tolist(),
        stop_names=stops["stop_name"].fillna("").astype(str).tolist(),
        stop_lat=lat,
        stop_lon=lon,
        node_stop=node_stop.tolist(),
        node_time=node_time.tolist(),
        stop_first_node=np.searchsorted(node_stop, np.arange(len(stops) + 1)).tolist(),
        ride_start=np.searchsorted(src, np.arange(len(keys) + 1)).tolist(),
        ride_dst=dst.tolist(),
        ride_trip=trip.tolist(),
        ride_board_ok=board.tolist(),
        ride_alight_ok=alight.tolist(),
        trip_ids=trip_ids,
        trip_routes=[labels.get(route_of_trip[t], "") for t in trip_ids],
        walks=walks,
        max_speed_mps=max_speed,
    )


def _max_speed(node_stop, node_time, src, dst, lat, lon, walk_speed_mps: float) -> float:
    """Return the fastest straight-line speed over any edge (ride or walk), in m/s.

    Dividing a distance by this speed never overestimates the remaining travel time. A ride edge
    that covers distance in zero seconds makes any such bound impossible, so it returns inf
    (the heuristic is then 0 and A* behaves like Dijkstra).
    """
    a, b = node_stop[src], node_stop[dst]
    dist = haversine_m(lat[a], lon[a], lat[b], lon[b])
    dt = node_time[dst] - node_time[src]
    if np.any((dt == 0) & (dist > 0)):
        log.warning("a ride edge moves between stops in 0 s; heuristic disabled")
        return math.inf
    moving = dt > 0
    ride = float((dist[moving] / dt[moving]).max()) if moving.any() else 0.0
    return max(ride, walk_speed_mps)


def next_weekday(today: date) -> date:
    """Return the first Monday-Friday date after today."""
    day = today + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def load_graph(cfg: dict, root: Path, service_date: date) -> tuple[Graph, bool]:
    """Return (graph, loaded_from_cache) for a date, building and caching it when needed.

    Uses the newest static GTFS version saved on or before the service date.
    """
    settings = cfg["planner"]
    zip_path = latest_version(root / cfg["paths"]["static_dir"], service_date)
    if zip_path is None:
        raise FileNotFoundError(f"no static GTFS saved on or before {service_date}")
    targets = sorted(name for names in cfg["target_routes"].values() for name in names)
    key = json.dumps([GRAPH_FORMAT, settings, targets], sort_keys=True).encode()
    digest = hashlib.sha256(key).hexdigest()[:10]
    cache = root / settings["cache_dir"] / f"{zip_path.parent.name}_{service_date}_{digest}.pkl"
    if cache.is_file():
        with cache.open("rb") as f:
            return Graph(**pickle.load(f)), True
    feed = load_feed(zip_path)
    bus, rail = planner_route_ids(feed, targets, settings["rail_routes"])
    graph = build_graph(
        feed,
        service_date,
        bus,
        rail,
        station_platforms(feed.stops, settings["rail_stations"]),
        load_transfers(zip_path, feed, settings),
        walk_speed_mps=settings["walk_speed_mps"],
    )
    if graph.n_nodes == 0:
        raise ValueError(f"no planner trips run on {service_date} in static GTFS {feed.version}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as f:
        # A plain dict, so the cache does not depend on the module path Graph was pickled from.
        pickle.dump(vars(graph), f, protocol=pickle.HIGHEST_PROTOCOL)
    return graph, False


def main(argv: list[str] | None = None) -> int:
    """Build (or load) the graph for a date and print its size."""
    from transit.logger.poll import find_repo_root, load_config

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--date", type=date.fromisoformat, help="service date (default: next weekday)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = find_repo_root()
    cfg = load_config(root)
    today = datetime.now(ZoneInfo(cfg["planner"]["timezone"])).date()
    graph, cached = load_graph(cfg, root, args.date or next_weekday(today))
    print(
        f"graph {graph.version} for {graph.service_date} ({'cached' if cached else 'built'}): "
        f"{len(graph.stop_ids)} stops, {graph.n_nodes} nodes, {len(graph.ride_dst)} ride edges, "
        f"{sum(len(w) for w in graph.walks)} walk links, {len(graph.trip_ids)} trips, "
        f"max speed {graph.max_speed_mps:.1f} m/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
