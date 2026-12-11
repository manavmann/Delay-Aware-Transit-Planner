"""Stop arrivals from GPS proximity: the first vehicle position of a trip near a stop.

The trip_updates feed never lists a trip's final stop and vehicle positions never report
STOPPED_AT (see reconstruct.py), so the final stop has no label. This module estimates an arrival
from the vehicle's GPS instead: the timestamp of the first position for that trip_id within
radius_m metres of the stop (default DEFAULT_RADIUS_M). Two guards:

- the position must already be past the stop before the target (current_stop_sequence at least
  the previous scheduled stop_sequence), so a route that starts where it ends, or passes the
  stop earlier, does not match its first pass;
- if the vehicle switches to another trip_id before that position (the next trip in its block),
  the stop is left unresolved: later positions near the stop belong to the next trip.

Positions come about every 2 minutes per trip, so a moving bus is often not caught near a stop;
the method is checked on middle stops that also have trip-update labels before it is used
(scripts/validate_proximity.py).
"""

from __future__ import annotations

import functools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from transit.planner.graph import haversine_m

DEFAULT_RADIUS_M = 75.0
# Vehicle positions for a trip_id are only used this close to its trip_updates window, so the
# same trip_id on another service date is never mixed in (as in reconstruct.py).
VP_WINDOW_S = 3600


@functools.lru_cache(maxsize=2)
def _stop_coords_cached(zip_path: str) -> pd.DataFrame:
    """Read stop_id, stop_lat, stop_lon from a GTFS zip (cached)."""
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("stops.txt") as f:
            stops = pd.read_csv(
                f,
                dtype=str,
                usecols=lambda c: c.strip() in {"stop_id", "stop_lat", "stop_lon"},
            )
    stops.columns = [c.strip() for c in stops.columns]
    return pd.DataFrame(
        {
            "stop_id": stops["stop_id"].to_numpy(),
            "stop_lat": stops["stop_lat"].astype(float).to_numpy(),
            "stop_lon": stops["stop_lon"].astype(float).to_numpy(),
        }
    ).set_index("stop_id")


def load_stop_coords(zip_path: Path) -> pd.DataFrame:
    """Return stop_lat and stop_lon indexed by stop_id from the static GTFS zip."""
    return _stop_coords_cached(str(Path(zip_path).resolve()))


def switch_times(vp: pd.DataFrame) -> dict[str, float]:
    """Return, per trip_id, the poll time (UTC ms) at which a vehicle that ran it first reported
    a different trip_id after it (inf when it never did, in the logged rows).

    vp needs vehicle_id, trip_id and poll_time_utc; all logged rows of the day, not only the
    trips of interest, so the next trip is seen.
    """
    rows = vp.dropna(subset=["vehicle_id", "trip_id"]).sort_values(
        ["vehicle_id", "poll_time_utc"], kind="stable"
    )
    if rows.empty:
        return {}
    vehicle = rows["vehicle_id"].to_numpy()
    trip = rows["trip_id"].to_numpy()
    poll = rows["poll_time_utc"].to_numpy("float64")
    out: dict[str, float] = {}
    for v in np.unique(vehicle):
        idx = np.flatnonzero(vehicle == v)
        # The vehicle's trips in the order it first reported them. Moving on means reporting a
        # trip_id not seen before; an old trip_id reported again later (stale) is not a switch.
        order: list[str] = []
        first_poll: dict[str, float] = {}
        for i in idx:
            t = str(trip[i])
            if t not in first_poll:
                first_poll[t] = float(poll[i])
                order.append(t)
        for k, t in enumerate(order):
            switch = first_poll[order[k + 1]] if k + 1 < len(order) else np.inf
            # A trip run by two vehicles: the earlier switch decides.
            out[t] = min(out.get(t, np.inf), switch)
    return out


def window_positions(vp: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Return the positions of trips in windows (index trip_id, first_ms and last_ms of their
    trip_updates listing), within VP_WINDOW_S of that window, with obs_ms (the vehicle
    timestamp, or the poll time when it is missing)."""
    vp = vp[vp["trip_id"].isin(set(windows.index)) & vp["current_stop_sequence"].notna()]
    vp = vp.merge(windows[["first_ms", "last_ms"]], left_on="trip_id", right_index=True)
    window_ms = VP_WINDOW_S * 1000
    vp = vp[
        (vp["poll_time_utc"] >= vp["first_ms"] - window_ms)
        & (vp["poll_time_utc"] <= vp["last_ms"] + window_ms)
    ]
    return vp.assign(obs_ms=vp["timestamp_utc"].fillna(vp["poll_time_utc"]))


def proximity_arrivals(
    positions: pd.DataFrame,
    targets: pd.DataFrame,
    coords: pd.DataFrame,
    switches: dict[str, float],
    radius_m: float = DEFAULT_RADIUS_M,
) -> np.ndarray:
    """Return, per row of targets, the arrival (UTC ms) from GPS proximity, NaN if unresolved.

    positions: window_positions output. targets: trip_id, stop_id and prev_sequence (the
    previous scheduled stop_sequence; NaN for a trip's first stop). coords: load_stop_coords.
    A target is resolved by the first position of its trip, before the vehicle switched trips,
    with current_stop_sequence >= prev_sequence, within radius_m of the stop.
    """
    out = np.full(len(targets), np.nan)
    if positions.empty or targets.empty:
        return out
    lat = targets["stop_id"].map(coords["stop_lat"]).to_numpy("float64")
    lon = targets["stop_id"].map(coords["stop_lon"]).to_numpy("float64")
    prev = targets["prev_sequence"].to_numpy("float64")
    positions = positions.sort_values(["trip_id", "poll_time_utc"], kind="stable")
    by_trip = {
        t: (
            g["latitude"].to_numpy("float64"),
            g["longitude"].to_numpy("float64"),
            g["current_stop_sequence"].to_numpy("float64"),
            g["poll_time_utc"].to_numpy("float64"),
            g["obs_ms"].to_numpy("float64"),
        )
        for t, g in positions.groupby("trip_id", sort=False)
    }
    for trip, idx in targets.groupby("trip_id", sort=False).indices.items():
        if trip not in by_trip:
            continue
        plat, plon, pseq, ppoll, pobs = by_trip[trip]
        before_switch = ppoll < switches.get(trip, np.inf)
        for i in idx:
            if np.isnan(lat[i]):
                continue
            near = haversine_m(plat, plon, lat[i], lon[i]) <= radius_m
            ok = near & before_switch & ~(pseq < prev[i])
            hit = np.flatnonzero(ok)
            if len(hit):
                out[i] = pobs[hit[0]]
    return out


def previous_sequences(schedule: pd.DataFrame) -> pd.DataFrame:
    """Return trip_id, stop_sequence, stop_id, prev_sequence and is_first / is_last for every
    scheduled stop (schedule from reconstruct.load_schedule)."""
    s = schedule.sort_values(["trip_id", "stop_sequence"], kind="stable")
    grouped = s.groupby("trip_id")["stop_sequence"]
    return pd.DataFrame(
        {
            "trip_id": s["trip_id"].to_numpy(),
            "stop_sequence": s["stop_sequence"].to_numpy("int64"),
            "stop_id": s["stop_id"].to_numpy(),
            "prev_sequence": grouped.shift(1).to_numpy("float64"),
            "is_first": (grouped.cumcount() == 0).to_numpy(),
            "is_last": (grouped.cumcount(ascending=False) == 0).to_numpy(),
        }
    )
