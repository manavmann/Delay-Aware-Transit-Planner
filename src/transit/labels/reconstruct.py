"""Rebuild observed stop arrivals (the arrivals table) from the logged GTFS-Realtime polls.

For one service date (America/Vancouver), every stop event is keyed by
(trip_id, start_date, stop_sequence), with stop_sequence matched against stop_times.txt of the
static GTFS version in effect that day (the newest saved on or before it). The observed arrival is
the predicted time from the last poll in which the stop was still listed as upcoming. A stop is
only labelled once it is resolved: a later trip_updates poll no longer lists it, or a vehicle
position shows the bus at or past it.

Rows are removed by these rules, in this order, and each count is reported:
  missing_stop_sequence listed with no stop_sequence, so it cannot be keyed (one row per distinct
                        trip_id and stop_id, unless that stop is also listed with a sequence)
  unknown_trip          trip_id not in the static schedule
  unknown_stop_sequence stop_sequence not in stop_times.txt for that trip
  trip_origin           the trip's first scheduled stop (lowest stop_sequence in stop_times.txt):
                        before departure the feed repeats the schedule there, so about half of
                        these read exactly 0 s and do not reflect the actual departure
  canceled_or_skipped  stop (or whole trip) CANCELED or SKIPPED in its last listing
  polling_gap           a gap over 10 min between polls overlaps the trip's active window: its
                        scheduled start minus 10 min to its scheduled end plus 30 min (the
                        01:00-05:00 blackout counts only if it falls inside that window)
  unresolved            never resolved (e.g. polling stopped), or no usable time at all

A stop is resolved by trip_updates when a later poll no longer lists it and either that poll came
within 10 min of its last listing or its last listed arrival time had already passed. A trip the
feed keeps listing after it finished (common in the evening, often until the last poll before the
blackout) therefore keeps its labels, while a stop still upcoming when polling stopped stays
unresolved.

When the whole trip disappears from the feed (the stop was listed in the trip's last listing),
its remaining (still upcoming) stops are resolved with their last listed prediction only if
polling went on (the next poll came within 10 min, so not the blackout or a polling gap) and that
prediction was at most VANISH_MAX_AHEAD_S (10 min) after the poll that last listed it: the bus was
about to get there. A trip that vanishes mid-route with predictions further ahead leaves them
unresolved. A stop whose prediction was already in the past at that listing is not remaining and
stays resolved as above. (A CANCELED trip's stops are removed by canceled_or_skipped either way.)

The trip_updates feed never lists a trip's last scheduled stop (checked on the raw feed for
2026-11-24: no trip lists its final stop_id), so its label can only come from vehicle positions:
a trip whose vehicle is seen STOPPED_AT its last scheduled stop_sequence gets that stop as an
extra event, labelled by the vehicle-position fallback (report.last_stop_vp counts them).
  delay_outlier         delay below -600 s or above +3600 s

Poll times come from the trip_updates part files only: the logger writes no part for a feed whose
header did not change, so a vehicle_positions poll alone does not show that a stop dropped out.

Run with: python scripts/build_labels.py --start YYYY-MM-DD --end YYYY-MM-DD
"""

from __future__ import annotations

import functools
import logging
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from transit.gtfs.static import latest_version
from transit.logger.poll import FEED_SCHEMAS, read_parsed
from transit.planner.graph import parse_gtfs_time
from transit.schemas import ARRIVALS_SCHEMA

log = logging.getLogger("transit.labels.reconstruct")

VANCOUVER = ZoneInfo("America/Vancouver")
MAX_GAP_S = 600
MIN_DELAY_S = -600
MAX_DELAY_S = 3600
# A trip counts as active (for polling_gap) from this long before its first scheduled arrival
# to this long after its last one.
ACTIVE_BEFORE_S = 600
ACTIVE_AFTER_S = 1800
# Vehicle positions for a trip_id are only used this close to the trip's trip_updates window,
# so the same trip_id on another service date is never mixed in.
VP_WINDOW_S = 3600
# A vanished trip's remaining stops are resolved only if predicted this close after the last poll.
VANISH_MAX_AHEAD_S = 600
DROPPED_STATUSES = frozenset({"CANCELED", "SKIPPED"})
RULES = (
    "missing_stop_sequence",
    "unknown_trip",
    "unknown_stop_sequence",
    "trip_origin",
    "canceled_or_skipped",
    "polling_gap",
    "unresolved",
    "delay_outlier",
)
DAY_MS = 86_400_000


@dataclass
class DayReport:
    """Cleaning counts and cross-check results for one service date."""

    service_date: date
    static_version: str | None = None
    reconstructed: int = 0
    removed: dict[str, int] = field(default_factory=lambda: dict.fromkeys(RULES, 0))
    final: int = 0
    # |trip-update label - vp_arrival_utc| in seconds, for kept trip_update rows that have both.
    vp_abs_diff_s: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Last scheduled stops added because a vehicle was seen STOPPED_AT them (never listed in
    # trip_updates); included in reconstructed.
    last_stop_vp: int = 0


def cross_check_stats(diffs: np.ndarray) -> tuple[int, float | None, float | None]:
    """Return (n, median, 90th percentile) of absolute differences in seconds."""
    if len(diffs) == 0:
        return 0, None, None
    return len(diffs), float(np.median(diffs)), float(np.percentile(diffs, 90))


def service_day_start_ms(service_date: date) -> int:
    """Return GTFS time zero for a service date ("noon minus 12 h", local) as UTC milliseconds."""
    noon = datetime(service_date.year, service_date.month, service_date.day, 12, tzinfo=VANCOUVER)
    return int((noon - timedelta(hours=12)).timestamp() * 1000)


@functools.lru_cache(maxsize=2)
def _load_schedule_cached(zip_path: str) -> pd.DataFrame:
    """Read stop_times.txt and trips.txt from a GTFS zip (cached; callers must not modify it)."""
    wanted = {"trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"}
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("stop_times.txt") as f:
            stop_times = pd.read_csv(f, dtype=str, usecols=lambda c: c.strip() in wanted)
        with archive.open("trips.txt") as f:
            trips = pd.read_csv(
                f, dtype=str, usecols=lambda c: c.strip() in {"trip_id", "route_id"}
            )
    stop_times.columns = [c.strip() for c in stop_times.columns]
    trips.columns = [c.strip() for c in trips.columns]
    arrival = stop_times["arrival_time"]
    if "departure_time" in stop_times:
        arrival = arrival.fillna(stop_times["departure_time"])
    stop_times = stop_times.assign(arrival_time=arrival).dropna(
        subset=["trip_id", "stop_sequence", "arrival_time"]
    )
    schedule = pd.DataFrame(
        {
            "trip_id": stop_times["trip_id"].to_numpy(),
            "stop_sequence": stop_times["stop_sequence"].astype("int64").to_numpy(),
            "stop_id": stop_times["stop_id"].to_numpy(),
            "arrival_s": (
                parse_gtfs_time(stop_times["arrival_time"])
                if len(stop_times)
                else np.empty(0, dtype=np.int64)
            ),
        }
    )
    return schedule.merge(trips.dropna().drop_duplicates("trip_id"), on="trip_id", how="left")


def load_schedule(zip_path: Path) -> pd.DataFrame:
    """Return trip_id, stop_sequence, stop_id, arrival_s (seconds after GTFS time zero), route_id.

    arrival_time falls back to departure_time when it is blank. Times past 24:00 stay as they are
    (25:10:00 is 90600 s), so they land on the next calendar day of the same service date.
    """
    return _load_schedule_cached(str(Path(zip_path).resolve()))


def read_source(raw_dir: Path, utc_day: date) -> str | None:
    """Return the realtime source(s) listed in raw_dir/<UTC date>/SOURCE.txt, joined with "+"."""
    path = Path(raw_dir) / utc_day.isoformat() / "SOURCE.txt"
    if not path.is_file():
        return None
    names = path.read_text(encoding="utf-8").split()
    return "+".join(names) if names else None


def load_polls(parsed_dir: Path, service_date: date, feed: str) -> pa.Table:
    """Load a feed's parsed parts for the UTC dates a service date can span (that day and next)."""
    tables = []
    for day in (service_date, service_date + timedelta(days=1)):
        if (Path(parsed_dir) / day.isoformat() / feed).is_dir():
            tables.append(read_parsed(parsed_dir, day, feed))
    return pa.concat_tables(tables) if tables else FEED_SCHEMAS[feed].empty_table()


def _frame(table: pa.Table) -> pd.DataFrame:
    """Convert a parsed feed table to pandas, with timestamps as UTC milliseconds (NaN if null)."""
    columns = {}
    for name in table.column_names:
        column = table[name]
        if pa.types.is_timestamp(column.type):
            ms = pc.cast(column, pa.int64())
            columns[name] = ms.to_numpy(zero_copy_only=False).astype("float64")
        else:
            columns[name] = column.to_numpy(zero_copy_only=False)
    return pd.DataFrame(columns)


def _strings(values) -> pa.Array:
    """Turn a sequence of strings (None or NaN = null) into a pyarrow string array."""
    return pa.array(pd.Series(values, dtype=object).to_numpy(), pa.string(), from_pandas=True)


def _gap_flags(poll_ms: np.ndarray, start_ms: np.ndarray, end_ms: np.ndarray) -> np.ndarray:
    """True per trip when a gap over MAX_GAP_S between consecutive polls overlaps the trip's
    active window [start_ms, end_ms] (NaN windows are never flagged)."""
    flags = np.zeros(len(start_ms), dtype=bool)
    if len(poll_ms) < 2:
        return flags
    big = np.flatnonzero(np.diff(poll_ms) > MAX_GAP_S * 1000)
    if len(big) == 0:
        return flags
    gap_start, gap_end = poll_ms[big], poll_ms[big + 1]
    ok = ~(np.isnan(start_ms) | np.isnan(end_ms))
    # Gaps are sorted and disjoint: the first gap ending after the window starts is the only one
    # that can overlap it.
    i = np.searchsorted(gap_end, start_ms[ok], side="right")
    inside = i < len(gap_end)
    hit = np.zeros(ok.sum(), dtype=bool)
    hit[inside] = gap_start[i[inside]] < end_ms[ok][inside]
    flags[ok] = hit
    return flags


def _vehicle_arrivals(events: pd.DataFrame, vp: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """Return, per event, vehicle-position times in UTC ms (NaN when there is none).

    vp_arrival: first position at or past the stop (STOPPED_AT it, or current_stop_sequence
    beyond it). Once past a stop the bus counts as past it, even if a later position looks behind.
    stopped / stopped_poll: first position STOPPED_AT exactly that stop, and its poll time.
    """
    n = len(events)
    vp_arrival = np.full(n, np.nan)
    stopped = np.full(n, np.nan)
    stopped_poll = np.full(n, np.nan)
    if vp.empty or n == 0:
        return vp_arrival, stopped, stopped_poll
    vp = vp.sort_values(["trip_id", "poll_time_utc"], kind="stable")
    seq = vp["current_stop_sequence"].to_numpy("float64")
    at_stop = vp["current_status"].to_numpy() == "STOPPED_AT"
    vp = vp.assign(reached=np.where(at_stop, seq, seq - 0.5))
    vp["reached_max"] = vp.groupby("trip_id")["reached"].cummax()
    by_trip = {
        trip: (g["reached_max"].to_numpy(), g["obs_ms"].to_numpy())
        for trip, g in vp.groupby("trip_id", sort=False)
    }
    event_seq = events["stop_sequence"].to_numpy("float64")
    for trip, idx in events.groupby("trip_id", sort=False).indices.items():
        if trip not in by_trip:
            continue
        reached, obs = by_trip[trip]
        pos = np.searchsorted(reached, event_seq[idx], side="left")
        ok = pos < len(reached)
        vp_arrival[idx[ok]] = obs[pos[ok]]

    first_stop = (
        vp[at_stop]
        .groupby(["trip_id", "current_stop_sequence"], sort=False)
        .first()[["obs_ms", "poll_time_utc"]]
    )
    keys = pd.MultiIndex.from_arrays([events["trip_id"], events["stop_sequence"]])
    matched = first_stop.reindex(keys)
    stopped[:] = matched["obs_ms"].to_numpy("float64")
    stopped_poll[:] = matched["poll_time_utc"].to_numpy("float64")
    return vp_arrival, stopped, stopped_poll


def _last_stop_events(
    events: pd.DataFrame, tu: pd.DataFrame, vp: pd.DataFrame, schedule: pd.DataFrame
) -> pd.DataFrame:
    """Return extra events for trips' last scheduled stops that trip_updates never listed but a
    vehicle was seen STOPPED_AT. They carry no prediction (the vehicle-position fallback labels
    them) and the trip's latest schedule_relationship (so a CANCELED trip stays removed)."""
    if vp.empty or events.empty:
        return events.iloc[0:0]
    last_seq = schedule.groupby("trip_id")["stop_sequence"].max()
    stopped = vp[vp["current_status"].to_numpy() == "STOPPED_AT"]
    stopped = stopped[
        stopped["current_stop_sequence"].to_numpy("float64")
        == stopped["trip_id"].map(last_seq).to_numpy("float64")
    ]
    trips = set(stopped["trip_id"]) - set(
        events.loc[
            events["stop_sequence"].to_numpy("float64")
            == events["trip_id"].map(last_seq).to_numpy("float64"),
            "trip_id",
        ]
    )
    if not trips:
        return events.iloc[0:0]
    latest = tu[tu["trip_id"].isin(trips)].sort_values("poll_time_utc").groupby("trip_id").tail(1)
    extra = latest.assign(
        stop_sequence=latest["trip_id"].map(last_seq).astype("int64"),
        stop_id=None,
        poll_time_utc=np.nan,
        predicted_arrival_utc=np.nan,
        delay_s=np.nan,
        time_source=None,
    )
    return extra[events.columns].reset_index(drop=True)


def _count_missing_sequence(tu: pd.DataFrame) -> int:
    """Count stop events listed only without a stop_sequence.

    Each distinct (trip_id, stop_id) among rows with no stop_sequence counts once, unless the
    same trip and stop is also listed with a sequence (then it is already a keyed event).
    """
    missing = tu["stop_sequence"].isna()
    if not missing.any():
        return 0
    pairs = tu[["trip_id", "stop_id"]].fillna({"stop_id": ""})
    keyed = set(map(tuple, pairs[~missing].to_numpy()))
    unkeyed = set(map(tuple, pairs[missing].to_numpy()))
    return len(unkeyed - keyed)


def _timestamps(ms: np.ndarray) -> pa.Array:
    """Turn UTC milliseconds (NaN = null) into a timestamp[ms, UTC] array."""
    mask = np.isnan(ms)
    values = pa.array(np.where(mask, 0, ms).astype("int64"), mask=mask)
    return values.cast(ARRIVALS_SCHEMA.field("observed_arrival_utc").type)


def reconstruct(
    trip_updates: pa.Table,
    vehicle_positions: pa.Table,
    schedule: pd.DataFrame,
    service_date: date,
    sources: dict[date, str | None] | None = None,
) -> tuple[pa.Table, DayReport]:
    """Build the arrivals rows for one service date from parsed polls and its static schedule.

    trip_updates and vehicle_positions are parsed feed tables (FEED_SCHEMAS) covering the UTC
    dates the service date spans. schedule comes from load_schedule. sources maps a UTC date to
    the realtime source that day. Returns the table (ARRIVALS_SCHEMA) and the cleaning report.
    """
    report = DayReport(service_date=service_date)
    sources = sources or {}
    tu = _frame(trip_updates)
    poll_ms = np.unique(tu["poll_time_utc"].to_numpy("float64"))
    tu = tu[tu["start_date"] == service_date.strftime("%Y%m%d")]
    tu = tu.dropna(subset=["trip_id"])
    report.removed["missing_stop_sequence"] = _count_missing_sequence(tu)
    tu = tu.dropna(subset=["stop_sequence"])
    tu = tu.assign(stop_sequence=tu["stop_sequence"].astype("int64"))
    tu = tu.sort_values(["trip_id", "stop_sequence", "poll_time_utc"], kind="stable")
    # The last listing of each stop as upcoming carries the label.
    events = tu.groupby(["trip_id", "stop_sequence"], sort=False).tail(1).reset_index(drop=True)
    if events.empty:
        report.reconstructed = report.removed["missing_stop_sequence"]
        return ARRIVALS_SCHEMA.empty_table(), report

    windows = tu.groupby("trip_id")["poll_time_utc"].agg(first_ms="min", last_ms="max")
    vp = _frame(vehicle_positions)
    vp = vp[vp["trip_id"].isin(set(windows.index)) & vp["current_stop_sequence"].notna()]
    vp = vp.merge(windows[["first_ms", "last_ms"]], left_on="trip_id", right_index=True)
    window_ms = VP_WINDOW_S * 1000
    vp = vp[
        (vp["poll_time_utc"] >= vp["first_ms"] - window_ms)
        & (vp["poll_time_utc"] <= vp["last_ms"] + window_ms)
    ]
    vp = vp.assign(obs_ms=vp["timestamp_utc"].fillna(vp["poll_time_utc"]))
    extra = _last_stop_events(events, tu, vp, schedule)
    report.last_stop_vp = len(extra)
    events = pd.concat([events, extra], ignore_index=True) if len(extra) else events
    report.reconstructed = len(events) + report.removed["missing_stop_sequence"]

    trip_schedule = schedule[schedule["trip_id"].isin(set(events["trip_id"]))]
    origin_seq = trip_schedule.groupby("trip_id")["stop_sequence"].min()
    span = trip_schedule.groupby("trip_id")["arrival_s"].agg(["min", "max"]).reindex(windows.index)
    day_ms = service_day_start_ms(service_date)
    windows["gap"] = _gap_flags(
        poll_ms,
        (day_ms + (span["min"].to_numpy("float64") - ACTIVE_BEFORE_S) * 1000),
        (day_ms + (span["max"].to_numpy("float64") + ACTIVE_AFTER_S) * 1000),
    )
    events = events.merge(windows, left_on="trip_id", right_index=True, how="left")
    events = events.merge(
        trip_schedule.rename(columns={"stop_id": "sched_stop_id", "route_id": "sched_route_id"}),
        on=["trip_id", "stop_sequence"],
        how="left",
    )

    vp_arrival, stopped, stopped_poll = _vehicle_arrivals(events, vp)

    last_poll = events["poll_time_utc"].to_numpy("float64")
    predicted = events["predicted_arrival_utc"].to_numpy("float64")
    later = np.searchsorted(poll_ms, last_poll, side="right")
    next_poll = poll_ms[np.minimum(later, len(poll_ms) - 1)]
    prompt = next_poll - last_poll <= MAX_GAP_S * 1000
    # The drop-out was seen promptly, or the stop was already in the past at its last listing.
    seen_gone = (later < len(poll_ms)) & (prompt | (predicted <= last_poll))
    # The whole trip vanished at this stop's last listing. A stop already in the past then is
    # resolved as before (that keeps trips listed after they finished, up to the blackout); one
    # still upcoming only if polling went on and the bus was predicted there within
    # VANISH_MAX_AHEAD_S of that poll.
    vanished = last_poll == events["last_ms"].to_numpy("float64")
    near = predicted - last_poll <= VANISH_MAX_AHEAD_S * 1000
    passed = predicted <= last_poll
    seen_gone = np.where(vanished, (later < len(poll_ms)) & (passed | (prompt & near)), seen_gone)
    resolved = seen_gone | ~np.isnan(vp_arrival)
    tu_label = resolved & ~np.isnan(predicted)
    vp_label = ~tu_label & ~np.isnan(stopped)
    observed = np.where(tu_label, predicted, np.where(vp_label, stopped, np.nan))
    used_poll = np.where(tu_label, last_poll, stopped_poll)
    scheduled = service_day_start_ms(service_date) + events["arrival_s"].to_numpy("float64") * 1000
    delay_s = np.round((observed - scheduled) / 1000)

    known_trips = set(schedule["trip_id"])
    rule_masks = {
        "unknown_trip": ~events["trip_id"].isin(known_trips).to_numpy(),
        "unknown_stop_sequence": events["arrival_s"].isna().to_numpy(),
        "trip_origin": (
            events["stop_sequence"].to_numpy("float64")
            == events["trip_id"].map(origin_seq).to_numpy("float64")
        ),
        "canceled_or_skipped": events["schedule_relationship"].isin(DROPPED_STATUSES).to_numpy(),
        "polling_gap": events["gap"].to_numpy(bool),
        "unresolved": ~(tu_label | vp_label),
        "delay_outlier": (delay_s < MIN_DELAY_S) | (delay_s > MAX_DELAY_S),
    }
    keep = np.ones(len(events), dtype=bool)
    for rule in rule_masks:  # missing_stop_sequence was counted before keying
        removed = rule_masks[rule] & keep
        report.removed[rule] = int(removed.sum())
        keep &= ~removed
    report.final = int(keep.sum())
    for rule in RULES:
        log.info("%s: %s removed %d rows", service_date, rule, report.removed[rule])

    kept = events[keep]
    k_tu, k_observed, k_vp = tu_label[keep], observed[keep], vp_arrival[keep]
    has_both = k_tu & ~np.isnan(k_vp)
    report.vp_abs_diff_s = np.abs(k_observed[has_both] - k_vp[has_both]) / 1000

    k_used = used_poll[keep]
    utc_days = (k_used // DAY_MS).astype("int64")
    epoch = date(1970, 1, 1)
    source_by_day = {d: sources.get(epoch + timedelta(days=int(d))) for d in np.unique(utc_days)}
    route_id = kept["sched_route_id"].where(kept["sched_route_id"].notna(), kept["route_id"])
    table = pa.table(
        {
            "trip_id": _strings(kept["trip_id"]),
            "route_id": _strings(route_id),
            "stop_id": _strings(kept["sched_stop_id"]),
            "stop_sequence": pa.array(kept["stop_sequence"].to_numpy(), pa.int32()),
            "service_date": pa.array([service_date] * len(kept), pa.date32()),
            "scheduled_arrival_utc": _timestamps(scheduled[keep]),
            "observed_arrival_utc": _timestamps(k_observed),
            "delay_s": pa.array(delay_s[keep].astype("int64"), pa.int32()),
            "label_source": _strings(np.where(k_tu, "trip_update", "vehicle_position")),
            "label_age_s": pa.array(
                np.round((k_observed - k_used) / 1000).astype("int64"), pa.int32()
            ),
            "vp_arrival_utc": _timestamps(k_vp),
            "time_source": _strings(kept["time_source"].where(k_tu, None)),
            "source": _strings([source_by_day[d] for d in utc_days]),
        },
        schema=ARRIVALS_SCHEMA,
    )
    return table.sort_by([("trip_id", "ascending"), ("stop_sequence", "ascending")]), report


def build_day(
    service_date: date, parsed_dir: Path, raw_dir: Path, static_dir: Path, labels_dir: Path
) -> tuple[Path | None, DayReport]:
    """Reconstruct one service date and write labels_dir/<service_date>.parquet.

    Returns (path, report); path is None when there were no trip_updates for the date. Raises
    FileNotFoundError when no static GTFS version was saved on or before the date.
    """
    zip_path = latest_version(static_dir, service_date)
    if zip_path is None:
        raise FileNotFoundError(f"no static GTFS saved on or before {service_date} in {static_dir}")
    days = (service_date, service_date + timedelta(days=1))
    table, report = reconstruct(
        load_polls(parsed_dir, service_date, "trip_updates"),
        load_polls(parsed_dir, service_date, "vehicle_positions"),
        load_schedule(zip_path),
        service_date,
        {day: read_source(raw_dir, day) for day in days},
    )
    report.static_version = zip_path.parent.name
    if report.reconstructed == 0:
        return None, report
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    path = labels_dir / f"{service_date.isoformat()}.parquet"
    tmp = labels_dir / f".{path.name}.tmp"
    pq.write_table(table, tmp)
    tmp.replace(path)
    return path, report
