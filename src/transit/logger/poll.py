"""Poll the TransLink GTFS-Realtime feeds and save the raw bytes (Milestone 1 skeleton).

The feeds come from the source set by `source:` in configs/routes.yaml: TransLink's API directly,
or Transitland's cached snapshot of the same feeds. Only the download differs; saving and parsing
are the same for both.

Run with `python -m transit.logger.poll --dry-run --max-ticks 3 --interval 2`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import requests
import yaml
from dotenv import load_dotenv
from google.transit import gtfs_realtime_pb2

from transit.gtfs.static import (
    StaticIndex,
    download_static,
    latest_version,
    load_static_index,
    version_path,
)
from transit.schemas import UTC_TIMESTAMP

# A fixed name, because this module's __name__ is "__main__" under `python -m`.
log = logging.getLogger("transit.logger.poll")

# Project rule: never poll faster than this against the real API.
MIN_REAL_INTERVAL_S = 150

# The key was rejected: retrying cannot help, so these are never retried.
AUTH_STATUSES = (401, 403)
# Per realtime source: the .env variable that holds the key, where the key goes in the request,
# and the HTTP statuses that retrying cannot fix, with what each one means.
SOURCES = {
    "translink": {
        "key_env": "TRANSLINK_API_KEY",
        "key_in": "query",
        "no_retry": {401: "key rejected", 403: "key rejected"},
    },
    "transitland": {
        "key_env": "TRANSITLAND_API_KEY",
        "key_in": "header",
        "no_retry": {
            401: "key, plan or feed license does not allow realtime download",
            403: "key, plan or feed license does not allow realtime download",
            404: "no cached realtime snapshot for this feed",
        },
    },
}
# Used when the transitland: block in configs/routes.yaml leaves a cap out.
TRANSITLAND_DEFAULT_CAP = 990
# After this many ticks in a row where every feed was rejected, back off for AUTH_FAIL_SLEEP_S.
AUTH_FAIL_TICKS = 3
AUTH_FAIL_SLEEP_S = 3600
# After BUDGET_STOP, resume at this local time (hour, minute) on the next day.
BUDGET_RESUME_LOCAL = (0, 5)


class BudgetExhausted(Exception):
    """The daily request count has reached the safety cap."""


class MonthlyCapReached(BudgetExhausted):
    """The calendar-month request count has reached the source's monthly_cap."""


class FeedError(Exception):
    """All attempts to fetch a feed failed. The message never contains the API key."""


class AuthError(FeedError):
    """The API rejected the key with HTTP 401 or 403. Never retried."""


def find_repo_root(start: Path | None = None) -> Path:
    """Return the nearest parent directory that contains configs/routes.yaml."""
    start = (start or Path(__file__)).resolve()
    for parent in start.parents:
        if (parent / "configs" / "routes.yaml").is_file():
            return parent
    raise FileNotFoundError(f"configs/routes.yaml not found above {start}")


def load_config(root: Path) -> dict:
    """Load configs/routes.yaml from the repo root."""
    return yaml.safe_load((root / "configs" / "routes.yaml").read_text(encoding="utf-8"))


def source_settings(cfg: dict, source: str | None = None) -> dict:
    """Return the settings of a realtime source (default: the config's `source:`, else translink).

    Keys: name, feeds, daily_cap, safety_cap, counter_file, key_env, key_in, no_retry, and for
    sources with a monthly quota also monthly_cap and monthly_counter_file. TransLink uses the
    `api:` block and paths.counter_file; Transitland uses the `transitland:` block. Each source
    has its own request counter files.
    """
    name = source or cfg.get("source", "translink")
    if name not in SOURCES:
        raise ValueError(f"unknown realtime source {name!r}; expected one of {sorted(SOURCES)}")
    if name == "translink":
        block = {**cfg["api"], "counter_file": cfg["paths"]["counter_file"]}
    else:
        defaults = {"daily_cap": TRANSITLAND_DEFAULT_CAP, "safety_cap": TRANSITLAND_DEFAULT_CAP}
        block = {**defaults, **cfg[name]}
    return {"name": name, **SOURCES[name], **block}


def in_service(now_local: datetime, start_hour: int = 5, end_hour: int = 1) -> bool:
    """Return False during the local blackout [end_hour:00, start_hour:00), otherwise True."""
    return not end_hour <= now_local.hour < start_hour


def _seconds_between(now_local: datetime, target: datetime) -> float:
    """Return the real seconds from now_local to target (same tzinfo), correct across DST."""
    if now_local.tzinfo is None:
        return (target - now_local).total_seconds()
    # Subtracting datetimes that share a tzinfo ignores DST, so compare them in UTC.
    return (target.astimezone(timezone.utc) - now_local.astimezone(timezone.utc)).total_seconds()


def seconds_until_service(now_local: datetime, start_hour: int = 5) -> float:
    """Return the real seconds until the next start_hour:00 local, correct across DST changes."""
    target = now_local.replace(hour=start_hour, minute=0, second=0, microsecond=0, fold=0)
    if target <= now_local:
        target += timedelta(days=1)
    return _seconds_between(now_local, target)


def seconds_until_next_day(now_local: datetime, hour: int = 0, minute: int = 5) -> float:
    """Return the real seconds until hour:minute local on the next calendar day."""
    target = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0, fold=0)
    return _seconds_between(now_local, target + timedelta(days=1))


def seconds_until_next_month(now_local: datetime, hour: int = 0, minute: int = 5) -> float:
    """Return the real seconds until hour:minute local on the 1st of the next calendar month."""
    first = now_local.replace(day=1, hour=hour, minute=minute, second=0, microsecond=0, fold=0)
    year, month = (first.year + 1, 1) if first.month == 12 else (first.year, first.month + 1)
    return _seconds_between(now_local, first.replace(year=year, month=month))


def notify(message: str, webhook_url: str | None) -> None:
    """Post message to a Discord webhook if one is set. A failure is logged without the URL."""
    if not webhook_url:
        return
    try:
        content = mask_secrets(message, _env_secrets())
        response = requests.post(webhook_url, json={"content": content}, timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        # str(exc) can quote the webhook URL, which is a secret. Keep only the type name.
        log.warning("Discord post failed (%s)", type(exc).__name__)


def check_interval(interval_s: float, dry_run: bool) -> None:
    """Raise ValueError if the interval is not positive, or too fast for a real run."""
    if interval_s <= 0:
        raise ValueError(f"interval must be positive, got {interval_s}")
    if not dry_run and interval_s < MIN_REAL_INTERVAL_S:
        raise ValueError(
            f"interval {interval_s} s is below {MIN_REAL_INTERVAL_S} s; only --dry-run may do that"
        )


class Counter:
    """Per-local-date request count, persisted as JSON so it survives restarts."""

    def __init__(self, path: Path, clock: Callable[[], datetime]) -> None:
        """Load the saved count from path; clock must return the current local time."""
        self.path = Path(path)
        self.clock = clock
        self._date = self._today()
        self._count = 0
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self._date, self._count = saved["date"], int(saved["count"])

    def _today(self) -> str:
        """Return the current local date as an ISO string."""
        return self.clock().date().isoformat()

    def _roll_date(self) -> None:
        """Reset the count if the local date has changed."""
        today = self._today()
        if today != self._date:
            self._date, self._count = today, 0

    @property
    def count(self) -> int:
        """Return the number of requests made so far on the current local date."""
        self._roll_date()
        return self._count

    def increment(self) -> int:
        """Add one request, save it atomically, and return the new count."""
        self._roll_date()
        self._count += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"date": self._date, "count": self._count}), encoding="utf-8")
        tmp.replace(self.path)
        return self._count


class MonthlyCounter(Counter):
    """Per-local-calendar-month request count (saved with "date" as YYYY-MM)."""

    def _today(self) -> str:
        """Return the current local calendar month as YYYY-MM."""
        return self.clock().strftime("%Y-%m")


def request_feed(
    feed: str,
    url: str,
    api_key: str | None,
    counter: Counter,
    *,
    safety_cap: int,
    timeout_s: float = 20,
    retries: int = 2,
    dry_run: bool = False,
    key_in: str = "query",
    no_retry: dict[int, str] | None = None,
    monthly: Counter | None = None,
    monthly_cap: int | None = None,
) -> bytes:
    """Fetch a feed in up to 1+retries attempts, counting every attempt against the budget.

    Raises BudgetExhausted when the count is at safety_cap, and FeedError if every attempt fails.
    With a monthly counter, every attempt also counts there, and MonthlyCapReached is raised when
    it is at monthly_cap (checked before the daily cap).
    The key goes in the `apikey` query parameter, or the `apikey` header when key_in is "header".
    A status in no_retry (default: TransLink's 401/403) raises at once, after counting only that
    one request: AuthError for 401/403, FeedError otherwise, with the status's meaning.
    In dry-run mode there is no network call and fake bytes are returned.
    """
    no_retry = SOURCES["translink"]["no_retry"] if no_retry is None else no_retry
    key = {"apikey": api_key}
    auth = {"headers": key} if key_in == "header" else {"params": key}
    error = "no attempts made"
    for _ in range(1 + retries):
        if monthly is not None and monthly.count >= monthly_cap:
            raise MonthlyCapReached(
                f"{monthly.count} requests this month, monthly cap is {monthly_cap}"
            )
        if counter.count >= safety_cap:
            raise BudgetExhausted(f"{counter.count} requests today, safety cap is {safety_cap}")
        counter.increment()
        if monthly is not None:
            monthly.increment()
        if dry_run:
            return f"DRY_RUN_FAKE_FEED {feed}".encode()
        try:
            response = requests.get(url, **auth, timeout=timeout_s)
        except requests.RequestException as exc:
            # str(exc) can include the full URL, and so the API key. Keep only the type name.
            error = type(exc).__name__
            continue
        if response.status_code == 200:
            return response.content
        status = response.status_code
        if status in no_retry:
            error_type = AuthError if status in AUTH_STATUSES else FeedError
            raise error_type(f"HTTP {status} ({no_retry[status]}, not retried)")
        error = f"HTTP {response.status_code}"
    raise FeedError(f"{error} after {1 + retries} attempts")


def save_raw(raw: bytes, feed: str, raw_dir: Path, now_utc: datetime | None = None) -> Path:
    """Gzip raw bytes to raw_dir/YYYY-MM-DD/<feed>_HHMMSS.pb.gz, using UTC for both names."""
    now_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    path = Path(raw_dir) / now_utc.strftime("%Y-%m-%d") / f"{feed}_{now_utc:%H%M%S}.pb.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(raw))
    return path


def record_source(day_dir: Path, source: str) -> Path:
    """List the realtime source in day_dir/SOURCE.txt (one name per line), once per source."""
    path = Path(day_dir) / "SOURCE.txt"
    names = path.read_text(encoding="utf-8").split() if path.exists() else []
    if source not in names:
        path.write_text("".join(f"{name}\n" for name in [*names, source]), encoding="utf-8")
    return path


# Logger-internal tables (not team handoff contracts, so they live here, not in schemas.py).
TRIP_UPDATE_SCHEMA = pa.schema(
    [
        ("poll_time_utc", UTC_TIMESTAMP),
        ("feed_time_utc", UTC_TIMESTAMP),
        ("trip_id", pa.string()),
        ("route_id", pa.string()),
        ("start_date", pa.string()),
        ("stop_id", pa.string()),
        ("stop_sequence", pa.int32()),
        ("predicted_arrival_utc", UTC_TIMESTAMP),
        ("delay_s", pa.int32()),
        ("time_source", pa.string()),  # "arrival", "departure" (fallback), or null
        ("schedule_relationship", pa.string()),
    ]
)

VEHICLE_POSITION_SCHEMA = pa.schema(
    [
        ("poll_time_utc", UTC_TIMESTAMP),
        ("vehicle_id", pa.string()),
        ("trip_id", pa.string()),
        ("route_id", pa.string()),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
        ("current_stop_sequence", pa.int32()),
        ("current_status", pa.string()),
        ("timestamp_utc", UTC_TIMESTAMP),
    ]
)

FEED_SCHEMAS = {"trip_updates": TRIP_UPDATE_SCHEMA, "vehicle_positions": VEHICLE_POSITION_SCHEMA}


class LastFeedTimes:
    """Last saved header timestamp per feed, persisted as JSON so it survives restarts."""

    def __init__(self, path: Path) -> None:
        """Load the saved timestamps from path, if it exists."""
        self.path = Path(path)
        self._times: dict[str, int] = {}
        if self.path.exists():
            self._times = json.loads(self.path.read_text(encoding="utf-8"))

    def get(self, feed: str) -> int | None:
        """Return the last saved POSIX header timestamp for feed, or None."""
        return self._times.get(feed)

    def set(self, feed: str, timestamp: int) -> None:
        """Record a header timestamp for feed and save the file atomically."""
        self._times[feed] = int(timestamp)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self._times), encoding="utf-8")
        tmp.replace(self.path)


@dataclass
class ParseContext:
    """Everything parse_feed needs besides the raw bytes."""

    static: StaticIndex | None
    target_route_ids: set[str]
    feed_times: LastFeedTimes
    parsed_dir: Path
    static_checked_on: date | None = None  # local date of the last static GTFS check


@dataclass
class ParseResult:
    """What one parse_feed call did."""

    rows: list[dict] = field(default_factory=list)
    unknown_trips: set[str] = field(default_factory=set)
    duplicate: bool = False
    path: Path | None = None


def _utc(posix_s: int) -> datetime | None:
    """Convert a POSIX timestamp to an aware UTC datetime; 0 (unset) becomes None."""
    return datetime.fromtimestamp(posix_s, timezone.utc) if posix_s else None


def _optional(message, name: str):
    """Return a proto2 optional field's value, or None when it is not set."""
    return getattr(message, name) if message.HasField(name) else None


def stop_event(stop) -> tuple[str | None, object | None]:
    """Return the arrival StopTimeEvent if it has a time or delay, else the departure, else None.

    The result is (source, event), with source "arrival", "departure" or None.
    """
    for name in ("arrival", "departure"):
        if stop.HasField(name):
            event = getattr(stop, name)
            if event.HasField("time") or event.HasField("delay"):
                return name, event
    return None, None


def resolve_route(trip, static: StaticIndex, unknown: set[str]) -> str | None:
    """Return the trip's route_id, falling back to trips.txt; add unmatched trip_ids to unknown."""
    if trip.trip_id and trip.trip_id not in static.route_by_trip:
        unknown.add(trip.trip_id)
    return trip.route_id or static.route_by_trip.get(trip.trip_id)


def trip_update_rows(
    message, poll_time_utc: datetime, ctx: ParseContext, unknown: set[str]
) -> list[dict]:
    """Return one row per stop_time_update on target routes, sorted by stop_sequence per trip."""
    stu_type = gtfs_realtime_pb2.TripUpdate.StopTimeUpdate
    trip_type = gtfs_realtime_pb2.TripDescriptor
    feed_time = _utc(message.header.timestamp)
    rows = []
    for entity in message.entity:
        if not entity.HasField("trip_update"):
            continue
        update = entity.trip_update
        route_id = resolve_route(update.trip, ctx.static, unknown)
        if route_id not in ctx.target_route_ids:
            continue
        canceled = update.trip.schedule_relationship == trip_type.CANCELED
        # TransLink does not always send stops in order; stops without a sequence go last.
        stops = sorted(
            update.stop_time_update,
            key=lambda s: (not s.HasField("stop_sequence"), s.stop_sequence),
        )
        for stop in stops:
            source, event = stop_event(stop)
            rows.append(
                {
                    "poll_time_utc": poll_time_utc,
                    "feed_time_utc": feed_time,
                    "trip_id": update.trip.trip_id or None,
                    "route_id": route_id,
                    "start_date": update.trip.start_date or None,
                    "stop_id": stop.stop_id or None,
                    "stop_sequence": _optional(stop, "stop_sequence"),
                    "predicted_arrival_utc": _utc(event.time) if event else None,
                    "delay_s": _optional(event, "delay") if event else None,
                    "time_source": source,
                    "schedule_relationship": (
                        "CANCELED"
                        if canceled
                        else stu_type.ScheduleRelationship.Name(stop.schedule_relationship)
                    ),
                }
            )
    return rows


def vehicle_position_rows(
    message, poll_time_utc: datetime, ctx: ParseContext, unknown: set[str]
) -> list[dict]:
    """Return one row per vehicle on a target route."""
    status_type = gtfs_realtime_pb2.VehiclePosition.VehicleStopStatus
    rows = []
    for entity in message.entity:
        if not entity.HasField("vehicle"):
            continue
        vehicle = entity.vehicle
        route_id = resolve_route(vehicle.trip, ctx.static, unknown)
        if route_id not in ctx.target_route_ids:
            continue
        has_position = vehicle.HasField("position")
        rows.append(
            {
                "poll_time_utc": poll_time_utc,
                "vehicle_id": vehicle.vehicle.id or None,
                "trip_id": vehicle.trip.trip_id or None,
                "route_id": route_id,
                "latitude": vehicle.position.latitude if has_position else None,
                "longitude": vehicle.position.longitude if has_position else None,
                "current_stop_sequence": _optional(vehicle, "current_stop_sequence"),
                "current_status": (
                    status_type.Name(vehicle.current_status)
                    if vehicle.HasField("current_status")
                    else None
                ),
                "timestamp_utc": _utc(vehicle.timestamp),
            }
        )
    return rows


ROW_BUILDERS = {"trip_updates": trip_update_rows, "vehicle_positions": vehicle_position_rows}


def write_part(rows: list[dict], folder: Path, poll_time_utc: datetime, schema: pa.Schema) -> Path:
    """Write rows to folder/part_HHMMSS.parquet atomically; never overwrites an existing part.

    The temp file starts with "." so folder readers (pyarrow datasets) skip it.
    """
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"part_{poll_time_utc:%H%M%S}"
    path, n = folder / f"{stem}.parquet", 1
    while path.exists():
        path, n = folder / f"{stem}_{n}.parquet", n + 1
    tmp = folder / f".{path.name}.tmp"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp)
    tmp.replace(path)
    return path


def read_parsed(parsed_dir: Path, day: date | str, feed: str) -> pa.Table:
    """Load every part file for one UTC date and feed as a single table."""
    return pq.read_table(Path(parsed_dir) / str(day) / feed, schema=FEED_SCHEMAS[feed])


def parse_feed(
    raw: bytes, feed: str, ctx: ParseContext, poll_time_utc: datetime | None = None
) -> ParseResult:
    """Parse a raw GTFS-RT feed; write target-route rows to parsed_dir/<UTC date>/<feed>/part_*.

    A feed whose header timestamp is not newer than the last one saved for it is skipped. The
    saved timestamp only moves forward after the rows are written.
    """
    poll_time_utc = (poll_time_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    message = gtfs_realtime_pb2.FeedMessage()
    message.ParseFromString(raw)
    feed_ts = message.header.timestamp
    last_ts = ctx.feed_times.get(feed)
    if feed_ts and last_ts is not None and feed_ts <= last_ts:
        return ParseResult(duplicate=True)

    result = ParseResult()
    result.rows = ROW_BUILDERS[feed](message, poll_time_utc, ctx, result.unknown_trips)
    if result.unknown_trips:
        examples = ", ".join(sorted(result.unknown_trips)[:5])
        log.warning(
            "%s %d trips not in static GTFS %s (e.g. %s)",
            feed,
            len(result.unknown_trips),
            ctx.static.version,
            examples,
        )
    if result.rows:
        folder = Path(ctx.parsed_dir) / f"{poll_time_utc:%Y-%m-%d}" / feed
        result.path = write_part(result.rows, folder, poll_time_utc, FEED_SCHEMAS[feed])
    if feed_ts:
        ctx.feed_times.set(feed, feed_ts)
    return result


def resolve_targets(cfg: dict, static: StaticIndex) -> set[str]:
    """Return the route_ids of the configured public route numbers; warn about any not found."""
    short_names = [name for names in cfg["target_routes"].values() for name in names]
    route_ids, missing = static.route_ids_for(short_names)
    if missing:
        log.warning("target routes not in static GTFS %s: %s", static.version, missing)
    return route_ids


def refresh_static(ctx: ParseContext, cfg: dict, root: Path, now_local: datetime) -> None:
    """Once per local calendar day, download the static GTFS and switch to it if it is new.

    If the download fails, the current version is kept with a warning. At startup, when there is
    no current version, the newest saved one is used; with none saved, the error propagates.
    """
    today = now_local.date()
    if ctx.static_checked_on == today:
        return
    ctx.static_checked_on = today
    static_dir = root / cfg["paths"]["static_dir"]
    now_utc = now_local.astimezone(timezone.utc)
    try:
        path, is_new = download_static(static_dir, cfg["static"]["url"], now_utc)
    except (requests.RequestException, ValueError, OSError) as exc:
        if ctx.static is not None:
            log.warning(
                "static GTFS download failed (%s); keeping version %s",
                type(exc).__name__,
                ctx.static.version,
            )
            return
        path, is_new = latest_version(static_dir, now_utc.date()), False
        if path is None:
            raise
        log.warning(
            "static GTFS download failed (%s); using saved version %s",
            type(exc).__name__,
            path.parent.name,
        )
    if ctx.static is None or is_new or path.parent.name != ctx.static.version:
        ctx.static = load_static_index(path)
        ctx.target_route_ids = resolve_targets(cfg, ctx.static)
        log.info(
            "static GTFS version %s, %d target route_ids",
            ctx.static.version,
            len(ctx.target_route_ids),
        )


def build_parse_context(cfg: dict, root: Path, now_local: datetime | None = None) -> ParseContext:
    """Return a ParseContext with the static GTFS loaded.

    If a version folder for today (UTC date, as versions are named) already exists, it is loaded
    without downloading, so restarts do not re-download. Otherwise refresh_static runs. Either
    way today's local date counts as checked; the next check is on the next local day.
    """
    paths = cfg["paths"]
    now_local = now_local or datetime.now(ZoneInfo(cfg["polling"]["timezone"]))
    ctx = ParseContext(
        static=None,
        target_route_ids=set(),
        feed_times=LastFeedTimes(root / paths["feed_state_file"]),
        parsed_dir=root / paths["parsed_dir"],
    )
    saved_today = version_path(
        root / paths["static_dir"], now_local.astimezone(timezone.utc).date()
    )
    if not saved_today.is_file():
        refresh_static(ctx, cfg, root, now_local)
        return ctx
    ctx.static = load_static_index(saved_today)
    ctx.target_route_ids = resolve_targets(cfg, ctx.static)
    ctx.static_checked_on = now_local.date()
    log.info("static GTFS %s already saved today; skipped the startup download", ctx.static.version)
    return ctx


def poll_tick(
    cfg: dict,
    raw_dir: Path,
    api_key: str | None,
    counter: Counter,
    dry_run: bool,
    parse_ctx: ParseContext | None = None,
    monthly: Counter | None = None,
) -> dict[str, str]:
    """Poll each feed once and log one line per feed. Only BudgetExhausted propagates.

    monthly is the source's calendar-month counter, if it has a monthly_cap.

    Returns each feed's outcome: "ok" (the API answered 200), "auth" (401/403) or "error".
    Parsing is skipped when parse_ctx is None (dry runs have fake bytes and no static GTFS).
    """
    polling, api = cfg["polling"], source_settings(cfg)
    outcomes: dict[str, str] = {}
    for feed, url in api["feeds"].items():
        outcomes[feed] = "error"
        try:
            raw = request_feed(
                feed,
                url,
                api_key,
                counter,
                safety_cap=api["safety_cap"],
                timeout_s=polling["timeout_s"],
                retries=polling["retries"],
                dry_run=dry_run,
                key_in=api["key_in"],
                no_retry=api["no_retry"],
                monthly=monthly,
                monthly_cap=api.get("monthly_cap"),
            )
            outcomes[feed] = "ok"  # a later save or parse error does not undo a good response
            poll_time = datetime.now(timezone.utc)
            path = save_raw(raw, feed, raw_dir, poll_time)  # Log raw, derive later.
            record_source(path.parent, api["name"])
            parsed = "parse=skipped"
            if parse_ctx is not None:
                result = parse_feed(raw, feed, parse_ctx, poll_time)
                parsed = (
                    "DUPLICATE"
                    if result.duplicate
                    else f"rows={len(result.rows)} unknown_trips={len(result.unknown_trips)}"
                )
        except BudgetExhausted:
            raise
        except Exception as exc:
            if isinstance(exc, AuthError):
                outcomes[feed] = "auth"
            log.error(
                "%s ERR %s requests_today=%d/%d%s",
                feed,
                exc,
                counter.count,
                api["daily_cap"],
                _month_note(monthly, api),
            )
        else:
            log.info(
                "%s OK %s %s requests_today=%d/%d%s",
                feed,
                path.name,
                parsed,
                counter.count,
                api["daily_cap"],
                _month_note(monthly, api),
            )
    return outcomes


def _month_note(monthly: Counter | None, api: dict) -> str:
    """Return " requests_month=N/cap" for a source with a monthly counter, else ""."""
    return "" if monthly is None else f" requests_month={monthly.count}/{api['monthly_cap']}"


def run_loop(
    cfg: dict,
    root: Path,
    api_key: str | None,
    *,
    dry_run: bool = False,
    interval_s: float | None = None,
    max_ticks: int | None = None,
    clock: Callable[[], datetime] | None = None,
    parse_ctx: ParseContext | None = None,
    webhook_url: str | None = None,
) -> int:
    """Poll until max_ticks is reached (forever if None) and return 0.

    BUDGET_STOP (safety cap reached) sleeps until 00:05 local the next day. MONTHLY_CAP_STOP
    (the source's monthly_cap reached) sleeps until 00:05 local on the 1st of next month.
    AUTH_FAIL (every feed rejected with 401/403 for AUTH_FAIL_TICKS ticks in a row) sleeps
    AUTH_FAIL_SLEEP_S. All three are posted to the Discord webhook when one is set. Each of
    these sleeps counts as a tick's wait.
    """
    polling, paths = cfg["polling"], cfg["paths"]
    tz = ZoneInfo(polling["timezone"])
    clock = clock or (lambda: datetime.now(tz))
    interval_s = polling["interval_s"] if interval_s is None else interval_s
    source = source_settings(cfg)
    counter = Counter(root / source["counter_file"], clock)
    monthly = None
    if source.get("monthly_cap") is not None:
        monthly = MonthlyCounter(root / source["monthly_counter_file"], clock)
    raw_dir = root / paths["raw_dir"]

    ticks = 0
    auth_streak = 0
    while max_ticks is None or ticks < max_ticks:
        now_local = clock()
        start_hour = polling["service_start_hour"]
        if not dry_run and not in_service(now_local, start_hour, polling["service_end_hour"]):
            wait_s = seconds_until_service(now_local, start_hour)
            log.info("BLACKOUT sleeping %.0f s until %02d:00 local", wait_s, start_hour)
            time.sleep(wait_s)
            continue

        started = time.monotonic()
        if parse_ctx is not None:
            try:
                refresh_static(parse_ctx, cfg, root, now_local)
            except Exception as exc:
                log.error("static GTFS refresh failed: %s", exc)
        wait_s = None
        try:
            outcomes = poll_tick(cfg, raw_dir, api_key, counter, dry_run, parse_ctx, monthly)
        except MonthlyCapReached as exc:
            hour, minute = BUDGET_RESUME_LOCAL
            wait_s = seconds_until_next_month(clock(), hour, minute)
            message = (
                f"MONTHLY_CAP_STOP {exc}; sleeping {wait_s:.0f} s until {hour:02d}:{minute:02d} "
                "local on the 1st of next month"
            )
            log.error(message)
            notify(message, webhook_url)
        except BudgetExhausted as exc:
            hour, minute = BUDGET_RESUME_LOCAL
            wait_s = seconds_until_next_day(clock(), hour, minute)
            message = (
                f"BUDGET_STOP {exc}; sleeping {wait_s:.0f} s until {hour:02d}:{minute:02d} local"
            )
            log.error(message)
            notify(message, webhook_url)
        except Exception as exc:
            log.error("tick failed: %s", exc)
        else:
            rejected = bool(outcomes) and all(o == "auth" for o in outcomes.values())
            auth_streak = auth_streak + 1 if rejected else 0
            if auth_streak >= AUTH_FAIL_TICKS:
                wait_s = AUTH_FAIL_SLEEP_S
                message = (
                    f"AUTH_FAIL every feed got HTTP 401/403 for {auth_streak} ticks in a row; "
                    f"check {source['key_env']}. Sleeping {wait_s // 60} min before trying again"
                )
                log.error(message)
                notify(message, webhook_url)
                auth_streak = 0
        ticks += 1
        if max_ticks is None or ticks < max_ticks:
            if wait_s is None:
                wait_s = max(0.0, interval_s - (time.monotonic() - started))
            time.sleep(wait_s)
    return 0


SECRET_ENV_VARS = ("TRANSLINK_API_KEY", "TRANSITLAND_API_KEY", "DISCORD_WEBHOOK_URL")
MASK = "***"
_APIKEY_PARAM = re.compile(r"(apikey=)[^&\s\"'#]+", re.IGNORECASE)
_DISCORD_WEBHOOK = re.compile(
    r"https?://(?:[\w-]+\.)*discord(?:app)?\.com/api/webhooks/[^\s\"'<>]+", re.IGNORECASE
)


def mask_secrets(text: str, secrets: Iterable[str | None] = ()) -> str:
    """Replace secret values, apikey=... query values and Discord webhook URLs with ***."""
    for value in sorted({s for s in secrets if s}, key=len, reverse=True):
        text = text.replace(value, MASK)
    text = _DISCORD_WEBHOOK.sub(MASK, text)
    return _APIKEY_PARAM.sub(r"\g<1>" + MASK, text)


def _env_secrets() -> list[str | None]:
    """Return the current values of SECRET_ENV_VARS (None when unset)."""
    return [os.environ.get(name) for name in SECRET_ENV_VARS]


class SecretFilter(logging.Filter):
    """Mask secrets in every record a handler writes, including any exception traceback.

    The values of SECRET_ENV_VARS are read from the environment at log time, so keys loaded from
    .env after the handlers were set up are masked too.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite the record's message (and traceback text) with secrets masked; keep it."""
        secrets = _env_secrets()
        try:
            message = record.getMessage()
        except Exception:  # bad %-format: keep the text, masked, instead of raising
            message = f"{record.msg} {record.args!r}"
            record.msg, record.args = message, None
        masked = mask_secrets(message, secrets)
        if masked != message:
            record.msg, record.args = masked, None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = mask_secrets(record.exc_text, secrets)
        if record.stack_info:
            record.stack_info = mask_secrets(record.stack_info, secrets)
        return True


def install_secret_masking() -> None:
    """Mask secrets on the root logger and in every log record created from now on.

    A filter on a logger only sees records logged on that exact logger, not ones that propagate
    up from child loggers such as "urllib3.connectionpool". So the same filter also runs in the
    log record factory, which every logger in the process uses. Safe to call more than once.
    """
    root = logging.getLogger()
    if not any(isinstance(f, SecretFilter) for f in root.filters):
        root.addFilter(SecretFilter())
    current = logging.getLogRecordFactory()
    if getattr(current, "masks_secrets", False):
        return
    secret_filter = SecretFilter()

    def factory(*args, **kwargs) -> logging.LogRecord:
        """Create the record as before, then mask secrets in it."""
        record = current(*args, **kwargs)
        secret_filter.filter(record)
        return record

    factory.masks_secrets = True
    logging.setLogRecordFactory(factory)


LOG_LOCAL_TZ = ZoneInfo("America/Vancouver")


class LogFormatter(logging.Formatter):
    """Format lines as "2026-11-13T07:43:21Z [00:43:21 PT] INFO message".

    The UTC timestamp comes first and is what deploy/health_check.sh parses; the local
    America/Vancouver time in brackets is only there for reading.
    """

    def __init__(self) -> None:
        """Use the UTC timestamp format the health check expects."""
        super().__init__(
            "%(asctime)sZ [%(local_time)s PT] %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S"
        )
        self.converter = time.gmtime

    def format(self, record: logging.LogRecord) -> str:
        """Add the record's local time of day, then format as usual."""
        record.local_time = datetime.fromtimestamp(record.created, LOG_LOCAL_TZ).strftime(
            "%H:%M:%S"
        )
        return super().format(record)


def setup_logging(log_file: Path) -> None:
    """Send this module's INFO logs, with UTC and local timestamps, to both log_file and stdout.

    Every handler gets a SecretFilter, so API keys and webhook URLs never reach the log. The root
    logger gets one too, and so does every new log record (see install_secret_masking), so the
    HTTP library's request lines are masked if debug logging is ever turned on.
    """
    install_secret_masking()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = LogFormatter()
    log.setLevel(logging.INFO)
    for handler in (
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        handler.setFormatter(formatter)
        handler.addFilter(SecretFilter())
        log.addHandler(handler)


def parse_args(argv: list[str] | None = None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    """Parse the command line and return both the parser and the arguments."""
    parser = argparse.ArgumentParser(description="Poll TransLink GTFS-Realtime feeds.")
    parser.add_argument(
        "--dry-run", action="store_true", help="no network, fake bytes, ignores the blackout"
    )
    parser.add_argument("--interval", type=float, help="override the polling interval in seconds")
    parser.add_argument("--max-ticks", type=int, help="stop after N loops")
    return parser, parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Validate the settings, set up logging, and run the polling loop."""
    parser, args = parse_args(argv)
    root = find_repo_root()
    cfg = load_config(root)
    interval_s = cfg["polling"]["interval_s"] if args.interval is None else args.interval
    try:
        check_interval(interval_s, args.dry_run)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        key_env = source_settings(cfg)["key_env"]
    except (ValueError, KeyError) as exc:
        parser.error(f"bad realtime source settings in configs/routes.yaml: {exc}")
    load_dotenv(root / ".env")
    api_key = os.environ.get(key_env)
    if not api_key and not args.dry_run:
        print(f"{key_env} is not set; add it to .env or use --dry-run", file=sys.stderr)
        return 2

    setup_logging(root / cfg["paths"]["log_file"])
    parse_ctx = None if args.dry_run else build_parse_context(cfg, root)
    return run_loop(
        cfg,
        root,
        api_key,
        dry_run=args.dry_run,
        interval_s=interval_s,
        max_ticks=args.max_ticks,
        parse_ctx=parse_ctx,
        webhook_url=os.environ.get("DISCORD_WEBHOOK_URL") or None,
    )


if __name__ == "__main__":
    sys.exit(main())
