"""Build planning-time model features from the arrivals (labels) table.

One row per labelled arrival. Every input is known when the trip is planned, from the schedule
and the calendar alone:

  route_id, stop_id          GTFS IDs (categorical)
  stop_sequence              from stop_times.txt
  stop_frac                  position along the trip: 0 at the first scheduled stop, 1 at the last
  hour_local                 hour (0-23) of the scheduled arrival, America/Vancouver clock time
  day_of_week                of the service date (0 = Monday), so a 25:10 stop keeps its
                             schedule's day even though the clock is past midnight
  is_holiday                 the service date is Thanksgiving (Oct 12) or Remembrance Day (Nov 11)
  minutes_since_trip_start   scheduled arrival minus the trip's scheduled start (first stop)

The target is delay_s. Nothing observed in real time (the bus's current delay, label_age_s,
vp_arrival_utc, ...) may be an input; assert_no_live_inputs() raises if one ends up there.
trip_id, service_date and scheduled_arrival_utc are kept as row identifiers, never as inputs.

stop_frac and the trip start come from the static GTFS version in effect on the service date
(the newest saved on or before it), the same version the labels were built against.

Writes <data root>/features/<service_date>.parquet.
Run with: python -m transit.features.build --start YYYY-MM-DD --end YYYY-MM-DD [--data-root PATH]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from transit.gtfs.static import latest_version
from transit.labels.reconstruct import load_schedule
from transit.logger.poll import find_repo_root
from transit.schemas import UTC_TIMESTAMP

VANCOUVER = ZoneInfo("America/Vancouver")
HOLIDAYS = frozenset({date(2026, 10, 12), date(2026, 11, 11)})

ID_COLUMNS = ("trip_id", "service_date", "scheduled_arrival_utc")
FEATURE_COLUMNS = (
    "route_id",
    "stop_id",
    "stop_sequence",
    "stop_frac",
    "hour_local",
    "day_of_week",
    "is_holiday",
    "minutes_since_trip_start",
)
TARGET = "delay_s"

# Columns that are only known once the bus is running (or are the target itself). Any input whose
# name is one of these, or contains one of the fragments below, is rejected.
LIVE_COLUMNS = frozenset(
    {
        "delay_s",
        "observed_arrival_utc",
        "label_age_s",
        "label_source",
        "vp_arrival_utc",
        "time_source",
        "source",
    }
)
LIVE_NAME_FRAGMENTS = ("delay", "observed", "live", "vp_", "label_", "predicted", "realtime")

FEATURES_SCHEMA = pa.schema(
    [
        ("trip_id", pa.string()),
        ("service_date", pa.date32()),
        ("scheduled_arrival_utc", UTC_TIMESTAMP),
        ("route_id", pa.string()),
        ("stop_id", pa.string()),
        ("stop_sequence", pa.int32()),
        ("stop_frac", pa.float64()),
        ("hour_local", pa.int8()),
        ("day_of_week", pa.int8()),
        ("is_holiday", pa.bool_()),
        ("minutes_since_trip_start", pa.float64()),
        ("delay_s", pa.int32()),
    ]
)


class LiveFeatureError(ValueError):
    """A live (real-time) column or the target was used as a model input."""


def assert_no_live_inputs(columns: Iterable[str]) -> None:
    """Raise LiveFeatureError if any input column is a live column or the target."""
    bad = [
        c
        for c in columns
        if c in LIVE_COLUMNS or any(fragment in c.lower() for fragment in LIVE_NAME_FRAGMENTS)
    ]
    if bad:
        raise LiveFeatureError(
            f"live or target columns in model inputs: {bad}. The Milestone 1 model may only use "
            "features known at planning time."
        )


def model_inputs(features: pd.DataFrame) -> pd.DataFrame:
    """Return the input columns of a features table, after checking none of them is live."""
    assert_no_live_inputs(FEATURE_COLUMNS)
    return features[list(FEATURE_COLUMNS)]


def local_hour(utc_times: pd.Series) -> np.ndarray:
    """Return the hour (0-23) of UTC timestamps in America/Vancouver local time."""
    times = pd.to_datetime(utc_times, utc=True).dt.tz_convert(VANCOUVER)
    return times.dt.hour.to_numpy(np.int8)


def service_day_of_week(service_dates: Iterable[date]) -> np.ndarray:
    """Return the day of week (0 = Monday) of each service date."""
    return np.array([pd.Timestamp(d).weekday() for d in service_dates], dtype=np.int8)


def holiday_flags(service_dates: Iterable[date]) -> np.ndarray:
    """Return True for each service date that is a holiday (Oct 12 or Nov 11)."""
    return np.array([pd.Timestamp(d).date() in HOLIDAYS for d in service_dates], dtype=bool)


def trip_positions(schedule: pd.DataFrame) -> pd.DataFrame:
    """Return trip_id, stop_sequence, stop_frac, minutes_since_trip_start for every scheduled stop.

    schedule has trip_id, stop_sequence and arrival_s (seconds after GTFS time zero), as returned
    by load_schedule. stop_frac is the stop's rank in the trip divided by (number of stops - 1),
    so gaps in stop_sequence do not matter; a one-stop trip gets 0.
    """
    s = schedule[["trip_id", "stop_sequence", "arrival_s"]].sort_values(
        ["trip_id", "stop_sequence"], kind="stable"
    )
    by_trip = s.groupby("trip_id", sort=False)
    rank = by_trip.cumcount().to_numpy()
    n_stops = by_trip["stop_sequence"].transform("size").to_numpy()
    start_s = by_trip["arrival_s"].transform("first").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(n_stops > 1, rank / np.maximum(n_stops - 1, 1), 0.0)
    return pd.DataFrame(
        {
            "trip_id": s["trip_id"].to_numpy(),
            "stop_sequence": s["stop_sequence"].to_numpy(np.int64),
            "stop_frac": frac.astype(np.float64),
            "minutes_since_trip_start": (s["arrival_s"].to_numpy() - start_s) / 60.0,
        }
    )


def build_features(labels: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Return the features table (identifiers, planning-time inputs, delay_s) for labelled rows.

    labels follows the arrivals contract; schedule is the static GTFS in effect that day. Raises
    ValueError if a label's (trip_id, stop_sequence) is not in the schedule (wrong GTFS version).
    """
    if labels.empty:
        return FEATURES_SCHEMA.empty_table().to_pandas()
    trips = labels["trip_id"].unique()
    positions = trip_positions(schedule[schedule["trip_id"].isin(trips)])
    keyed = labels.assign(stop_sequence=labels["stop_sequence"].astype(np.int64))
    merged = keyed.merge(
        positions, on=["trip_id", "stop_sequence"], how="left", validate="many_to_one"
    )
    missing = merged["stop_frac"].isna()
    if missing.any():
        example = merged.loc[missing, ["trip_id", "stop_sequence"]].iloc[0].to_dict()
        raise ValueError(
            f"{int(missing.sum())} labelled rows are not in the static schedule (e.g. {example}); "
            "is this the GTFS version the labels were built with?"
        )
    out = pd.DataFrame(
        {
            "trip_id": merged["trip_id"],
            "service_date": merged["service_date"],
            "scheduled_arrival_utc": merged["scheduled_arrival_utc"],
            "route_id": merged["route_id"],
            "stop_id": merged["stop_id"],
            "stop_sequence": merged["stop_sequence"].astype(np.int32),
            "stop_frac": merged["stop_frac"].astype(np.float64),
            "hour_local": local_hour(merged["scheduled_arrival_utc"]),
            "day_of_week": service_day_of_week(merged["service_date"]),
            "is_holiday": holiday_flags(merged["service_date"]),
            "minutes_since_trip_start": merged["minutes_since_trip_start"].astype(np.float64),
            TARGET: merged[TARGET].astype(np.int32),
        }
    )
    assert_no_live_inputs(c for c in out.columns if c not in ID_COLUMNS and c != TARGET)
    return out


def read_features(features_dir: Path, days: Iterable[date]) -> pd.DataFrame:
    """Concatenate features_dir/<date>.parquet for the given days (all must exist)."""
    frames = [
        pq.read_table(Path(features_dir) / f"{d.isoformat()}.parquet").to_pandas() for d in days
    ]
    if not frames:
        return FEATURES_SCHEMA.empty_table().to_pandas()
    return pd.concat(frames, ignore_index=True)


def build_day_features(
    service_date: date, labels_dir: Path, static_dir: Path, features_dir: Path
) -> tuple[Path, int]:
    """Build features for one service date and write features_dir/<date>.parquet.

    Returns (path, rows). Raises FileNotFoundError if the labels file or a static GTFS version on
    or before the date is missing.
    """
    labels_path = Path(labels_dir) / f"{service_date.isoformat()}.parquet"
    if not labels_path.is_file():
        raise FileNotFoundError(f"no labels file {labels_path}")
    zip_path = latest_version(static_dir, service_date)
    if zip_path is None:
        raise FileNotFoundError(f"no static GTFS saved on or before {service_date} in {static_dir}")
    features = build_features(pq.read_table(labels_path).to_pandas(), load_schedule(zip_path))
    table = pa.Table.from_pandas(features, schema=FEATURES_SCHEMA, preserve_index=False)
    features_dir = Path(features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)
    path = features_dir / f"{service_date.isoformat()}.parquet"
    tmp = features_dir / f".{path.name}.tmp"
    pq.write_table(table, tmp)
    tmp.replace(path)
    return path, table.num_rows


def ensure_features(days: Iterable[date], data_root: Path) -> list[Path]:
    """Build features for each day whose file is missing or older than its labels file."""
    data_root = Path(data_root)
    labels_dir, features_dir = data_root / "labels", data_root / "features"
    paths = []
    for day in days:
        path = features_dir / f"{day.isoformat()}.parquet"
        labels_path = labels_dir / f"{day.isoformat()}.parquet"
        stale = (
            not path.is_file()
            or labels_path.is_file()
            and path.stat().st_mtime < labels_path.stat().st_mtime
        )
        if stale:
            path, _ = build_day_features(day, labels_dir, data_root / "static", features_dir)
        paths.append(path)
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --start, --end (inclusive service dates) and --data-root."""
    parser = argparse.ArgumentParser(description="Build planning-time features from labels.")
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--data-root", type=Path, default=None, help="default: <repo>/data")
    args = parser.parse_args(argv)
    if args.end < args.start:
        parser.error("--end is before --start")
    return args


def main(argv: list[str] | None = None) -> int:
    """Build features for every service date from --start to --end; return 1 if any failed."""
    args = parse_args(argv)
    data_root = args.data_root or find_repo_root() / "data"
    status, day = 0, args.start
    while day <= args.end:
        try:
            path, rows = build_day_features(
                day, data_root / "labels", data_root / "static", data_root / "features"
            )
        except FileNotFoundError as exc:
            print(f"{day}: ERROR {exc}", file=sys.stderr)
            status = 1
        else:
            print(f"{day}: {rows:,} rows -> {path}")
        day += timedelta(days=1)
    return status


if __name__ == "__main__":
    sys.exit(main())
