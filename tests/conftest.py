"""Shared fixtures for the features and baseline tests: a tiny static GTFS and labels tables."""

import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from transit.labels.reconstruct import service_day_start_ms
from transit.schemas import ARRIVALS_SCHEMA

# (trip_id, stop_sequence) -> (route_id, stop_id, arrival_s). T1 has non-consecutive sequences
# (1, 3, 7) starting 08:00; T2 runs past midnight (24:50 and 25:10).
STOPS = {
    ("T1", 1): ("R1", "S1", 8 * 3600),
    ("T1", 3): ("R1", "S3", 8 * 3600 + 300),
    ("T1", 7): ("R1", "S7", 8 * 3600 + 600),
    ("T2", 1): ("R2", "N1", 24 * 3600 + 3000),
    ("T2", 2): ("R2", "N2", 25 * 3600 + 600),
}


# Public route numbers for the fixture's route_ids (the heatmap labels rows by these).
ROUTES_TXT = "route_id,route_short_name\nR1,145\nR2,R5\n"


def _gtfs_time(seconds: int) -> str:
    """Return HH:MM:SS for seconds after GTFS time zero (hours may exceed 24)."""
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _labels_table(service_date: date, delays: dict[tuple[str, int], int]) -> pa.Table:
    """Return an arrivals table for the given (trip_id, stop_sequence) -> delay_s labels."""
    zero = datetime.fromtimestamp(service_day_start_ms(service_date) / 1000, tz=timezone.utc)
    rows = []
    for (trip, seq), delay in delays.items():
        route, stop, arrival_s = STOPS[(trip, seq)]
        scheduled = zero + timedelta(seconds=arrival_s)
        rows.append(
            {
                "trip_id": trip,
                "route_id": route,
                "stop_id": stop,
                "stop_sequence": seq,
                "service_date": service_date,
                "scheduled_arrival_utc": scheduled,
                "observed_arrival_utc": scheduled + timedelta(seconds=delay),
                "delay_s": delay,
                "label_source": "trip_update",
                "label_age_s": 60,
                "vp_arrival_utc": None,
                "time_source": "arrival",
                "source": "transitland",
            }
        )
    return pa.Table.from_pylist(rows, schema=ARRIVALS_SCHEMA)


@pytest.fixture
def schedule() -> pd.DataFrame:
    """Return the tiny schedule in the format of reconstruct.load_schedule."""
    return pd.DataFrame(
        [
            {"trip_id": t, "stop_sequence": s, "stop_id": stop, "arrival_s": a, "route_id": r}
            for (t, s), (r, stop, a) in STOPS.items()
        ]
    )


@pytest.fixture
def make_labels():
    """Return a function (service_date, {(trip, seq): delay_s}) -> arrivals DataFrame."""

    def make(service_date: date, delays: dict[tuple[str, int], int]) -> pd.DataFrame:
        return _labels_table(service_date, delays).to_pandas()

    return make


@pytest.fixture
def data_root(tmp_path: Path):
    """Return a data root with the tiny static GTFS saved at static/2026-10-01/."""
    folder = tmp_path / "static" / "2026-10-01"
    folder.mkdir(parents=True)
    stop_times = "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n" + "".join(
        f"{t},{_gtfs_time(a)},{_gtfs_time(a)},{stop},{s}\n"
        for (t, s), (_, stop, a) in STOPS.items()
    )
    trips = "route_id,trip_id\nR1,T1\nR2,T2\n"
    with zipfile.ZipFile(folder / "google_transit.zip", "w") as archive:
        archive.writestr("stop_times.txt", stop_times)
        archive.writestr("trips.txt", trips)
        archive.writestr("routes.txt", ROUTES_TXT)
    return tmp_path


@pytest.fixture
def write_labels():
    """Return a function (data_root, service_date, {(trip, seq): delay_s}) -> labels file path."""

    def write(root: Path, service_date: date, delays: dict[tuple[str, int], int]) -> Path:
        folder = Path(root) / "labels"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{service_date.isoformat()}.parquet"
        pq.write_table(_labels_table(service_date, delays), path)
        return path

    return write
