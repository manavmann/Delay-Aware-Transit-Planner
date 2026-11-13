"""Write small, fake, deterministic parquet samples to data/sample/.

Covers every handoff schema plus the logger's parsed trip_updates and vehicle_positions tables
(one flat file each; the real ones are folders of per-poll part files).
"""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from transit.logger.poll import FEED_SCHEMAS
from transit.schemas import SCHEMAS

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
START_DATE = date(2026, 10, 10)
START_UTC = datetime(2026, 10, 13, 15, 0, tzinfo=timezone.utc)


def arrivals_rows(rng: np.random.Generator, n: int = 8) -> dict:
    """Return fake arrival rows where delay_s equals observed minus scheduled."""
    scheduled = [START_UTC + timedelta(minutes=5 * i) for i in range(n)]
    delays = [int(d) for d in rng.integers(-60, 300, n)]
    observed = [s + timedelta(seconds=d) for s, d in zip(scheduled, delays, strict=True)]
    return {
        "trip_id": [f"sample_trip_{i // 4}" for i in range(n)],
        "route_id": ["143" if i < n // 2 else "R5" for i in range(n)],
        "stop_id": [f"sample_stop_{i}" for i in range(n)],
        "stop_sequence": [i % 4 + 1 for i in range(n)],
        "service_date": [START_UTC.date()] * n,
        "scheduled_arrival_utc": scheduled,
        "observed_arrival_utc": observed,
        "delay_s": delays,
        "label_source": ["sample"] * n,
        "label_age_s": [int(a) for a in rng.integers(0, 150, n)],
        "vp_arrival_utc": [
            o + timedelta(seconds=20) if i % 4 else None for i, o in enumerate(observed)
        ],
        "time_source": ["departure" if i % 4 == 3 else "arrival" for i in range(n)],
        "source": ["sample"] * n,
    }


def weather_rows(rng: np.random.Generator, n: int = 8) -> dict:
    """Return fake hourly weather rows where is_raining means precip_mm is above zero."""
    precip = [round(float(p), 1) for p in rng.choice([0.0, 0.0, 0.4, 1.2], n)]
    return {
        "hour_utc": [START_UTC + timedelta(hours=i) for i in range(n)],
        "temp_c": [round(float(t), 1) for t in rng.uniform(4.0, 14.0, n)],
        "precip_mm": precip,
        "is_raining": [p > 0 for p in precip],
    }


def calendar_rows(n: int = 7) -> dict:
    """Return one week of calendar rows, including the Oct 12 Thanksgiving holiday."""
    days = [START_DATE + timedelta(days=i) for i in range(n)]
    return {
        "service_date": days,
        "day_of_week": [d.weekday() for d in days],
        "is_holiday": [d == date(2026, 10, 12) for d in days],
    }


def transfers_rows(rng: np.random.Generator, n: int = 6) -> dict:
    """Return fake walking transfers between sample stops."""
    return {
        "from_stop_id": [f"sample_stop_{i}" for i in range(n)],
        "to_stop_id": [f"sample_stop_{i + 1}" for i in range(n)],
        "walk_s": [int(w) for w in rng.integers(30, 400, n)],
    }


def trip_update_rows(rng: np.random.Generator, n: int = 8) -> dict:
    """Return fake parsed trip-update rows; each trip's last stop uses the departure fallback."""
    feed_time = START_UTC - timedelta(seconds=20)
    delays = [int(d) for d in rng.integers(-60, 300, n)]
    return {
        "poll_time_utc": [START_UTC] * n,
        "feed_time_utc": [feed_time] * n,
        "trip_id": [f"sample_trip_{i // 4}" for i in range(n)],
        "route_id": ["6656" if i < n // 2 else "37807" for i in range(n)],
        "start_date": [START_UTC.strftime("%Y%m%d")] * n,
        "stop_id": [f"sample_stop_{i}" for i in range(n)],
        "stop_sequence": [i % 4 + 1 for i in range(n)],
        "predicted_arrival_utc": [
            START_UTC + timedelta(minutes=5 * i, seconds=d) for i, d in enumerate(delays)
        ],
        "delay_s": delays,
        "time_source": ["departure" if i % 4 == 3 else "arrival" for i in range(n)],
        "schedule_relationship": ["SCHEDULED"] * n,
    }


def vehicle_position_rows(rng: np.random.Generator, n: int = 6) -> dict:
    """Return fake parsed vehicle-position rows near SFU."""
    return {
        "poll_time_utc": [START_UTC] * n,
        "vehicle_id": [f"sample_bus_{i % 3}" for i in range(n)],
        "trip_id": [f"sample_trip_{i % 3}" for i in range(n)],
        "route_id": ["6656", "6657", "37807"] * (n // 3),
        "latitude": [round(float(x), 6) for x in rng.uniform(49.25, 49.28, n)],
        "longitude": [round(float(x), 6) for x in rng.uniform(-122.95, -122.90, n)],
        "current_stop_sequence": [int(s) for s in rng.integers(1, 30, n)],
        "current_status": ["IN_TRANSIT_TO", "STOPPED_AT"] * (n // 2),
        "timestamp_utc": [START_UTC - timedelta(seconds=10 * i) for i in range(n)],
    }


def write_samples(out_dir: Path = SAMPLE_DIR) -> list[Path]:
    """Write the handoff and parsed-feed sample files to out_dir with seed 0; return their paths."""
    rng = np.random.default_rng(0)
    rows = {
        "arrivals": arrivals_rows(rng),
        "weather": weather_rows(rng),
        "calendar": calendar_rows(),
        "transfers": transfers_rows(rng),
    }
    parsed = {
        "trip_updates": trip_update_rows(rng),
        "vehicle_positions": vehicle_position_rows(rng),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in rows.items():
        path = out_dir / f"{name}.parquet"
        pq.write_table(pa.table(data, schema=SCHEMAS[name]), path)
        written.append(path)
    for name, data in parsed.items():
        path = out_dir / f"{name}.parquet"
        pq.write_table(pa.table(data, schema=FEED_SCHEMAS[name]), path)
        written.append(path)
    return written


if __name__ == "__main__":
    for sample in write_samples():
        print(f"wrote {sample}")
