"""Write small, fake, deterministic parquet samples for every handoff schema to data/sample/."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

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


def write_samples(out_dir: Path = SAMPLE_DIR) -> list[Path]:
    """Write all four sample files to out_dir with seed 0 and return their paths."""
    rng = np.random.default_rng(0)
    rows = {
        "arrivals": arrivals_rows(rng),
        "weather": weather_rows(rng),
        "calendar": calendar_rows(),
        "transfers": transfers_rows(rng),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in rows.items():
        path = out_dir / f"{name}.parquet"
        pq.write_table(pa.table(data, schema=SCHEMAS[name]), path)
        written.append(path)
    return written


if __name__ == "__main__":
    for sample in write_samples():
        print(f"wrote {sample}")
