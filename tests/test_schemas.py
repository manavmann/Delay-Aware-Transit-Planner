"""Check that every committed sample parquet matches its schema exactly."""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from transit.logger.poll import FEED_SCHEMAS
from transit.schemas import SCHEMAS

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
ALL_SCHEMAS = {**SCHEMAS, **FEED_SCHEMAS}


@pytest.mark.parametrize("name", sorted(ALL_SCHEMAS))
def test_sample_matches_schema(name):
    """The sample loads, has 5-10 rows, and has exactly the expected schema."""
    table = pq.read_table(SAMPLE_DIR / f"{name}.parquet")
    assert table.schema.equals(ALL_SCHEMAS[name])
    assert 5 <= table.num_rows <= 10


def test_trip_updates_sample_shows_both_time_sources():
    """The sample has arrival rows and departure-fallback rows."""
    sources = set(pq.read_table(SAMPLE_DIR / "trip_updates.parquet")["time_source"].to_pylist())
    assert sources == {"arrival", "departure"}
