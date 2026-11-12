"""Check that every committed sample parquet matches its handoff schema exactly."""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from transit.schemas import SCHEMAS

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_sample_matches_schema(name):
    """The sample loads, has 5-10 rows, and has exactly the expected schema."""
    table = pq.read_table(SAMPLE_DIR / f"{name}.parquet")
    assert table.schema.equals(SCHEMAS[name])
    assert 5 <= table.num_rows <= 10
