"""PyArrow schemas for the team handoff tables. Do not change without telling the team."""

import pyarrow as pa

# Milliseconds, because Parquet has no seconds unit and reads "s" columns back as "ms".
UTC_TIMESTAMP = pa.timestamp("ms", tz="UTC")

ARRIVALS_SCHEMA = pa.schema(
    [
        ("trip_id", pa.string()),
        ("route_id", pa.string()),
        ("stop_id", pa.string()),
        ("stop_sequence", pa.int32()),
        ("service_date", pa.date32()),
        ("scheduled_arrival_utc", UTC_TIMESTAMP),
        ("observed_arrival_utc", UTC_TIMESTAMP),
        ("delay_s", pa.int32()),
        ("label_source", pa.string()),
        ("label_age_s", pa.int32()),
        ("vp_arrival_utc", UTC_TIMESTAMP),
        ("time_source", pa.string()),
        ("source", pa.string()),
    ]
)

WEATHER_SCHEMA = pa.schema(
    [
        ("hour_utc", UTC_TIMESTAMP),
        ("temp_c", pa.float64()),
        ("precip_mm", pa.float64()),
        ("is_raining", pa.bool_()),
    ]
)

CALENDAR_SCHEMA = pa.schema(
    [
        ("service_date", pa.date32()),
        ("day_of_week", pa.int8()),
        ("is_holiday", pa.bool_()),
    ]
)

TRANSFERS_SCHEMA = pa.schema(
    [
        ("from_stop_id", pa.string()),
        ("to_stop_id", pa.string()),
        ("walk_s", pa.int32()),
    ]
)

SCHEMAS = {
    "arrivals": ARRIVALS_SCHEMA,
    "weather": WEATHER_SCHEMA,
    "calendar": CALENDAR_SCHEMA,
    "transfers": TRANSFERS_SCHEMA,
}
