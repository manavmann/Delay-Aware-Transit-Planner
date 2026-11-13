# Handoff contracts

This file is the source of truth for the tables and outputs passed between team members. Do not
change a contract without telling the team first. The table schemas are also defined in code in
`src/transit/schemas.py` (PyArrow); keep the two in sync.

General rules:

- Timestamps are stored in UTC. Parquet has no seconds unit, so timestamp columns are
  `timestamp[ms, tz=UTC]`.
- Stop, route and trip IDs are TransLink's internal GTFS IDs (strings), not the public stop
  code or route number.

## arrivals

One row per observed arrival of a trip at a stop.

| column | type | notes |
|---|---|---|
| trip_id | string | GTFS trip_id |
| route_id | string | GTFS route_id |
| stop_id | string | GTFS stop_id |
| stop_sequence | int32 | from stop_times.txt; not necessarily consecutive |
| service_date | date32 | GTFS service day (a trip at 25:10 belongs to the previous calendar day) |
| scheduled_arrival_utc | timestamp[ms, UTC] | |
| observed_arrival_utc | timestamp[ms, UTC] | |
| delay_s | int32 | observed minus scheduled, in seconds |
| label_source | string | `trip_update` (last prediction before the stop dropped out) or `vehicle_position` (bus seen STOPPED_AT the stop, used only when there is no trip-update label) |
| label_age_s | int32 | observed arrival minus the poll time of the observation used, in seconds |
| vp_arrival_utc | timestamp[ms, UTC] | first vehicle position at or past the stop (cross-check); null if none |
| time_source | string | `arrival` or `departure` (fallback) event of the trip-update prediction; null for `vehicle_position` labels |
| source | string | realtime source from `data/raw/<UTC date>/SOURCE.txt` for the poll used (`translink`, `transitland`, joined with `+` if the day used both); null if missing |

Built by `scripts/build_labels.py` into `data/labels/<service_date>.parquet`; the rules are in
`src/transit/labels/reconstruct.py`.

## weather

One row per hour.

| column | type | notes |
|---|---|---|
| hour_utc | timestamp[ms, UTC] | start of the hour |
| temp_c | float64 | |
| precip_mm | float64 | |
| is_raining | bool | |

## calendar

One row per service date.

| column | type | notes |
|---|---|---|
| service_date | date32 | |
| day_of_week | int8 | |
| is_holiday | bool | Oct 12 (Thanksgiving) and Nov 11 (Remembrance Day) are holidays |

## transfers

One row per walking link between two stops, in each direction.

| column | type | notes |
|---|---|---|
| from_stop_id | string | GTFS stop_id |
| to_stop_id | string | GTFS stop_id |
| walk_s | int32 | walking time in seconds, including the transfer buffer |

The planner builds this table from stops.txt for every boarding point (location_type 0) with
the settings in `configs/routes.yaml` (`planner:`): stops within 400 m straight-line distance,
`walk_s = ceil(distance / 1.2 m/s + 60 s)`. It is cached per static GTFS version at
`data/static/<version>/transfers_400m_1.2mps_60s.parquet`.

## planner output

One itinerary, as JSON. Produced by `transit.planner.astar.plan` and printed by
`scripts/plan_trip.py`.

```json
{
  "service_date": "2026-11-13",
  "origin": {"stop_code": "51861", "stop_name": "SFU Transit Exchange @ Bay 1"},
  "destination": {"stop_code": "52692", "stop_name": "Metrotown Station @ Bay 1"},
  "requested_departure": "2026-11-13T08:00:00-07:00",
  "legs": [
    {
      "mode": "ride",
      "route_short_name": "145",
      "trip_id": "15518744",
      "board_stop_name": "SFU Transit Exchange @ Bay 1",
      "alight_stop_name": "Production Station @ Bay 4",
      "scheduled_departure": "2026-11-13T08:08:00-07:00",
      "scheduled_arrival": "2026-11-13T08:29:10-07:00"
    }
  ],
  "total_travel_time_s": 3480,
  "n_transfers": 1,
  "p_on_time": null,
  "arrival_quantiles": null
}
```

| field | type | notes |
|---|---|---|
| service_date | string (YYYY-MM-DD) | GTFS service day the itinerary was planned on |
| origin, destination | object | `stop_code` is the 5-digit number on the stop sign; `stop_name` from stops.txt |
| requested_departure | string (ISO 8601) | earliest departure asked for |
| legs | array | in travel order; see below |
| total_travel_time_s | int | final arrival minus requested_departure, in seconds (includes the first wait) |
| n_transfers | int | number of ride legs minus 1 (0 for a one-seat ride); walks are not counted |
| p_on_time | number or null | probability of arriving on time; null until the delay model is used |
| arrival_quantiles | object or null | arrival-time quantiles; null until the delay model is used |

Each leg:

| field | type | notes |
|---|---|---|
| mode | "ride" or "walk" | |
| route_short_name | string or null | public route number; the line name ("Expo Line") for SkyTrain; null for walks |
| trip_id | string or null | GTFS trip_id; null for walks |
| board_stop_name | string | where the leg starts |
| alight_stop_name | string | where the leg ends |
| scheduled_departure | string (ISO 8601) | leg start, scheduled |
| scheduled_arrival | string (ISO 8601) | leg end, scheduled; for a walk, start plus walk_s |

All times are ISO 8601 with the local UTC offset (B.C. is on permanent UTC-7), for example
`2026-11-14T01:10:00-07:00`. The offset makes each one an exact instant, and a GTFS time past
24:00 shows as the next calendar day. Waiting time is not a leg: it is the gap between one leg's
arrival and the next leg's departure.

When no itinerary exists, the planner raises `NoPathError` with a message naming both stops,
the departure time and the date; `scripts/plan_trip.py` prints it and exits with status 1.
