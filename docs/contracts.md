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

## features

One row per row of the arrivals table: the model inputs for that arrival and its target.

| column | type | role | notes |
|---|---|---|---|
| trip_id | string | id | GTFS trip_id |
| service_date | date32 | id | GTFS service day, as in arrivals |
| scheduled_arrival_utc | timestamp[ms, UTC] | id | |
| route_id | string | input | GTFS route_id (categorical) |
| stop_id | string | input | GTFS stop_id (categorical) |
| stop_sequence | int32 | input | from stop_times.txt |
| stop_frac | float64 | input | position along the trip: the stop's rank among the trip's scheduled stops divided by (number of stops - 1); 0 at the first stop, 1 at the last, 0 for a one-stop trip |
| hour_local | int8 | input | hour (0-23) of scheduled_arrival_utc on the America/Vancouver clock |
| day_of_week | int8 | input | day of week of service_date, 0 = Monday. A 25:10 stop keeps its service day (hour_local 1, day_of_week of the previous calendar day) |
| is_holiday | bool | input | service_date is Oct 12 (Thanksgiving) or Nov 11 (Remembrance Day) |
| minutes_since_trip_start | float64 | input | scheduled arrival minus the scheduled time of the trip's first stop, in minutes |
| delay_s | int32 | target | from arrivals |

- **id** columns identify the row and are never model inputs. **target** is what the model
  predicts.
- **No live inputs.** Every input must be known when the trip is planned, from the schedule and
  calendar alone. Nothing observed in real time may be an input: not the bus's current or latest
  delay, `label_age_s`, `vp_arrival_utc`, `observed_arrival_utc`, `label_source`,
  `time_source`, `source`, nor anything derived from them. `assert_no_live_inputs` in
  `src/transit/features/build.py` raises if an input column is one of these, is the target, or
  has `delay`, `observed`, `live`, `vp_`, `label_`, `predicted` or `realtime` in its name. Models
  take their inputs through `model_inputs()`, which runs that check.
- `stop_frac` and `minutes_since_trip_start` use the full trip from the static GTFS version in
  effect on the service date (the same version the labels were built with), not only the stops
  that have labels.

Built by `src/transit/features/build.py` (`python -m transit.features.build --start --end
[--data-root PATH]`) into `data/features/<service_date>.parquet`. `scripts/run_baseline.py`
rebuilds any file that is missing or older than its labels file.

## delay quantiles

`predict_delay_quantiles(rows, model)` in `src/transit/models/conformal.py` returns the five
calibrated delay quantiles for each row. Monte Carlo samples arrival delays from these.

Input:

- `rows`: a pandas DataFrame with the **input** columns of the features table above
  (`route_id`, `stop_id`, `stop_sequence`, `stop_frac`, `hour_local`, `day_of_week`,
  `is_holiday`, `minutes_since_trip_start`), one row per (trip, stop) arrival to predict. Other
  columns are ignored. The no-live-inputs rule applies: a live column among the inputs raises
  `LiveFeatureError`. A route or stop not seen in training is allowed (treated as missing).
- `model`: a `ConformalQuantiles`, loaded once with
  `ConformalQuantiles.load("<data root>/models/quantile_<split>_<scored part>.json")`.

Output: a pandas DataFrame with the **same index** as `rows` and these float64 columns:

| column | meaning |
|---|---|
| q05 | 5th percentile of delay_s |
| q25 | 25th percentile |
| q50 | median |
| q75 | 75th percentile |
| q95 | 95th percentile |

- Values are delays in seconds, as `delay_s`: observed minus scheduled arrival, positive = late.
- Each row is non-decreasing: `q05 <= q25 <= q50 <= q75 <= q95`.
- `[q05, q95]` is the conformally calibrated 90% interval and `[q25, q75]` the calibrated 50%
  interval; `q50` is the median model's prediction, unchanged by calibration.
- An empty `rows` gives an empty DataFrame with the same five columns.

The models are built by `scripts/train_quantile.py`, which writes
`<data root>/models/quantile_<split>_<scored part>.json` and one booster file per quantile
(`..._q05.txt` to `..._q95.txt`) next to it. The JSON also holds `tail_exceedances`: how far real
delays in the calibration window went past each row's calibrated q95 and below its q05, as an
inverse CDF on 1,001 points (`transit.models.tails`), and `p_upper` / `p_lower`, the observed
shares of calibration delays above q95 and below q05. The Monte Carlo puts those shares (not the
nominal 5%) in each tail and draws beyond q05 and q95 from the exceedances. It is null in models
trained before it was added.

## planner output

A JSON **list of up to k itineraries** (default k = 5), sorted by arrival time (expected arrival
in median mode), each in the format below. Produced by `transit.planner.kpaths.plan_k` and
printed by `scripts/plan_trip.py`. No two itineraries ride the same sequence of trip_ids (even
if they board or alight at different stops), and no two have the same sequence of (route, board
stop, alight stop) legs; of two such repeats the earlier-arriving one is kept, then the one with
less walking. Of itineraries arriving at the same time (the same expected time in median mode),
one with at least as many transfers and at least as much walking as another, and more of either,
is left out (`plan_k(..., dominance=False)` or `plan_trip.py --keep-dominated` keeps it).
Itineraries arriving at different times are all kept. Fewer than k come back when the network
does not offer k different ways.
`transit.planner.astar.plan` still returns the single fastest itinerary in the same format.

`--cost schedule` (default) plans on scheduled times. `--cost median` plans on expected times:
every bus arrival and departure shifted by the delay model's predicted median (`q50` from
`predict_delay_quantiles`); SkyTrain keeps its schedule.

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
      "scheduled_arrival": "2026-11-13T08:29:10-07:00",
      "expected_departure": null,
      "expected_arrival": null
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
| total_travel_time_s | int | final arrival minus requested_departure, in seconds (includes the first wait); median mode uses the expected final arrival |
| n_transfers | int | number of ride legs minus 1 (0 for a one-seat ride); walks are not counted |
| p_on_time | number or null | P(arrival <= deadline) from the Monte Carlo (`plan_trip.py --deadline`, `transit.decision.reliable.plan_reliable`); null without a deadline |
| arrival_quantiles | object or null | `{"p05", "p50", "p95"}`: simulated arrival times (ISO 8601; null for a share of scenarios that never arrive); null without a deadline |

With a deadline, each itinerary also has these fields, and the list is ranked by p_on_time, then
by median arrival (instead of by arrival). After ranking, an itinerary with more than 2 transfers
above the top-ranked one's, or whose median simulated arrival is more than 30 minutes after the
top-ranked one's, is left out (`plan_reliable(..., max_extra_transfers=, max_later_s=)`,
`plan_trip.py --max-extra-transfers N --max-later MIN`; None or a negative value keeps all), so
fewer than k may come back:

| field | type | notes |
|---|---|---|
| deadline | string (ISO 8601) | the arrive-by time p_on_time refers to |
| p_miss_first_vehicle | number | share of scenarios where the planned first vehicle leaves before the rider is there |
| transfer_risks | array | one per transfer: `at_stop_name`, `from_route`, `to_route`, `p_miss` (share of scenarios where the planned connection is missed and a later trip of the route is taken) |
| p_never_arrives | number | share of scenarios with no later trip to fall back on |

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
| expected_departure | string (ISO 8601) or null | leg start with the predicted median delay (median mode); null in schedule mode |
| expected_arrival | string (ISO 8601) or null | leg end with the predicted median delay (median mode); null in schedule mode |

In median mode a walk's scheduled times start at the previous ride's scheduled arrival (or the
requested departure for a first walk), and its expected times start at the previous ride's
expected arrival.

All times are ISO 8601 with the local UTC offset (B.C. is on permanent UTC-7), for example
`2026-11-14T01:10:00-07:00`. The offset makes each one an exact instant, and a GTFS time past
24:00 shows as the next calendar day. Waiting time is not a leg: it is the gap between one leg's
arrival and the next leg's departure.

When no itinerary exists, the planner raises `NoPathError` with a message naming both stops,
the departure time and the date; `scripts/plan_trip.py` prints it and exits with status 1. In
median mode with no trained quantile model, `scripts/plan_trip.py` prints an error naming where
it looked and exits with status 1; it never falls back to schedule times.
