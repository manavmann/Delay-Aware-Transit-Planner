# Planner validation

How to run the schedule-only planner, and the 20-trip check against TransLink's online Trip
Planner (Milestone 1).

## Running the planner

From the repo root, with the venv active and a static GTFS saved under `data/static/`:

```
python scripts/plan_trip.py --from 51861 --to 52692 --date 2026-11-13 --time 08:00
```

- `--from`, `--to`: stop codes, the 5-digit numbers on the stop signs (not GTFS stop_id).
- `--date`: service date, YYYY-MM-DD. Default: the next weekday.
- `--time`: earliest departure, HH:MM or HH:MM:SS. Hours can go past 24 (25:10 is 1:10 am on
  the same service day).
- `--exact-stop`: use only the given stops. By default every bay and platform sharing the
  stop's name before " @ " counts (for example all "Metrotown Station @ ..." stops).

The output is the itinerary as JSON (format in `docs/contracts.md`), a short summary, and the
time taken to load the graph and to run the search. No API requests are made.

The first run for a date builds the graph from the newest static GTFS saved on or before that
date (about 5 s) and caches it in `data/cache/planner/`. Later runs load the cache. To build a
graph without planning: `python -m transit.planner.graph --date 2026-11-13`.

The network is the 20 target routes in `configs/routes.yaml`, plus Expo and Millennium Line
trains at five stations only: Lougheed Town Centre, Production Way-University, Metrotown,
Surrey Central and Columbia. Trips that need any other bus route or SkyTrain station are out
of scope, so pick check queries inside this network.

Useful stop codes:

| place | stop code |
|---|---|
| SFU Transit Exchange @ Bay 1 | 51861 |
| Metrotown Station @ Bay 1 | 52692 |
| Surrey Central Station @ Bay 12 | 61035 |
| Lougheed Town Centre Station @ Platform 1 | 60805 |
| Production Way-University Station @ Platform 1 | 60806 |
| Newton Exchange @ Bay 1 | 55538 |

## 20-trip check

For each query, run our planner and TransLink's Trip Planner for the same date, departure time,
origin and destination. Record both itineraries (routes, departure and arrival times) and
whether they match. Use notes for the reason a mismatch happens.

| # | query (from, to, date, time) | our itinerary | TransLink's itinerary | match (yes/no) | notes |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |
| 5 | | | | | |
| 6 | | | | | |
| 7 | | | | | |
| 8 | | | | | |
| 9 | | | | | |
| 10 | | | | | |
| 11 | | | | | |
| 12 | | | | | |
| 13 | | | | | |
| 14 | | | | | |
| 15 | | | | | |
| 16 | | | | | |
| 17 | | | | | |
| 18 | | | | | |
| 19 | | | | | |
| 20 | | | | | |

Expected reasons for a mismatch, worth noting when they happen:

- TransLink uses routes or stations outside our network.
- TransLink walks along streets; we use straight-line distance at 1.2 m/s plus a 60 s buffer,
  up to 400 m.
- TransLink may prefer fewer transfers or less walking over the earliest arrival. We pick the
  earliest arrival, then the fewest boardings, then the least walking.
- TransLink's planner uses live or newer schedule data; we use the saved static GTFS version.

## Edge cases worth testing

- A departure time just after midnight, and service-day times past 24:00 (e.g. `--time 24:30`
  for the same service day).
- A departure late at night when the last bus has gone: expect a clear "No itinerary" message.
- A Saturday, a Sunday and a holiday date (calendar_dates.txt removals and additions).
- Origin and destination at the same station (different bays): expect an error, or use
  `--exact-stop`.
- A stop code that is not in the network (e.g. a route outside the 20): expect "is not served".
- Terminal and "Unloading Only" bays (pickup not allowed) as the origin.
- Layover stops (no pickup or drop-off) as the destination.
- A trip that needs a SkyTrain change at Columbia (e.g. Lougheed to Surrey Central).
- A trip where walking between nearby stops beats waiting for a connection.
- A date after the newest saved static GTFS stops covering it (calendar end date).
- Each query runs in under 2 s (the summary prints the search time).
