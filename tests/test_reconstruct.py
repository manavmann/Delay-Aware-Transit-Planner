"""Tests for label reconstruction and scripts/build_labels.py. Hand-built polls in tmp_path only."""

import importlib.util
import shutil
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from transit.labels import reconstruct as rc
from transit.logger.poll import TRIP_UPDATE_SCHEMA, VEHICLE_POSITION_SCHEMA, write_part
from transit.schemas import ARRIVALS_SCHEMA

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_labels", REPO / "scripts" / "build_labels.py")
build_labels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_labels)

VANCOUVER = ZoneInfo("America/Vancouver")
DAY = date(2026, 11, 5)
START = "20261105"

# T1 has non-consecutive stop_sequence values (0, 1, 3, 7). T2 runs past midnight (24:50:00).
# Each trip starts at stop_sequence 0 (its origin, removed by trip_origin), so the stops the
# tests poll (1 and up) are ordinary en-route stops.
SCHEDULE = pd.DataFrame(
    {
        "trip_id": ["T1", "T1", "T1", "T1", "T2", "T2", "T2"],
        "stop_sequence": [0, 1, 3, 7, 0, 1, 2],
        "stop_id": ["S0", "S1", "S3", "S7", "N0", "N1", "N2"],
        "arrival_s": [
            7 * 3600 + 3300,
            8 * 3600,
            8 * 3600 + 300,
            8 * 3600 + 600,
            24 * 3600 + 2700,
            24 * 3600 + 3000,
            24 * 3600 + 3300,
        ],
        "route_id": ["R1", "R1", "R1", "R1", "R2", "R2", "R2"],
    }
)


def local(hours: int, minutes: int, seconds: int = 0) -> datetime:
    """Return a time on the service date, counted from local midnight (hours may exceed 24)."""
    midnight = datetime(DAY.year, DAY.month, DAY.day, tzinfo=VANCOUVER)
    return (midnight + timedelta(hours=hours, minutes=minutes, seconds=seconds)).astimezone(
        timezone.utc
    )


def tu(poll, trip, seq, pred, rel="SCHEDULED", start=START, time_source="arrival"):
    """Return one parsed trip_updates row."""
    return {
        "poll_time_utc": poll,
        "feed_time_utc": poll,
        "trip_id": trip,
        "route_id": "R1",
        "start_date": start,
        "stop_id": None,
        "stop_sequence": seq,
        "predicted_arrival_utc": pred,
        "delay_s": None,
        "time_source": time_source if pred is not None else None,
        "schedule_relationship": rel,
    }


def filler(poll):
    """Return a row from another day's trip, so the poll exists without the trips under test."""
    return tu(poll, "OTHER", 1, poll, start="20261104")


def vp(poll, trip, seq, status, timestamp=None):
    """Return one parsed vehicle_positions row."""
    return {
        "poll_time_utc": poll,
        "vehicle_id": "B1",
        "trip_id": trip,
        "route_id": "R1",
        "latitude": 49.2,
        "longitude": -122.9,
        "current_stop_sequence": seq,
        "current_status": status,
        "timestamp_utc": timestamp,
    }


def run(tu_rows, vp_rows=(), sources=None, schedule=SCHEDULE):
    """Reconstruct DAY from row lists; return (rows as dicts keyed by (trip, seq), report)."""
    table, report = rc.reconstruct(
        pa.Table.from_pylist(list(tu_rows), schema=TRIP_UPDATE_SCHEMA),
        pa.Table.from_pylist(list(vp_rows), schema=VEHICLE_POSITION_SCHEMA),
        schedule,
        DAY,
        sources,
    )
    assert table.schema.equals(ARRIVALS_SCHEMA)
    rows = {(r["trip_id"], r["stop_sequence"]): r for r in table.to_pylist()}
    return rows, report


def t1_run():
    """Return T1 polls every 150 s from 07:55 to 08:12:30; each stop drops out after arriving."""
    rows = []
    for k in range(8):
        poll = local(7, 55) + timedelta(seconds=150 * k)
        rows.append(filler(poll))
        if poll < local(8, 2, 30):
            rows.append(tu(poll, "T1", 1, local(8, 1)))
        if poll < local(8, 7, 30):
            rows.append(tu(poll, "T1", 3, local(8, 6, 40)))
        if poll < local(8, 12, 30):
            rows.append(tu(poll, "T1", 7, local(8, 12, 30)))
    return rows


def test_normal_arrival_uses_last_prediction_before_the_stop_drops_out():
    """Observed = last upcoming prediction; age, delay, scheduled time and static fields set."""
    rows, report = run(t1_run())
    first = rows[("T1", 1)]
    assert first["observed_arrival_utc"] == local(8, 1)
    assert first["scheduled_arrival_utc"] == local(8, 0)
    assert first["delay_s"] == 60
    assert first["label_age_s"] == 60  # last listed at the 08:00:00 poll
    assert first["label_source"] == "trip_update" and first["time_source"] == "arrival"
    assert (first["stop_id"], first["route_id"], first["service_date"]) == ("S1", "R1", DAY)
    assert report.reconstructed == 3 and report.final == 3


def test_stop_dropping_out_mid_trip_resolves_it():
    """A stop missing from a later poll while the trip is still listed is labelled."""
    rows, _ = run(t1_run())
    assert rows[("T1", 3)]["observed_arrival_utc"] == local(8, 6, 40)
    assert rows[("T1", 3)]["label_age_s"] == local(8, 6, 40).timestamp() - local(8, 5).timestamp()


def test_non_consecutive_stop_sequence_matches_stop_times():
    """Sequences 1, 3, 7 get their own scheduled times; one not in stop_times is dropped."""
    extra = [tu(local(7, 55), "T1", 2, local(8, 3))]
    rows, report = run(t1_run() + extra)
    assert rows[("T1", 3)]["scheduled_arrival_utc"] == local(8, 5)
    assert rows[("T1", 7)]["scheduled_arrival_utc"] == local(8, 10)
    assert rows[("T1", 7)]["stop_id"] == "S7"
    assert ("T1", 2) not in rows and report.removed["unknown_stop_sequence"] == 1


def test_trip_ending_with_no_later_poll_is_unresolved():
    """When polling stops while a stop is still upcoming, that stop is dropped and counted."""
    polls = [r for r in t1_run() if r["poll_time_utc"] <= local(8, 10)]
    rows, report = run(polls)
    assert ("T1", 7) not in rows and report.removed["unresolved"] == 1
    assert {("T1", 1), ("T1", 3)} <= rows.keys()


def test_vehicle_position_past_the_stop_resolves_the_last_stop():
    """With no later trip_updates poll, a vehicle past the stop still resolves it."""
    polls = [r for r in t1_run() if r["poll_time_utc"] <= local(8, 10)]
    rows, report = run(polls, [vp(local(8, 10), "T1", 7, "STOPPED_AT", local(8, 9, 50))])
    assert rows[("T1", 7)]["label_source"] == "trip_update"
    assert rows[("T1", 7)]["vp_arrival_utc"] == local(8, 9, 50)
    assert report.removed["unresolved"] == 0


def test_gtfs_time_past_24_lands_on_next_calendar_day():
    """24:50:00 on Nov 5 is 00:50 Nov 6 local; service_date stays Nov 5; source from Nov 6 UTC."""
    rows_in = []
    for k in range(4):
        poll = local(24, 45) + timedelta(seconds=150 * k)
        rows_in.append(filler(poll))
        if poll < local(24, 50):
            rows_in.append(tu(poll, "T2", 1, local(24, 51)))
    nov6 = date(2026, 11, 6)
    rows, _ = run(rows_in, sources={DAY: "translink", nov6: "transitland"})
    row = rows[("T2", 1)]
    assert row["scheduled_arrival_utc"] == datetime(2026, 11, 6, 7, 50, tzinfo=timezone.utc)
    assert row["delay_s"] == 60 and row["service_date"] == DAY
    assert row["source"] == "transitland"


def test_service_day_start_is_local_midnight_in_utc():
    """GTFS time zero for Nov 5 is 07:00 UTC (B.C. on UTC-7)."""
    start = rc.service_day_start_ms(DAY)
    assert start == int(datetime(2026, 11, 5, 7, tzinfo=timezone.utc).timestamp() * 1000)


def test_cancelled_and_skipped_stops_are_dropped():
    """A SKIPPED stop and every stop of a CANCELED trip are removed and counted."""
    rows_in = t1_run()
    for r in rows_in:
        if r["trip_id"] == "T1" and r["stop_sequence"] == 3:
            r["schedule_relationship"] = "SKIPPED"
    cancelled = [tu(local(24, 40), "T2", s, local(24, 51), rel="CANCELED") for s in (1, 2)]
    later = [filler(local(24, 42, 30))]
    rows, report = run(rows_in + cancelled + later)
    assert ("T1", 3) not in rows and ("T2", 1) not in rows
    assert report.removed["canceled_or_skipped"] == 3


def test_polling_gap_while_active_drops_the_whole_trip():
    """A gap over 10 minutes between polls while the trip is listed removes all its stops."""
    rows_in = [r for r in t1_run() if r["poll_time_utc"] != local(8, 5)]  # still 150 s apart
    gap = [r for r in t1_run() if not local(8, 0) < r["poll_time_utc"] < local(8, 12, 30)]
    _, report_ok = run(rows_in)
    _, report_gap = run(gap)  # 08:00:00 -> 08:12:30 is 12.5 min
    assert report_ok.removed["polling_gap"] == 0
    assert report_gap.removed["polling_gap"] == 3 and report_gap.final == 0


def test_blackout_inside_the_active_window_counts_as_a_polling_gap():
    """T2 is scheduled until 00:55, so its active window runs to 01:25: the 01:00-05:00
    blackout falls inside it and the trip is dropped."""
    rows_in = [
        filler(local(24, 47, 30)),
        tu(local(24, 47, 30), "T2", 2, local(24, 50)),
        filler(local(29, 0)),
    ]
    rows, report = run(rows_in)
    assert not rows and report.removed["polling_gap"] == 1


# T3 runs 23:00 (origin) to 23:30, so its active window is 22:50 to 24:00.
EVENING = pd.concat(
    [
        SCHEDULE,
        pd.DataFrame(
            {
                "trip_id": ["T3"] * 4,
                "stop_sequence": [0, 1, 2, 3],
                "stop_id": ["E0", "E1", "E2", "E3"],
                "arrival_s": [23 * 3600, 23 * 3600 + 600, 23 * 3600 + 1200, 23 * 3600 + 1800],
                "route_id": ["R3"] * 4,
            }
        ),
    ],
    ignore_index=True,
)


def evening_polls(skip=lambda poll: False):
    """Polls every 150 s from 22:55 to 00:57:30, then 05:00. Each T3 stop is predicted 1 min
    late and drops out after it; the last stop stays listed (already past) until 00:57:30."""
    rows, poll = [], local(22, 55)
    while poll <= local(24, 57, 30):
        if not skip(poll):
            rows.append(filler(poll))
            for seq, minute in ((1, 11), (2, 21)):
                if poll < local(23, minute):
                    rows.append(tu(poll, "T3", seq, local(23, minute)))
            rows.append(tu(poll, "T3", 3, local(23, 31)))  # still listed after the trip ends
        poll += timedelta(seconds=150)
    rows.append(filler(local(29, 0)))
    return rows


def test_evening_trip_listed_until_the_blackout_keeps_its_labels():
    """T3 ends at 23:30 but is listed until 00:57:30; the blackout is after its active window,
    so every stop keeps its label (the last one too: its arrival had passed when last listed)."""
    rows, report = run(evening_polls(), schedule=EVENING)
    assert report.removed["polling_gap"] == 0 and report.removed["unresolved"] == 0
    assert {seq: rows[("T3", seq)]["delay_s"] for seq in (1, 2, 3)} == {1: 60, 2: 60, 3: 60}


def test_real_gap_in_the_middle_of_a_trip_still_drops_it():
    """A 20 min gap (23:12:30 to 23:32:30) while T3 is running removes all its stops."""
    gap = evening_polls(skip=lambda poll: local(23, 12, 30) < poll < local(23, 32, 30))
    rows, report = run(gap, schedule=EVENING)
    assert not any(trip == "T3" for trip, _ in rows)
    assert report.removed["polling_gap"] == 3


def test_gap_outside_the_active_window_does_not_drop_the_trip():
    """A 20 min gap from 00:05 to 00:25 is after T3's window (ends 24:00)."""
    gap = evening_polls(skip=lambda poll: local(24, 5) < poll < local(24, 25))
    rows, report = run(gap, schedule=EVENING)
    assert report.removed["polling_gap"] == 0
    assert {("T3", 1), ("T3", 2), ("T3", 3)} <= rows.keys()


def test_stop_still_upcoming_when_polling_stops_is_unresolved_not_a_gap():
    """T3 running very late: stop 3 is predicted for 01:20 at the last poll before the
    blackout. The blackout is outside T3's window, so no polling_gap, but the 05:00 poll comes
    hours later and the arrival had not happened yet: stop 3 is unresolved."""
    rows_in = [r for r in evening_polls() if not (r["trip_id"] == "T3" and r["stop_sequence"] == 3)]
    rows_in += [tu(poll, "T3", 3, local(25, 20)) for poll in (local(24, 55), local(24, 57, 30))]
    rows, report = run(rows_in, schedule=EVENING)
    assert report.removed["polling_gap"] == 0 and report.removed["unresolved"] == 1
    assert ("T3", 3) not in rows and {("T3", 1), ("T3", 2)} <= rows.keys()


def test_gap_flags_use_the_active_window():
    """Unit check: a gap counts only if it overlaps [start, end]; NaN windows are never flagged."""
    polls = np.array([0.0, 100.0, 200.0, 2_000_000.0, 2_000_100.0])  # one gap 200 -> 2e6 ms
    starts = np.array([0.0, 1_000.0, 2_000_050.0, np.nan])
    ends = np.array([150.0, 1_500.0, 2_000_090.0, np.nan])
    assert rc._gap_flags(polls, starts, ends).tolist() == [False, True, False, False]
    assert rc._gap_flags(np.array([0.0]), starts, ends).tolist() == [False] * 4


def test_outlier_delays_are_dropped():
    """Delays below -600 s or above +3600 s are removed and counted."""
    rows_in = t1_run()
    for r in rows_in:
        if r["trip_id"] == "T1" and r["stop_sequence"] == 1:
            r["predicted_arrival_utc"] = local(9, 1)  # +61 min
        if r["trip_id"] == "T1" and r["stop_sequence"] == 3:
            r["predicted_arrival_utc"] = local(7, 54)  # -11 min
    rows, report = run(rows_in)
    assert report.removed["delay_outlier"] == 2 and list(rows) == [("T1", 7)]


def test_unknown_trip_is_dropped_and_counted():
    """A trip_id missing from the static schedule is removed by unknown_trip."""
    rows_in = t1_run() + [tu(local(7, 55), "GHOST", 1, local(8, 0))]
    rows, report = run(rows_in)
    assert report.removed["unknown_trip"] == 1 and all(k[0] != "GHOST" for k in rows)


def test_trip_origin_is_dropped_and_counted():
    """The trip's lowest scheduled stop_sequence is removed even when it has a prediction."""
    origin = [tu(local(7, 50), "T1", 0, local(7, 55)), filler(local(7, 52, 30))]
    rows, report = run(origin + t1_run())
    assert ("T1", 0) not in rows and report.removed["trip_origin"] == 1
    assert report.reconstructed == 4 and report.final == 3


def test_trip_origin_uses_the_schedule_minimum_not_the_first_listed_stop():
    """A trip first seen mid-route keeps its first listed stop; the origin is not sequence 1."""
    schedule = pd.DataFrame(
        {
            "trip_id": ["T3", "T3", "T3"],
            "stop_sequence": [5, 6, 9],
            "stop_id": ["A", "B", "C"],
            "arrival_s": [8 * 3600, 8 * 3600 + 120, 8 * 3600 + 300],
            "route_id": ["R1", "R1", "R1"],
        }
    )
    polls = []
    for k in range(4):
        poll = local(7, 55) + timedelta(seconds=150 * k)
        polls.append(filler(poll))
        for seq, minute in ((5, 0), (6, 2), (9, 5)):
            if poll < local(8, minute):
                polls.append(tu(poll, "T3", seq, local(8, minute)))
    table, report = rc.reconstruct(
        pa.Table.from_pylist(polls, schema=TRIP_UPDATE_SCHEMA),
        VEHICLE_POSITION_SCHEMA.empty_table(),
        schedule,
        DAY,
    )
    assert report.removed["trip_origin"] == 1
    assert table["stop_sequence"].to_pylist() == [6]  # 9 is unresolved (no later poll)


def test_trip_origin_sits_between_unknown_stop_sequence_and_cancellations():
    """Rules apply in order: a cancelled origin counts once, under trip_origin."""
    rows_in = t1_run() + [tu(local(7, 50), "T1", 0, local(7, 55), rel="CANCELED")]
    _, report = run(rows_in)
    assert report.removed["trip_origin"] == 1 and report.removed["canceled_or_skipped"] == 0
    assert list(rc.RULES).index("trip_origin") == list(rc.RULES).index("unknown_stop_sequence") + 1


def no_sequence(poll, trip, stop_id):
    """Return a trip_updates row that names a stop but has no stop_sequence."""
    return {**tu(poll, trip, None, local(8, 3)), "stop_id": stop_id}


def test_missing_stop_sequence_is_its_own_rule():
    """Rows with no stop_sequence count once per (trip, stop) and are part of reconstructed."""
    rows_in = t1_run() + [
        no_sequence(local(7, 55), "T1", "S9"),
        no_sequence(local(7, 57, 30), "T1", "S9"),  # same stop again: still one
        no_sequence(local(7, 55), "T1", "S8"),
    ]
    rows, report = run(rows_in)
    assert report.removed["missing_stop_sequence"] == 2
    assert report.reconstructed == 5 and report.final == 3 and len(rows) == 3


def test_missing_stop_sequence_not_counted_when_also_keyed():
    """A stop also listed with a sequence in another poll is already an event, not a removal."""
    rows_in = t1_run()
    for r in rows_in:
        if r["trip_id"] == "T1" and r["stop_sequence"] == 1:
            r["stop_id"] = "S1"
    rows, report = run(rows_in + [no_sequence(local(7, 55), "T1", "S1")])
    assert report.removed["missing_stop_sequence"] == 0 and report.reconstructed == 3


def test_only_missing_stop_sequence_rows_give_empty_table():
    """With no keyable rows, the table is empty but the removal is still reported."""
    rows, report = run([filler(local(7, 55)), no_sequence(local(7, 55), "T1", "S9")])
    assert rows == {} and report.reconstructed == 1
    assert report.removed["missing_stop_sequence"] == 1 and report.final == 0


def test_vehicle_position_fallback_when_no_prediction():
    """With no predicted time, a vehicle STOPPED_AT the stop gives the label."""
    rows_in = t1_run()
    for r in rows_in:
        if r["trip_id"] == "T1" and r["stop_sequence"] == 3:
            r["predicted_arrival_utc"], r["time_source"] = None, None
    positions = [
        vp(local(8, 2, 30), "T1", 3, "IN_TRANSIT_TO", local(8, 2, 20)),
        vp(local(8, 5), "T1", 3, "STOPPED_AT", local(8, 4, 50)),
    ]
    rows, _ = run(rows_in, positions)
    row = rows[("T1", 3)]
    assert row["label_source"] == "vehicle_position" and row["time_source"] is None
    assert row["observed_arrival_utc"] == local(8, 4, 50)
    assert row["label_age_s"] == -10 and row["delay_s"] == -10


def test_no_prediction_and_no_vehicle_position_is_unresolved():
    """Without a predicted time or a clear STOPPED_AT position, the stop is unresolved."""
    rows_in = t1_run()
    for r in rows_in:
        if r["trip_id"] == "T1" and r["stop_sequence"] == 3:
            r["predicted_arrival_utc"], r["time_source"] = None, None
    rows, report = run(rows_in, [vp(local(8, 7, 30), "T1", 7, "IN_TRANSIT_TO")])
    assert ("T1", 3) not in rows and report.removed["unresolved"] == 1


def test_cross_check_reports_vehicle_position_differences():
    """vp_arrival_utc is the first position at or past the stop; diffs feed the report."""
    positions = [
        vp(local(8, 0), "T1", 1, "INCOMING_AT", local(7, 59, 50)),
        vp(local(8, 2, 30), "T1", 3, "IN_TRANSIT_TO", local(8, 1, 30)),  # past stop 1
        vp(local(8, 7, 30), "T1", 7, "IN_TRANSIT_TO", local(8, 7, 20)),  # past stop 3
    ]
    rows, report = run(t1_run(), positions)
    assert rows[("T1", 1)]["vp_arrival_utc"] == local(8, 1, 30)
    assert rows[("T1", 3)]["vp_arrival_utc"] == local(8, 7, 20)
    assert rows[("T1", 7)]["vp_arrival_utc"] is None
    assert sorted(report.vp_abs_diff_s) == [30.0, 40.0]
    assert rc.cross_check_stats(report.vp_abs_diff_s) == (2, 35.0, 39.0)


def test_cross_check_stats_empty():
    """No pairs gives n=0 and no statistics."""
    assert rc.cross_check_stats(np.empty(0)) == (0, None, None)


def test_vehicle_positions_from_another_service_date_are_ignored():
    """The same trip_id a day later is outside the trip's window and is not used."""
    tomorrow = local(8, 2, 30) + timedelta(days=1)
    rows, _ = run(t1_run(), [vp(tomorrow, "T1", 7, "STOPPED_AT")])
    assert all(r["vp_arrival_utc"] is None for r in rows.values())


def test_empty_input_gives_empty_table():
    """No trip_updates for the date gives an empty arrivals table and zero counts."""
    rows, report = run([filler(local(8, 0))])
    assert rows == {} and report.reconstructed == 0


def gtfs_zip(path: Path) -> Path:
    """Write a tiny GTFS zip (stop_times with a blank arrival_time and a 25:10 time; each trip
    starts at an origin stop_sequence 0)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T1,07:55:00,07:55:00,S0,0\n"
            "T1,08:00:00,08:00:00,S1,1\n"
            "T1,,08:05:00,S3,3\n"
            "T1,08:10:00,08:10:00,S7,7\n"
            "T2,25:00:00,25:00:00,N0,0\n"
            "T2,25:10:00,25:10:00,N1,1\n",
        )
        archive.writestr("trips.txt", "route_id,service_id,trip_id\nR1,1,T1\nR2,1,T2\n")
    return path


def test_load_schedule_parses_times_and_falls_back_to_departure(tmp_path):
    """Blank arrival_time uses departure_time; 25:10:00 is 90600 s; route_id from trips.txt."""
    schedule = rc.load_schedule(gtfs_zip(tmp_path / "2026-11-01" / "google_transit.zip"))
    by_key = schedule.set_index(["trip_id", "stop_sequence"])
    assert by_key.loc[("T1", 3), "arrival_s"] == 8 * 3600 + 300
    assert by_key.loc[("T2", 1), "arrival_s"] == 90600
    assert by_key.loc[("T2", 1), "route_id"] == "R2"


def test_read_source(tmp_path):
    """SOURCE.txt names are joined with "+"; a missing file gives None."""
    (tmp_path / "2026-11-05").mkdir()
    (tmp_path / "2026-11-05" / "SOURCE.txt").write_text("translink\ntransitland\n")
    assert rc.read_source(tmp_path, DAY) == "translink+transitland"
    assert rc.read_source(tmp_path, date(2026, 11, 6)) is None


def write_day(root: Path) -> None:
    """Write T1's polls as part files, SOURCE.txt and two static versions under root/data."""
    parsed = root / "data" / "parsed"
    by_poll: dict[datetime, list[dict]] = {}
    for r in t1_run():
        by_poll.setdefault(r["poll_time_utc"], []).append(r)
    for poll, rows in by_poll.items():
        folder = parsed / f"{poll:%Y-%m-%d}" / "trip_updates"
        write_part(rows, folder, poll, TRIP_UPDATE_SCHEMA)
    poll = local(8, 2, 30)
    folder = parsed / f"{poll:%Y-%m-%d}" / "vehicle_positions"
    write_part([vp(poll, "T1", 3, "IN_TRANSIT_TO")], folder, poll, VEHICLE_POSITION_SCHEMA)
    raw = root / "data" / "raw" / "2026-11-05"
    raw.mkdir(parents=True)
    (raw / "SOURCE.txt").write_text("transitland\n")
    static = root / "data" / "static"
    gtfs_zip(static / "2026-11-01" / "google_transit.zip")
    newer = gtfs_zip(static / "2026-11-06" / "google_transit.zip")  # after DAY: must not be used
    with zipfile.ZipFile(newer, "w") as archive:
        archive.writestr("stop_times.txt", "trip_id,arrival_time,stop_id,stop_sequence\n")
        archive.writestr("trips.txt", "route_id,trip_id\n")


def test_build_day_writes_labels_from_files(tmp_path):
    """build_day reads parts, picks the static version in effect, and writes the parquet."""
    write_day(tmp_path)
    data = tmp_path / "data"
    path, report = rc.build_day(
        DAY, data / "parsed", data / "raw", data / "static", data / "labels"
    )
    assert path == data / "labels" / "2026-11-05.parquet"
    assert report.static_version == "2026-11-01"
    table = pq.read_table(path)
    assert table.schema.equals(ARRIVALS_SCHEMA) and table.num_rows == 3
    assert set(table["source"].to_pylist()) == {"transitland"}
    assert table["vp_arrival_utc"].to_pylist()[0] == local(8, 2, 30)


def test_build_day_without_static_raises(tmp_path):
    """No static version on or before the date is an error."""
    with pytest.raises(FileNotFoundError, match="no static GTFS"):
        rc.build_day(DAY, tmp_path, tmp_path, tmp_path / "static", tmp_path / "labels")


def test_load_polls_without_files_is_empty(tmp_path):
    """A date with no parsed folders gives an empty table with the feed schema."""
    table = rc.load_polls(tmp_path, DAY, "trip_updates")
    assert table.num_rows == 0 and table.schema.equals(TRIP_UPDATE_SCHEMA)


def test_cli_prints_cleaning_table_and_cross_check(tmp_path, capsys):
    """The CLI prints each rule with count and percent, the final rows and the cross-check."""
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    write_day(tmp_path)
    assert build_labels.main(["--start", "2026-11-05", "--end", "2026-11-06"], tmp_path) == 0
    out = capsys.readouterr().out
    assert "service date 2026-11-05  static GTFS 2026-11-01" in out
    for rule in rc.RULES:
        assert rule in out
    assert "final" in out and "vehicle-position cross-check: n=1" in out
    assert "no trip_updates parsed for this date" in out  # 2026-11-06
    assert "all dates: vehicle-position cross-check" in out


def test_cli_data_root_reads_and_writes_outside_repo(tmp_path, capsys):
    """--data-root reads parsed/raw/static from that folder and writes labels there."""
    repo, server = tmp_path / "repo", tmp_path / "server"
    shutil.copytree(REPO / "configs", repo / "configs")
    write_day(server)  # writes server/data/{parsed,raw,static}
    data_root = server / "data"
    args = ["--start", "2026-11-05", "--end", "2026-11-05", "--data-root", str(data_root)]
    assert build_labels.main(args, repo) == 0
    assert "static GTFS 2026-11-01" in capsys.readouterr().out
    assert pq.read_table(data_root / "labels" / "2026-11-05.parquet").num_rows == 3
    assert not (repo / "data").exists()


def test_data_dirs_default_and_override(tmp_path):
    """Without --data-root the configured repo paths are used; with it, <data-root>/<name>."""
    paths = {"parsed_dir": "data/parsed", "raw_dir": "data/raw", "static_dir": "data/static"}
    default = build_labels.data_dirs(paths, tmp_path)
    assert default["parsed_dir"] == tmp_path / "data" / "parsed"
    assert default["labels_dir"] == tmp_path / "data" / "labels"
    moved = build_labels.data_dirs(paths, tmp_path, tmp_path / "copy")
    assert moved == {
        "parsed_dir": tmp_path / "copy" / "parsed",
        "raw_dir": tmp_path / "copy" / "raw",
        "static_dir": tmp_path / "copy" / "static",
        "labels_dir": tmp_path / "copy" / "labels",
    }
    args = build_labels.parse_args(["--start", "2026-11-05", "--end", "2026-11-05"])
    assert args.data_root is None


def test_cli_rejects_end_before_start():
    """--end before --start is a usage error."""
    with pytest.raises(SystemExit):
        build_labels.parse_args(["--start", "2026-11-06", "--end", "2026-11-05"])


# --- trips vanishing from the feed, and last stops ---------------------------------------------


def vanishing_polls(listed_until, predictions):
    """Polls every 150 s from 07:55 to 08:20 (filler keeps them going); T1 is listed with
    predictions {seq: time} only up to listed_until, then vanishes from the feed."""
    rows, poll = [], local(7, 55)
    while poll <= local(8, 20):
        rows.append(filler(poll))
        if poll <= listed_until:
            rows += [tu(poll, "T1", seq, pred) for seq, pred in predictions.items()]
        poll += timedelta(seconds=150)
    return rows


def test_finished_trip_last_listed_stop_gets_a_label():
    """T1 vanishes right after the 08:10 poll that still lists its last stop (seq 7), predicted
    for 08:12:30: polling goes on and the prediction is 2.5 min ahead, so it is labelled."""
    rows, report = run(vanishing_polls(local(8, 10), {7: local(8, 12, 30)}))
    assert rows[("T1", 7)]["observed_arrival_utc"] == local(8, 12, 30)
    assert rows[("T1", 7)]["label_source"] == "trip_update"
    assert report.removed["unresolved"] == 0


def test_trip_vanishing_mid_route_with_far_predictions_stays_unresolved():
    """T1 vanishes after the 07:57:30 poll. Stop 1 was predicted 3.5 min ahead (labelled); stop 3
    (11.5 min ahead) and stop 7 (15 min ahead) are left unresolved, though polling went on."""
    preds = {1: local(8, 1), 3: local(8, 9), 7: local(8, 12, 30)}
    rows, report = run(vanishing_polls(local(7, 57, 30), preds))
    assert rows[("T1", 1)]["observed_arrival_utc"] == local(8, 1)
    assert ("T1", 3) not in rows and ("T1", 7) not in rows
    assert report.removed["unresolved"] == 2


def test_trip_vanishing_into_a_polling_gap_gets_no_label():
    """T1 is last listed at 08:10 with seq 7 predicted 08:12:30, then polling pauses for 20 min
    (inside T1's active window): polling did not go on, so its upcoming stop gets no label (the
    polling_gap rule removes the trip)."""
    rows_in = vanishing_polls(local(8, 10), {7: local(8, 12, 30)})
    rows_in = [r for r in rows_in if not (local(8, 10) < r["poll_time_utc"] < local(8, 30))]
    rows_in.append(filler(local(8, 30)))
    rows, report = run(rows_in)
    assert ("T1", 7) not in rows and report.removed["polling_gap"] == 1


def test_cancelled_trip_gets_no_labels_even_from_vehicle_positions():
    """A CANCELED trip that vanishes, with a vehicle reported STOPPED_AT its last stop, keeps no
    labels: every stop is removed as canceled_or_skipped."""
    preds = {1: local(8, 1), 3: local(8, 6, 40)}
    rows_in = [
        {**r, "schedule_relationship": "CANCELED"} if r["trip_id"] == "T1" else r
        for r in vanishing_polls(local(8, 0), preds)
    ]
    vps = [vp(local(8, 12, 30), "T1", 7, "STOPPED_AT", local(8, 12))]
    rows, report = run(rows_in, vps)
    assert not any(trip == "T1" for trip, _ in rows)
    assert report.removed["canceled_or_skipped"] == 3 and report.last_stop_vp == 1


def test_last_stop_never_listed_is_labelled_from_a_vehicle_stopped_at_it():
    """As in the real feed, trip_updates never list T1's last stop (seq 7). A vehicle seen
    STOPPED_AT seq 7 at 08:11:40 gives it a vehicle_position label; without one there is no
    row for it (it is not counted as unresolved either)."""
    preds = {1: local(8, 1), 3: local(8, 6, 40)}
    polls = vanishing_polls(local(8, 5), preds)
    vps = [
        vp(local(8, 10), "T1", 7, "IN_TRANSIT_TO", local(8, 9, 50)),
        vp(local(8, 12, 30), "T1", 7, "STOPPED_AT", local(8, 11, 40)),
    ]
    rows, report = run(polls, vps)
    last = rows[("T1", 7)]
    assert last["label_source"] == "vehicle_position" and last["time_source"] is None
    assert last["observed_arrival_utc"] == local(8, 11, 40)
    assert last["delay_s"] == 100 and last["stop_id"] == "S7"
    assert report.last_stop_vp == 1 and report.reconstructed == 3
    rows, report = run(polls)
    assert ("T1", 7) not in rows and report.last_stop_vp == 0
    assert report.reconstructed == 2 and report.removed["unresolved"] == 0
