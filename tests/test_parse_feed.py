"""Tests for parse_feed, using hand-built FeedMessage objects. No network; files go to tmp_path."""

import logging
import zipfile
from datetime import datetime, timedelta, timezone

import pyarrow.parquet as pq
import pytest
import requests
from google.transit import gtfs_realtime_pb2 as rt

from transit.gtfs.static import StaticIndex
from transit.logger import poll

POLL_TIME = datetime(2026, 11, 5, 20, 0, tzinfo=timezone.utc)
FEED_TS = int(POLL_TIME.timestamp()) - 30
TARGET = "6641"  # internal route_id for public route 145 in this fake schedule

STATIC = StaticIndex(
    version="2026-11-05",
    route_ids_by_short_name={"145": frozenset({TARGET}), "99": frozenset({"999"})},
    route_by_trip={"T1": TARGET, "T2": "999", "T3": TARGET},
)


@pytest.fixture
def ctx(tmp_path):
    """Return a ParseContext that targets route 6641 and writes under tmp_path."""
    return poll.ParseContext(
        static=STATIC,
        target_route_ids={TARGET},
        feed_times=poll.LastFeedTimes(tmp_path / "logs" / "last_feed_time.json"),
        parsed_dir=tmp_path / "parsed",
    )


def make_feed(timestamp=FEED_TS):
    """Return an empty FeedMessage with a header timestamp."""
    message = rt.FeedMessage()
    message.header.gtfs_realtime_version = "2.0"
    message.header.timestamp = timestamp
    return message


def add_trip(message, trip_id, route_id="", stops=(), canceled=False):
    """Add a TripUpdate; each stop is (stop_sequence, stop_id, arrival_time, delay_s)."""
    entity = message.entity.add()
    entity.id = trip_id
    update = entity.trip_update
    update.trip.trip_id = trip_id
    update.trip.start_date = "20261105"
    if route_id:
        update.trip.route_id = route_id
    if canceled:
        update.trip.schedule_relationship = rt.TripDescriptor.CANCELED
    for seq, stop_id, arrival, delay in stops:
        stop = update.stop_time_update.add()
        stop.stop_sequence = seq
        stop.stop_id = stop_id
        stop.arrival.time = arrival
        stop.arrival.delay = delay


def add_vehicle(message, vehicle_id, trip_id, route_id=""):
    """Add a VehiclePosition stopped at stop_sequence 4."""
    entity = message.entity.add()
    entity.id = vehicle_id
    vehicle = entity.vehicle
    vehicle.vehicle.id = vehicle_id
    vehicle.trip.trip_id = trip_id
    if route_id:
        vehicle.trip.route_id = route_id
    vehicle.position.latitude = 49.278
    vehicle.position.longitude = -122.919
    vehicle.current_stop_sequence = 4
    vehicle.current_status = rt.VehiclePosition.STOPPED_AT
    vehicle.timestamp = FEED_TS - 10


def parse(message, feed, ctx, poll_time=POLL_TIME):
    """Serialize message and run parse_feed on the bytes."""
    return poll.parse_feed(message.SerializeToString(), feed, ctx, poll_time)


def test_trip_updates_filter_resolve_and_sort(ctx, caplog):
    """Only target routes are kept, missing route_ids come from trips.txt, stops are sorted."""
    message = make_feed()
    add_trip(message, "T1", stops=[(3, "S3", 300, 30), (1, "S1", 100, 10), (2, "S2", 200, 20)])
    add_trip(message, "T2", stops=[(1, "S1", 100, 0)])  # route 999 is not a target
    add_trip(message, "T9", route_id=TARGET, stops=[(1, "S1", 100, 0)])  # unknown, but has route
    add_trip(message, "T8", stops=[(1, "S1", 100, 0)])  # unknown and no route: dropped
    with caplog.at_level(logging.WARNING, logger="transit.logger.poll"):
        result = parse(message, "trip_updates", ctx)
    assert [(r["trip_id"], r["stop_sequence"]) for r in result.rows] == [
        ("T1", 1),
        ("T1", 2),
        ("T1", 3),
        ("T9", 1),
    ]
    assert {r["route_id"] for r in result.rows} == {TARGET}
    assert result.unknown_trips == {"T8", "T9"}
    assert "2 trips not in static GTFS" in caplog.text


def test_trip_update_row_values(ctx):
    """Timestamps are UTC datetimes and the stop fields carry through."""
    message = make_feed()
    add_trip(message, "T1", stops=[(1, "S1", FEED_TS + 60, 45)])
    (row,) = parse(message, "trip_updates", ctx).rows
    assert row == {
        "poll_time_utc": POLL_TIME,
        "feed_time_utc": datetime.fromtimestamp(FEED_TS, timezone.utc),
        "trip_id": "T1",
        "route_id": TARGET,
        "start_date": "20261105",
        "stop_id": "S1",
        "stop_sequence": 1,
        "predicted_arrival_utc": datetime.fromtimestamp(FEED_TS + 60, timezone.utc),
        "delay_s": 45,
        "schedule_relationship": "SCHEDULED",
    }


def test_canceled_trip_rows_are_marked(ctx):
    """A canceled trip's stop rows say CANCELED so label reconstruction can drop them."""
    message = make_feed()
    add_trip(message, "T1", stops=[(1, "S1", 100, 0)], canceled=True)
    assert parse(message, "trip_updates", ctx).rows[0]["schedule_relationship"] == "CANCELED"


def test_vehicle_position_rows(ctx):
    """Vehicles are filtered by resolved route and keep position, status and UTC timestamp."""
    message = make_feed()
    add_vehicle(message, "V1", "T3")
    add_vehicle(message, "V2", "T2")
    add_vehicle(message, "V3", "T7")  # not in static schedule
    result = parse(message, "vehicle_positions", ctx)
    (row,) = result.rows
    assert row["vehicle_id"] == "V1"
    assert row["route_id"] == TARGET
    assert row["latitude"] == pytest.approx(49.278)
    assert row["current_stop_sequence"] == 4
    assert row["current_status"] == "STOPPED_AT"
    assert row["timestamp_utc"] == datetime.fromtimestamp(FEED_TS - 10, timezone.utc)
    assert result.unknown_trips == {"T7"}


def test_parsed_file_uses_utc_date_and_schema(ctx):
    """Rows go to parsed/<UTC date>/<feed>.parquet with the fixed schema."""
    message = make_feed()
    add_trip(message, "T1", stops=[(1, "S1", 100, 0)])
    local = datetime(2026, 11, 5, 20, 30, tzinfo=timezone(timedelta(hours=-8)))  # Nov 6 UTC
    result = parse(message, "trip_updates", ctx, local)
    assert result.path == ctx.parsed_dir / "2026-11-06" / "trip_updates.parquet"
    assert pq.read_schema(result.path).remove_metadata() == poll.TRIP_UPDATE_SCHEMA


def test_duplicate_header_is_skipped_and_state_persists(ctx):
    """A header timestamp that is not newer is skipped, even after a restart."""
    message = make_feed(1000)
    add_trip(message, "T1", stops=[(1, "S1", 100, 0)])
    first = parse(message, "trip_updates", ctx)
    assert len(first.rows) == 1 and not first.duplicate
    assert parse(message, "trip_updates", ctx).duplicate

    ctx.feed_times = poll.LastFeedTimes(ctx.feed_times.path)  # simulate a restart
    message.header.timestamp = 999
    assert parse(message, "trip_updates", ctx).duplicate
    message.header.timestamp = 1001
    assert not parse(message, "trip_updates", ctx).duplicate
    assert pq.read_table(first.path).num_rows == 2


def test_feeds_track_timestamps_separately(ctx):
    """The same header timestamp on the other feed is not a duplicate."""
    trips, vehicles = make_feed(1000), make_feed(1000)
    add_trip(trips, "T1", stops=[(1, "S1", 100, 0)])
    add_vehicle(vehicles, "V1", "T1")
    assert not parse(trips, "trip_updates", ctx).duplicate
    assert not parse(vehicles, "vehicle_positions", ctx).duplicate


def write_gtfs_zip(path):
    """Write a minimal GTFS zip with one target route and one trip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("routes.txt", "route_id,route_short_name\n6641,145\n")
        archive.writestr("trips.txt", "route_id,trip_id\n6641,T1\n")


def test_build_parse_context_falls_back_to_older_static(tmp_path, monkeypatch, caplog):
    """If today's download fails, the newest earlier version is used and missing routes warn."""
    write_gtfs_zip(tmp_path / "data" / "static" / "2026-11-01" / "google_transit.zip")

    def offline(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("transit.gtfs.static.requests.get", offline)
    cfg = poll.load_config(poll.find_repo_root())
    with caplog.at_level(logging.WARNING, logger="transit.logger.poll"):
        built = poll.build_parse_context(cfg, tmp_path, POLL_TIME)
    assert built.static.version == "2026-11-01"
    assert built.target_route_ids == {"6641"}
    assert "target routes not in static GTFS" in caplog.text


def test_run_loop_parses_each_feed(tmp_path, ctx, monkeypatch):
    """A real-mode tick with fake responses saves raw bytes and writes both parsed files."""
    trips, vehicles = make_feed(), make_feed()
    add_trip(trips, "T1", stops=[(1, "S1", 100, 0)])
    add_vehicle(vehicles, "V1", "T1")
    bodies = {"gtfsrealtime": trips, "gtfsposition": vehicles}

    class Response:
        status_code = 200

        def __init__(self, url):
            self.content = bodies[url.rsplit("/", 1)[-1]].SerializeToString()

    monkeypatch.setattr(poll.requests, "get", lambda url, **kwargs: Response(url))
    cfg = poll.load_config(poll.find_repo_root())
    noon = lambda: datetime(2026, 11, 5, 12)  # noqa: E731 - in service hours
    assert poll.run_loop(cfg, tmp_path, "key", max_ticks=1, clock=noon, parse_ctx=ctx) == 0
    parsed = sorted(p.name for p in ctx.parsed_dir.rglob("*.parquet"))
    assert parsed == ["trip_updates.parquet", "vehicle_positions.parquet"]
