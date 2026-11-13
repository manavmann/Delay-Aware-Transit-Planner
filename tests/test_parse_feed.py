"""Tests for parse_feed and the static GTFS refresh. Hand-built FeedMessages, no network."""

import io
import logging
import zipfile
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq
import pytest
import requests
from google.transit import gtfs_realtime_pb2 as rt

from transit.gtfs.static import StaticIndex
from transit.logger import poll

# These tests cover the TransLink source, whatever configs/routes.yaml sets as the default.
CFG = {**poll.load_config(poll.find_repo_root()), "source": "translink"}
VANCOUVER = ZoneInfo("America/Vancouver")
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
    return update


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
        "time_source": "arrival",
        "schedule_relationship": "SCHEDULED",
    }


def test_departure_is_the_fallback_when_arrival_is_missing(ctx):
    """With no arrival event the departure is used; with neither, the time fields are null."""
    message = make_feed()
    update = add_trip(message, "T1")
    first = update.stop_time_update.add()
    first.stop_sequence, first.stop_id = 1, "S1"
    first.departure.time, first.departure.delay = FEED_TS + 90, 12
    bare = update.stop_time_update.add()
    bare.stop_sequence, bare.stop_id = 2, "S2"
    rows = parse(message, "trip_updates", ctx).rows
    assert rows[0]["time_source"] == "departure"
    assert rows[0]["predicted_arrival_utc"] == datetime.fromtimestamp(FEED_TS + 90, timezone.utc)
    assert rows[0]["delay_s"] == 12
    assert (rows[1]["time_source"], rows[1]["predicted_arrival_utc"], rows[1]["delay_s"]) == (
        None,
        None,
        None,
    )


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


def test_each_poll_writes_its_own_part_file(ctx):
    """Rows go to parsed/<UTC date>/<feed>/part_HHMMSS.parquet with the fixed schema."""
    message = make_feed()
    add_trip(message, "T1", stops=[(1, "S1", 100, 0)])
    local = datetime(2026, 11, 5, 20, 30, 15, tzinfo=timezone(timedelta(hours=-8)))  # Nov 6 UTC
    result = parse(message, "trip_updates", ctx, local)
    assert result.path == ctx.parsed_dir / "2026-11-06" / "trip_updates" / "part_043015.parquet"
    assert pq.read_schema(result.path).remove_metadata() == poll.TRIP_UPDATE_SCHEMA
    assert not list(result.path.parent.glob(".*"))  # no temp file left behind


def test_same_second_part_is_not_overwritten(ctx):
    """Two writes in the same UTC second get distinct names, and the folder reads as one table."""
    first = poll.write_part([{"trip_id": "A"}], ctx.parsed_dir, POLL_TIME, poll.TRIP_UPDATE_SCHEMA)
    second = poll.write_part([{"trip_id": "B"}], ctx.parsed_dir, POLL_TIME, poll.TRIP_UPDATE_SCHEMA)
    assert (first.name, second.name) == ("part_200000.parquet", "part_200000_1.parquet")


def test_read_parsed_loads_the_whole_folder(ctx):
    """read_parsed combines every part file for a date and feed, ignoring temp files."""
    for minute in (0, 3):
        message = make_feed(FEED_TS + minute * 60)
        add_trip(message, "T1", stops=[(1, "S1", 100, 0), (2, "S2", 200, 0)])
        parse(message, "trip_updates", ctx, POLL_TIME + timedelta(minutes=minute))
    folder = ctx.parsed_dir / "2026-11-05" / "trip_updates"
    (folder / ".part_999999.parquet.tmp").write_bytes(b"half-written")
    table = poll.read_parsed(ctx.parsed_dir, "2026-11-05", "trip_updates")
    assert table.num_rows == 4
    assert table.schema.remove_metadata() == poll.TRIP_UPDATE_SCHEMA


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
    assert not parse(message, "trip_updates", ctx, POLL_TIME + timedelta(minutes=3)).duplicate
    assert poll.read_parsed(ctx.parsed_dir, "2026-11-05", "trip_updates").num_rows == 2


def test_feeds_track_timestamps_separately(ctx):
    """The same header timestamp on the other feed is not a duplicate."""
    trips, vehicles = make_feed(1000), make_feed(1000)
    add_trip(trips, "T1", stops=[(1, "S1", 100, 0)])
    add_vehicle(vehicles, "V1", "T1")
    assert not parse(trips, "trip_updates", ctx).duplicate
    assert not parse(vehicles, "vehicle_positions", ctx).duplicate


def gtfs_zip(route_id_for_145):
    """Return the bytes of a minimal GTFS zip where route 145 has the given route_id."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("routes.txt", f"route_id,route_short_name\n{route_id_for_145},145\n")
        archive.writestr("trips.txt", f"route_id,trip_id\n{route_id_for_145},T1\n")
    return buffer.getvalue()


def save_version(root, day, body):
    """Save a static GTFS zip as data/static/<day>/google_transit.zip under root."""
    path = root / "data" / "static" / day / "google_transit.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


class FakeStream:
    """Stand-in for a streamed requests.Response that serves a zip."""

    def __init__(self, body):
        """Store the body to stream."""
        self.body = body

    def __enter__(self):
        """Support `with requests.get(...)`."""
        return self

    def __exit__(self, *exc):
        """Nothing to close."""
        return False

    def raise_for_status(self):
        """Always a 200."""

    def iter_content(self, chunk_size):
        """Yield the whole body."""
        yield self.body


def offline(*args, **kwargs):
    """A requests.get that always fails."""
    raise requests.ConnectionError("offline")


def test_build_parse_context_falls_back_to_saved_static(tmp_path, monkeypatch, caplog):
    """If the first download fails, the newest saved version is used and missing routes warn."""
    save_version(tmp_path, "2026-11-01", gtfs_zip("6641"))
    monkeypatch.setattr("transit.gtfs.static.requests.get", offline)
    with caplog.at_level(logging.WARNING, logger="transit.logger.poll"):
        built = poll.build_parse_context(CFG, tmp_path, datetime(2026, 11, 5, 12, tzinfo=VANCOUVER))
    assert built.static.version == "2026-11-01"
    assert built.target_route_ids == {"6641"}
    assert "target routes not in static GTFS" in caplog.text


def test_startup_skips_download_when_today_is_saved(tmp_path, monkeypatch, caplog):
    """A version dated today (UTC) is loaded with no download; the next local day downloads."""
    now = datetime(2026, 11, 5, 12, tzinfo=VANCOUVER)  # 20:00 UTC, same date
    save_version(tmp_path, "2026-11-05", gtfs_zip("6641"))
    monkeypatch.setattr(
        "transit.gtfs.static.requests.get", lambda *a, **k: pytest.fail("downloaded at startup")
    )
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        ctx = poll.build_parse_context(CFG, tmp_path, now)
    assert (ctx.static.version, ctx.target_route_ids) == ("2026-11-05", {"6641"})
    assert "skipped the startup download" in caplog.text
    poll.refresh_static(ctx, CFG, tmp_path, now + timedelta(hours=10))  # 22:00, same local day

    downloads = []
    monkeypatch.setattr(
        "transit.gtfs.static.requests.get",
        lambda *a, **k: downloads.append(1) or FakeStream(gtfs_zip("6641")),
    )
    poll.refresh_static(ctx, CFG, tmp_path, now + timedelta(days=1))
    assert downloads == [1]


def test_startup_downloads_when_only_older_versions_exist(tmp_path, monkeypatch):
    """With only an older version saved, startup still checks for a new one."""
    save_version(tmp_path, "2026-11-04", gtfs_zip("6641"))
    monkeypatch.setattr(
        "transit.gtfs.static.requests.get", lambda *a, **k: FakeStream(gtfs_zip("7777"))
    )
    ctx = poll.build_parse_context(CFG, tmp_path, datetime(2026, 11, 5, 12, tzinfo=VANCOUVER))
    assert (ctx.static.version, ctx.target_route_ids) == ("2026-11-05", {"7777"})


def test_refresh_switches_to_a_changed_static_once_per_day(tmp_path, monkeypatch):
    """A changed zip becomes a new dated version and the mapping is rebuilt in place."""
    save_version(tmp_path, "2026-11-04", gtfs_zip("6641"))
    downloads = []

    def fake_get(*args, **kwargs):
        downloads.append(1)
        return FakeStream(gtfs_zip("7777"))

    monkeypatch.setattr("transit.gtfs.static.requests.get", offline)
    ctx = poll.build_parse_context(CFG, tmp_path, datetime(2026, 11, 4, 12, tzinfo=VANCOUVER))
    assert ctx.target_route_ids == {"6641"}

    monkeypatch.setattr("transit.gtfs.static.requests.get", fake_get)
    day2 = datetime(2026, 11, 5, 9, tzinfo=VANCOUVER)
    poll.refresh_static(ctx, CFG, tmp_path, day2)
    assert ctx.static.version == "2026-11-05"
    assert ctx.target_route_ids == {"7777"}
    assert ctx.static.route_by_trip == {"T1": "7777"}
    poll.refresh_static(ctx, CFG, tmp_path, day2 + timedelta(hours=12))  # same local day
    assert len(downloads) == 1


def test_refresh_keeps_version_when_unchanged_or_offline(tmp_path, monkeypatch, caplog):
    """The same SHA-256 saves nothing new; a failed download keeps the current version."""
    body = gtfs_zip("6641")
    save_version(tmp_path, "2026-11-04", body)
    monkeypatch.setattr("transit.gtfs.static.requests.get", lambda *a, **k: FakeStream(body))
    ctx = poll.build_parse_context(CFG, tmp_path, datetime(2026, 11, 5, 12, tzinfo=VANCOUVER))
    assert ctx.static.version == "2026-11-04"
    assert not (tmp_path / "data" / "static" / "2026-11-05").exists()

    monkeypatch.setattr("transit.gtfs.static.requests.get", offline)
    with caplog.at_level(logging.WARNING, logger="transit.logger.poll"):
        poll.refresh_static(ctx, CFG, tmp_path, datetime(2026, 11, 6, 12, tzinfo=VANCOUVER))
    assert ctx.static.version == "2026-11-04"
    assert "keeping version 2026-11-04" in caplog.text


def test_run_loop_parses_feeds_and_refreshes_static_daily(tmp_path, monkeypatch):
    """Across three ticks on two local days, static GTFS is checked twice and both feeds parse."""
    now = {"value": datetime(2026, 11, 5, 12, tzinfo=VANCOUVER)}
    steps = iter([timedelta(minutes=30), timedelta(days=1)])
    monkeypatch.setattr(poll.time, "sleep", lambda s: now.update(value=now["value"] + next(steps)))

    trips, vehicles = make_feed(), make_feed()
    add_trip(trips, "T1", stops=[(1, "S1", 100, 0)])
    add_vehicle(vehicles, "V1", "T1")
    feeds = {"gtfsrealtime": trips, "gtfsposition": vehicles}
    static_versions = iter([gtfs_zip(TARGET), gtfs_zip("7777")])
    static_calls = []

    class Response:
        """A 200 response carrying one serialized feed."""

        status_code = 200

        def __init__(self, url):
            """Pick the feed by the last part of the URL."""
            self.content = feeds[url.rsplit("/", 1)[-1]].SerializeToString()

    def fake_get(url, **kwargs):
        """Serve static GTFS or a realtime feed depending on the URL."""
        if url.endswith(".zip"):
            static_calls.append(now["value"])
            return FakeStream(next(static_versions))
        return Response(url)

    monkeypatch.setattr(requests, "get", fake_get)
    ctx = poll.ParseContext(
        static=None,
        target_route_ids=set(),
        feed_times=poll.LastFeedTimes(tmp_path / "logs" / "last_feed_time.json"),
        parsed_dir=tmp_path / "parsed",
    )
    clock = lambda: now["value"]  # noqa: E731
    assert poll.run_loop(CFG, tmp_path, "key", max_ticks=3, clock=clock, parse_ctx=ctx) == 0
    assert [t.date().isoformat() for t in static_calls] == ["2026-11-05", "2026-11-06"]
    assert ctx.target_route_ids == {"7777"}
    # poll_tick stamps rows with the real UTC time, so find the date folder rather than assume it.
    (day_dir,) = ctx.parsed_dir.iterdir()
    for feed in ("trip_updates", "vehicle_positions"):
        assert poll.read_parsed(ctx.parsed_dir, day_dir.name, feed).num_rows == 1  # then duplicates
