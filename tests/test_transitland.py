"""Tests for the Transitland realtime source. requests.get is faked; nothing touches the network."""

import gzip
import importlib.util
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from google.transit import gtfs_realtime_pb2 as rt

from transit.gtfs.static import StaticIndex
from transit.logger import poll

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "live_check.py"
spec = importlib.util.spec_from_file_location("live_check", SCRIPT)
live_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_check)

REAL_CFG = poll.load_config(poll.find_repo_root())
# Pin both sources explicitly, so these tests do not depend on the configured default.
CFG = {**REAL_CFG, "source": "translink"}
TL_CFG = {**REAL_CFG, "source": "transitland"}
SECRET = "not-a-real-transitland-key"
NOON = datetime(2026, 11, 11, 12)
VANCOUVER = ZoneInfo("America/Vancouver")


class FakeClock:
    """A Vancouver clock that only moves when the patched time.sleep is called."""

    def __init__(self, start):
        """Start at the given aware datetime and record every sleep."""
        self.now = start
        self.sleeps = []

    def __call__(self):
        """Return the current fake time."""
        return self.now

    def sleep(self, seconds):
        """Record the sleep and move the clock forward by it."""
        self.sleeps.append(seconds)
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def posts(monkeypatch):
    """Capture Discord posts made through requests.post."""
    sent = []

    class Ok:
        def raise_for_status(self):
            """A 2xx response."""

    monkeypatch.setattr(poll.requests, "post", lambda url, **kw: sent.append(kw["json"]) or Ok())
    return sent


class Response:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status_code, content=b""):
        """Store the status code and body."""
        self.status_code = status_code
        self.content = content


def fake_get(monkeypatch, response):
    """Make requests.get return response and record (url, kwargs) for every call."""
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(poll.requests, "get", get)
    return calls


def trip_update_feed(timestamp=1_800_000_000):
    """Return serialized GTFS-RT bytes with one trip update for trip T1 (route 145)."""
    message = rt.FeedMessage()
    message.header.gtfs_realtime_version = "2.0"
    message.header.timestamp = timestamp
    update = message.entity.add(id="e1").trip_update
    update.trip.trip_id = "T1"
    stop = update.stop_time_update.add(stop_sequence=1, stop_id="S1")
    stop.arrival.time = timestamp + 60
    return message.SerializeToString()


def transitland_fetch(tmp_path, **kwargs):
    """Call request_feed the way the logger does for the Transitland source."""
    settings = poll.source_settings(TL_CFG)
    counter = poll.Counter(tmp_path / "count.json", lambda: NOON)
    raw = poll.request_feed(
        "trip_updates",
        settings["feeds"]["trip_updates"],
        SECRET,
        counter,
        safety_cap=settings["safety_cap"],
        key_in=settings["key_in"],
        no_retry=settings["no_retry"],
        **kwargs,
    )
    return raw, counter


@pytest.fixture
def ctx(tmp_path):
    """Return a ParseContext where route 145 is route_id 6658 and trip T1 runs on it."""
    return poll.ParseContext(
        static=StaticIndex("2026-11-12", {"145": frozenset({"6658"})}, {"T1": "6658"}),
        target_route_ids={"6658"},
        feed_times=poll.LastFeedTimes(tmp_path / "logs" / "last_feed_time.json"),
        parsed_dir=tmp_path / "parsed",
    )


def test_source_settings_default_and_transitland():
    """The config default is transitland; each source has its own feeds, key and counters."""
    assert REAL_CFG["source"] == "transitland"
    assert poll.source_settings(REAL_CFG)["name"] == "transitland"
    translink = poll.source_settings(CFG)
    assert translink.get("monthly_cap") is None
    assert translink["feeds"] == CFG["api"]["feeds"]
    assert translink["counter_file"] == CFG["paths"]["counter_file"]
    assert translink["key_env"] == "TRANSLINK_API_KEY" and translink["key_in"] == "query"
    tl = poll.source_settings(CFG, "transitland")
    assert tl == poll.source_settings(TL_CFG)
    assert tl["key_env"] == "TRANSITLAND_API_KEY" and tl["key_in"] == "header"
    assert tl["counter_file"] != translink["counter_file"]
    assert tl["safety_cap"] == 990
    assert tl["monthly_cap"] == 48000
    assert tl["monthly_counter_file"] not in (tl["counter_file"], translink["counter_file"])
    base = "https://transit.land/api/v2/rest/feeds/f-translink~rt/download_latest_rt/"
    assert tl["feeds"] == {
        "trip_updates": base + "trip_updates.pb",
        "vehicle_positions": base + "vehicle_positions.pb",
    }
    with pytest.raises(ValueError, match="unknown realtime source"):
        poll.source_settings(CFG, "other")


def test_transitland_cap_defaults_to_990_and_is_configurable():
    """Leaving the caps out gives 990; a configured cap wins."""
    block = {k: v for k, v in CFG["transitland"].items() if k not in ("safety_cap", "daily_cap")}
    assert poll.source_settings({**CFG, "transitland": block}, "transitland")["safety_cap"] == 990
    lowered = {**CFG["transitland"], "safety_cap": 150}
    assert poll.source_settings({**CFG, "transitland": lowered}, "transitland")["safety_cap"] == 150


def test_transitland_sends_key_in_header_not_url(tmp_path, monkeypatch):
    """The key goes in the apikey header; no query parameters are sent."""
    calls = fake_get(monkeypatch, Response(200, b"feed bytes"))
    raw, counter = transitland_fetch(tmp_path)
    assert raw == b"feed bytes" and counter.count == 1
    [(url, kwargs)] = calls
    assert kwargs["headers"] == {"apikey": SECRET}
    assert "params" not in kwargs and SECRET not in url


def test_translink_still_sends_key_as_query_parameter(tmp_path, monkeypatch):
    """The TransLink request is unchanged: apikey query parameter, no headers."""
    calls = fake_get(monkeypatch, Response(200, b"x"))
    counter = poll.Counter(tmp_path / "count.json", lambda: NOON)
    poll.request_feed("trip_updates", "https://example.test", SECRET, counter, safety_cap=990)
    [(_, kwargs)] = calls
    assert kwargs["params"] == {"apikey": SECRET} and "headers" not in kwargs


@pytest.mark.parametrize(
    "status, error, meaning",
    [
        (401, poll.AuthError, "key, plan or feed license does not allow realtime download"),
        (403, poll.AuthError, "key, plan or feed license does not allow realtime download"),
        (404, poll.FeedError, "no cached realtime snapshot for this feed"),
    ],
)
def test_transitland_401_403_404_not_retried(tmp_path, monkeypatch, status, error, meaning):
    """Each raises after exactly one counted request, with the status's meaning."""
    calls = fake_get(monkeypatch, Response(status))
    with pytest.raises(error) as caught:
        transitland_fetch(tmp_path, retries=2)
    assert str(caught.value) == f"HTTP {status} ({meaning}, not retried)"
    assert type(caught.value) is error  # 404 is not an auth failure
    assert len(calls) == 1
    assert poll.Counter(tmp_path / "count.json", lambda: NOON).count == 1


def test_transitland_500_is_still_retried(tmp_path, monkeypatch):
    """Other errors keep the normal retry rule; every attempt is counted."""
    calls = fake_get(monkeypatch, Response(500))
    with pytest.raises(poll.FeedError, match="HTTP 500 after 3 attempts"):
        transitland_fetch(tmp_path, retries=2)
    assert len(calls) == 3


def test_translink_404_keeps_old_behaviour(tmp_path, monkeypatch):
    """For TransLink a 404 is retried as before; only 401/403 stop at once."""
    calls = fake_get(monkeypatch, Response(404))
    counter = poll.Counter(tmp_path / "count.json", lambda: NOON)
    with pytest.raises(poll.FeedError, match="after 3 attempts"):
        poll.request_feed("trip_updates", "https://example.test", SECRET, counter, safety_cap=990)
    assert len(calls) == 3


def test_poll_tick_transitland_saves_same_raw_and_records_source(tmp_path, monkeypatch, caplog):
    """Transitland bytes are saved exactly like TransLink's, and SOURCE.txt names the source."""
    body = trip_update_feed()
    calls = fake_get(monkeypatch, Response(200, body))
    counter = poll.Counter(tmp_path / "tl_count.json", lambda: NOON)
    caplog.set_level(logging.INFO, logger="transit.logger.poll")
    outcomes = poll.poll_tick(TL_CFG, tmp_path / "raw", SECRET, counter, dry_run=False)
    assert outcomes == {"trip_updates": "ok", "vehicle_positions": "ok"}
    assert [url for url, _ in calls] == list(CFG["transitland"]["feeds"].values())
    saved = sorted((tmp_path / "raw").rglob("*.pb.gz"))
    assert [p.name.split("_")[0] for p in saved] == ["trip", "vehicle"]
    assert all(gzip.decompress(p.read_bytes()) == body for p in saved)
    assert (saved[0].parent / "SOURCE.txt").read_text(encoding="utf-8") == "transitland\n"
    assert SECRET not in caplog.text and "transit.land" not in caplog.text


def test_poll_tick_transitland_logs_meaning_of_404(tmp_path, monkeypatch, caplog):
    """A 404 is logged as 'no cached realtime snapshot' and is not an auth outcome."""
    fake_get(monkeypatch, Response(404))
    counter = poll.Counter(tmp_path / "tl_count.json", lambda: NOON)
    outcomes = poll.poll_tick(TL_CFG, tmp_path / "raw", SECRET, counter, dry_run=False)
    assert outcomes == {"trip_updates": "error", "vehicle_positions": "error"}
    assert caplog.text.count("no cached realtime snapshot for this feed, not retried") == 2
    assert counter.count == 2


def test_record_source_lists_each_source_once(tmp_path):
    """A day with both sources lists both; repeats are not added."""
    for name in ["translink", "transitland", "translink"]:
        path = poll.record_source(tmp_path, name)
    assert path.read_text(encoding="utf-8") == "translink\ntransitland\n"


def test_run_loop_uses_a_separate_counter_per_source(tmp_path, monkeypatch):
    """A transitland dry run counts in its own file and leaves TransLink's counter alone."""
    monkeypatch.setattr(poll.time, "sleep", lambda s: None)
    poll.run_loop(TL_CFG, tmp_path, None, dry_run=True, interval_s=150, max_ticks=1)
    assert (tmp_path / CFG["transitland"]["counter_file"]).exists()
    assert not (tmp_path / CFG["paths"]["counter_file"]).exists()


def test_main_asks_for_the_transitland_key(tmp_path, monkeypatch, capsys):
    """With source: transitland, the poller needs TRANSITLAND_API_KEY, not TransLink's key."""
    monkeypatch.setattr(poll, "load_config", lambda root: TL_CFG)
    monkeypatch.setattr(poll, "load_dotenv", lambda path: None)
    monkeypatch.delenv("TRANSITLAND_API_KEY", raising=False)
    monkeypatch.setenv("TRANSLINK_API_KEY", "set-but-not-used")
    assert poll.main([]) == 2
    assert "TRANSITLAND_API_KEY is not set" in capsys.readouterr().err


def test_live_check_transitland_success(tmp_path, ctx, monkeypatch, capsys):
    """One request per feed to Transitland; prints status, header time and rows, no secrets."""
    calls = fake_get(monkeypatch, Response(200, trip_update_feed()))
    code = live_check.run(CFG, tmp_path, SECRET, ctx, lambda: NOON, "transitland")
    out = capsys.readouterr().out
    assert code == 0
    assert [url for url, _ in calls] == list(CFG["transitland"]["feeds"].values())
    assert all(kwargs["headers"] == {"apikey": SECRET} for _, kwargs in calls)
    assert "source: transitland" in out and out.count("HTTP status: 200") == 2
    assert "feed header timestamp: 2027-01-15 08:00:00 UTC" in out
    assert "rows kept (target routes): 1" in out and "target routes seen: ['145']" in out
    assert SECRET not in out and "transit.land" not in out and "f-translink" not in out
    assert poll.Counter(tmp_path / CFG["transitland"]["counter_file"], lambda: NOON).count == 2
    assert not (tmp_path / CFG["paths"]["counter_file"]).exists()


def test_live_check_transitland_404_one_request_each(tmp_path, ctx, monkeypatch, capsys):
    """A 404 is reported with its meaning after exactly one request per feed."""
    calls = fake_get(monkeypatch, Response(404))
    code = live_check.run(CFG, tmp_path, SECRET, ctx, lambda: NOON, "transitland")
    out = capsys.readouterr().out
    assert code == 1 and len(calls) == 2
    assert out.count("HTTP 404 (no cached realtime snapshot for this feed, not retried)") == 2
    assert SECRET not in out and "transit.land" not in out


def test_live_check_reports_non_protobuf_body(tmp_path, ctx, monkeypatch, capsys):
    """A 200 whose body is not GTFS-RT is kept raw and reported, not crashed on."""
    fake_get(monkeypatch, Response(200, b"\xff\xff not protobuf"))
    code = live_check.run(CFG, tmp_path, SECRET, ctx, lambda: NOON, "transitland")
    assert code == 1
    assert "not a valid GTFS-Realtime protobuf" in capsys.readouterr().out
    assert list((tmp_path / "data" / "raw").rglob("*.pb.gz"))


def test_live_check_source_flag():
    """--source accepts only the known sources."""
    with pytest.raises(SystemExit):
        live_check.main(["--source", "other"])


def test_monthly_counter_uses_the_vancouver_calendar_month(tmp_path):
    """23:30 on Nov 30 local is already Dec 1 in UTC but still counts for November."""
    clock = FakeClock(datetime(2026, 11, 30, 23, 30, tzinfo=VANCOUVER))
    monthly = poll.MonthlyCounter(tmp_path / "month.json", clock)
    monthly.increment()
    monthly.increment()
    assert monthly.count == 2
    assert poll.MonthlyCounter(tmp_path / "month.json", clock).count == 2  # survives a restart
    clock.now = datetime(2026, 12, 1, 0, 0, tzinfo=VANCOUVER)
    assert monthly.count == 0
    assert poll.MonthlyCounter(tmp_path / "month.json", clock).count == 0


def test_seconds_until_next_month():
    """MONTHLY_CAP_STOP waits until 00:05 local on the 1st of the next month."""
    mid_november = datetime(2026, 11, 15, 12, 0, tzinfo=VANCOUVER)
    assert poll.seconds_until_next_month(mid_november) == 15 * 86400 + 12 * 3600 + 5 * 60
    new_years_eve = datetime(2026, 12, 31, 23, 0, tzinfo=VANCOUVER)
    assert poll.seconds_until_next_month(new_years_eve) == 3900


def test_monthly_cap_is_checked_before_the_daily_cap(tmp_path, monkeypatch):
    """At the monthly cap nothing is requested or counted, even with daily budget left."""
    calls = fake_get(monkeypatch, Response(200, b"x"))
    clock = FakeClock(datetime(2026, 11, 20, 9, 0, tzinfo=VANCOUVER))
    daily = poll.Counter(tmp_path / "day.json", clock)
    monthly = poll.MonthlyCounter(tmp_path / "month.json", clock)
    for _ in range(3):
        monthly.increment()
    with pytest.raises(poll.MonthlyCapReached, match="3 requests this month, monthly cap is 3"):
        poll.request_feed(
            "trip_updates", "https://example.test", SECRET, daily, safety_cap=990,
            monthly=monthly, monthly_cap=3,
        )  # fmt: skip
    assert issubclass(poll.MonthlyCapReached, poll.BudgetExhausted)
    assert calls == [] and daily.count == 0 and monthly.count == 3


def test_retries_count_toward_the_monthly_cap(tmp_path, monkeypatch):
    """Every attempt, including retries, is counted in both the daily and monthly counters."""
    fake_get(monkeypatch, Response(500))
    clock = FakeClock(datetime(2026, 11, 20, 9, 0, tzinfo=VANCOUVER))
    daily = poll.Counter(tmp_path / "day.json", clock)
    monthly = poll.MonthlyCounter(tmp_path / "month.json", clock)
    with pytest.raises(poll.FeedError):
        poll.request_feed(
            "trip_updates", "https://example.test", SECRET, daily, safety_cap=990, retries=2,
            monthly=monthly, monthly_cap=48000,
        )  # fmt: skip
    assert daily.count == 3 and monthly.count == 3


def test_monthly_cap_stop_sleeps_until_the_1st_and_resumes(tmp_path, monkeypatch, posts, caplog):
    """At the monthly cap the loop logs MONTHLY_CAP_STOP, notifies, sleeps to Dec 1 00:05."""
    cfg = {**TL_CFG, "transitland": {**TL_CFG["transitland"], "monthly_cap": 2}}
    clock = FakeClock(datetime(2026, 11, 30, 22, 0, tzinfo=VANCOUVER))
    monkeypatch.setattr(poll.time, "sleep", clock.sleep)
    calls = []
    monkeypatch.setattr(
        poll.requests, "get", lambda *a, **k: calls.append(clock()) or Response(200, b"feed")
    )
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        code = poll.run_loop(
            cfg, tmp_path, SECRET, max_ticks=3, clock=clock, webhook_url="https://discord.test/x"
        )
    assert code == 0
    assert "MONTHLY_CAP_STOP 2 requests this month, monthly cap is 2" in caplog.text
    assert "BUDGET_STOP" not in caplog.text
    assert len(posts) == 1 and posts[0]["content"].startswith("MONTHLY_CAP_STOP")
    assert [c.month for c in calls] == [11, 11, 12, 12]
    resumed = calls[2] - datetime(2026, 12, 1, 0, 5, tzinfo=VANCOUVER)
    assert abs(resumed.total_seconds()) < 1
    assert "requests_month=2/2" in caplog.text
    month_file = tmp_path / cfg["transitland"]["monthly_counter_file"]
    assert '"date": "2026-12"' in month_file.read_text(encoding="utf-8")


def test_daily_cap_still_applies_with_a_monthly_cap(tmp_path, monkeypatch, caplog):
    """The 990/day cap still stops the day (BUDGET_STOP) well under the monthly cap."""
    cfg = {**TL_CFG, "transitland": {**TL_CFG["transitland"], "safety_cap": 2}}
    clock = FakeClock(datetime(2026, 11, 20, 23, 0, tzinfo=VANCOUVER))
    monkeypatch.setattr(poll.time, "sleep", clock.sleep)
    fake_get(monkeypatch, Response(200, b"feed"))
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        poll.run_loop(cfg, tmp_path, SECRET, max_ticks=2, clock=clock)
    assert "BUDGET_STOP 2 requests today" in caplog.text
    assert "MONTHLY_CAP_STOP" not in caplog.text


def test_live_check_respects_the_monthly_cap(tmp_path, ctx, monkeypatch, capsys):
    """With the month's count at the cap, live_check makes no request."""
    month_file = tmp_path / TL_CFG["transitland"]["monthly_counter_file"]
    month_file.parent.mkdir(parents=True)
    month_file.write_text('{"date": "2026-11", "count": 48000}', encoding="utf-8")
    calls = fake_get(monkeypatch, Response(200, trip_update_feed()))
    code = live_check.run(TL_CFG, tmp_path, SECRET, ctx, lambda: NOON, "transitland")
    out = capsys.readouterr().out
    assert code == 1 and calls == []
    assert out.count("48000 requests this month, monthly cap is 48000") == 2
