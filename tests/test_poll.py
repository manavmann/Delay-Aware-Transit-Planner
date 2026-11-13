"""Tests for the logger skeleton. Everything writes under tmp_path, never the real logs/."""

import gzip
import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
import requests

from transit.logger import poll

# These tests cover the TransLink source, whatever configs/routes.yaml sets as the default.
CFG = {**poll.load_config(poll.find_repo_root()), "source": "translink"}
SECRET = "not-a-real-key"


def at(hour, minute=0, day=5):
    """Return a naive local datetime on a day in Nov 2026."""
    return datetime(2026, 11, day, hour, minute)


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status_code, content=b""):
        """Store the status code and body."""
        self.status_code = status_code
        self.content = content


@pytest.fixture
def counter(tmp_path):
    """Return a Counter stored under tmp_path with a fixed clock."""
    return poll.Counter(tmp_path / "count.json", lambda: at(12))


def fetch(counter, **kwargs):
    """Call request_feed with test defaults."""
    kwargs.setdefault("safety_cap", 990)
    return poll.request_feed("trip_updates", "https://example.test", SECRET, counter, **kwargs)


@pytest.mark.parametrize(
    "hour, minute, expected",
    [(0, 59, True), (1, 0, False), (4, 59, False), (5, 0, True)],
)
def test_blackout_boundaries(hour, minute, expected):
    """01:00 and 04:59 are blackout; 00:59 and 05:00 are in service."""
    assert poll.in_service(at(hour, minute), 5, 1) is expected


def test_seconds_until_service():
    """03:00 is two hours from service, and after 05:00 the wait runs to tomorrow."""
    assert poll.seconds_until_service(at(3)) == 7200
    assert poll.seconds_until_service(at(6)) == 23 * 3600


def test_seconds_until_service_across_dst_end():
    """When a clock falls back, 01:30 happens twice and the real wait differs by an hour.

    Uses Los Angeles because B.C. no longer changes its clocks.
    """
    zone = ZoneInfo("America/Los_Angeles")
    first = datetime(2026, 11, 1, 1, 30, tzinfo=zone, fold=0)
    second = datetime(2026, 11, 1, 1, 30, tzinfo=zone, fold=1)
    assert poll.seconds_until_service(first) == 4.5 * 3600
    assert poll.seconds_until_service(second) == 3.5 * 3600


def test_counter_increments_and_survives_restart(tmp_path):
    """The count persists to disk and a new Counter reads it back."""
    path = tmp_path / "logs" / "count.json"
    first = poll.Counter(path, lambda: at(12))
    assert first.increment() == 1
    assert first.increment() == 2
    assert poll.Counter(path, lambda: at(13)).count == 2


def test_counter_resets_on_new_date(tmp_path):
    """The count returns to zero when the local date changes, including after a restart."""
    path = tmp_path / "count.json"
    now = {"value": at(23, day=5)}
    live = poll.Counter(path, lambda: now["value"])
    live.increment()
    now["value"] = at(0, day=6)
    assert live.count == 0
    assert poll.Counter(path, lambda: now["value"]).count == 0
    assert live.increment() == 1


def test_request_feed_dry_run_increments_once(counter, monkeypatch):
    """A dry run counts one request, returns bytes, and never touches the network."""
    monkeypatch.setattr(poll.requests, "get", lambda *a, **k: pytest.fail("network used"))
    assert isinstance(fetch(counter, dry_run=True), bytes)
    assert counter.count == 1


def test_budget_exhausted_at_safety_cap(counter):
    """At the safety cap, no request is made or counted."""
    counter.increment()
    with pytest.raises(poll.BudgetExhausted):
        fetch(counter, safety_cap=1, dry_run=True)
    assert counter.count == 1


def test_retries_can_hit_the_safety_cap(counter, monkeypatch):
    """Failed attempts use up the budget, so retries stop at the cap."""
    monkeypatch.setattr(poll.requests, "get", lambda *a, **k: FakeResponse(500))
    with pytest.raises(poll.BudgetExhausted):
        fetch(counter, safety_cap=2, retries=2)
    assert counter.count == 2


def test_non_200_counts_every_attempt(counter, monkeypatch):
    """A non-200 is a failure, and all 1+retries attempts are counted."""
    monkeypatch.setattr(poll.requests, "get", lambda *a, **k: FakeResponse(503))
    with pytest.raises(poll.FeedError, match="HTTP 503"):
        fetch(counter, retries=2)
    assert counter.count == 3


def test_success_after_retry(counter, monkeypatch):
    """A retry can succeed, and the failed attempt still counts."""
    responses = iter([FakeResponse(500), FakeResponse(200, b"feed")])
    monkeypatch.setattr(poll.requests, "get", lambda *a, **k: next(responses))
    assert fetch(counter) == b"feed"
    assert counter.count == 2


def test_network_error_does_not_leak_api_key(counter, monkeypatch):
    """requests errors can quote the URL, so the raised message must not include them."""

    def boom(*args, **kwargs):
        raise requests.ConnectionError(f"failed: https://example.test?apikey={SECRET}")

    monkeypatch.setattr(poll.requests, "get", boom)
    with pytest.raises(poll.FeedError) as excinfo:
        fetch(counter)
    assert SECRET not in str(excinfo.value)
    assert counter.count == 3


def test_save_raw_uses_utc_path_and_gzips(tmp_path):
    """The folder and filename come from UTC, and the bytes round-trip through gzip."""
    utc_minus_8 = timezone(timedelta(hours=-8))
    local = datetime(2026, 11, 5, 20, 30, 15, tzinfo=utc_minus_8)  # 04:30:15 UTC on Nov 6
    path = poll.save_raw(b"raw bytes", "trip_updates", tmp_path, local)
    assert path == tmp_path / "2026-11-06" / "trip_updates_043015.pb.gz"
    assert gzip.decompress(path.read_bytes()) == b"raw bytes"


def test_save_raw_defaults_to_current_utc_date(tmp_path):
    """Without an explicit time, the path uses the current UTC date."""
    path = poll.save_raw(b"x", "vehicle_positions", tmp_path)
    assert path.parent.name == datetime.now(timezone.utc).strftime("%Y-%m-%d")


@pytest.mark.parametrize(
    "interval, dry_run, allowed",
    [(149, False, False), (150, False, True), (2, True, True), (0, True, False)],
)
def test_check_interval(interval, dry_run, allowed):
    """Intervals under 150 s are for dry runs only, and must always be positive."""
    if allowed:
        poll.check_interval(interval, dry_run)
    else:
        with pytest.raises(ValueError):
            poll.check_interval(interval, dry_run)


def test_main_rejects_fast_real_run():
    """The CLI refuses a real run faster than 150 s."""
    with pytest.raises(SystemExit) as excinfo:
        poll.main(["--interval", "2"])
    assert excinfo.value.code == 2


def test_main_refuses_to_run_without_key(monkeypatch):
    """A real run needs the API key, and exits before any logging or files are set up."""
    monkeypatch.setattr(poll, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("TRANSLINK_API_KEY", raising=False)
    assert poll.main([]) == 2


def test_run_loop_dry_run_saves_both_feeds(tmp_path, monkeypatch):
    """Each tick saves both feeds, and there is no sleep after the last tick."""
    sleeps = []
    monkeypatch.setattr(poll.time, "sleep", sleeps.append)
    code = poll.run_loop(CFG, tmp_path, None, dry_run=True, interval_s=150, max_ticks=2)
    assert code == 0
    assert len(sleeps) == 1
    assert 0 <= sleeps[0] <= 150
    assert (tmp_path / "logs" / "request_count.json").exists()
    assert list((tmp_path / "data" / "raw").rglob("*.pb.gz"))


def test_run_loop_sleeps_through_blackout(tmp_path, monkeypatch):
    """A real run inside the blackout sleeps until 05:00 before its first request."""
    now = {"value": at(3)}
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now["value"] = at(5)

    calls = []

    def fake_get(*args, **kwargs):
        calls.append(now["value"])
        return FakeResponse(200, b"feed")

    monkeypatch.setattr(poll.time, "sleep", fake_sleep)
    monkeypatch.setattr(poll.requests, "get", fake_get)
    code = poll.run_loop(CFG, tmp_path, SECRET, max_ticks=1, clock=lambda: now["value"])
    assert code == 0
    assert sleeps == [7200]
    assert calls == [at(5)] * len(CFG["api"]["feeds"])


VANCOUVER = ZoneInfo("America/Vancouver")
WEBHOOK = "https://discord.test/api/webhooks/1/secret-token"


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


def serve_statuses(monkeypatch, statuses):
    """Make requests.get return these status codes in order, one per call; return the call log."""
    calls = []
    codes = iter(statuses)

    def fake_get(*args, **kwargs):
        calls.append(1)
        return FakeResponse(next(codes), b"feed")

    monkeypatch.setattr(poll.requests, "get", fake_get)
    return calls


@pytest.mark.parametrize("status", [401, 403])
def test_auth_rejection_is_not_retried(counter, monkeypatch, status):
    """401 and 403 raise AuthError after exactly one counted request."""
    calls = serve_statuses(monkeypatch, [status] * 3)
    with pytest.raises(poll.AuthError, match=f"HTTP {status}"):
        fetch(counter, retries=2)
    assert (len(calls), counter.count) == (1, 1)


def test_auth_fail_after_three_ticks_sleeps_an_hour(tmp_path, monkeypatch, posts, caplog):
    """Three all-403 ticks log AUTH_FAIL once, post to Discord, then sleep 60 minutes."""
    clock = FakeClock(datetime(2026, 11, 5, 12, tzinfo=VANCOUVER))
    monkeypatch.setattr(poll.time, "sleep", clock.sleep)
    calls = serve_statuses(monkeypatch, [403] * 8)
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        code = poll.run_loop(CFG, tmp_path, SECRET, max_ticks=4, clock=clock, webhook_url=WEBHOOK)
    assert code == 0
    assert len(calls) == 8  # 4 ticks x 2 feeds, no retries
    assert clock.sleeps[2] == poll.AUTH_FAIL_SLEEP_S
    assert all(s <= 150 for s in clock.sleeps[:2])
    assert caplog.text.count("AUTH_FAIL") == 1
    assert len(posts) == 1 and posts[0]["content"].startswith("AUTH_FAIL")
    assert SECRET not in caplog.text and "secret-token" not in caplog.text


def test_any_success_resets_the_auth_streak(tmp_path, monkeypatch, posts, caplog):
    """A 200 in the third tick breaks the streak, so five ticks never reach AUTH_FAIL."""
    clock = FakeClock(datetime(2026, 11, 5, 12, tzinfo=VANCOUVER))
    monkeypatch.setattr(poll.time, "sleep", clock.sleep)
    serve_statuses(monkeypatch, [403, 403, 403, 403, 200, 403, 403, 403, 403, 403])
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        poll.run_loop(CFG, tmp_path, SECRET, max_ticks=5, clock=clock, webhook_url=WEBHOOK)
    assert "AUTH_FAIL" not in caplog.text
    assert poll.AUTH_FAIL_SLEEP_S not in clock.sleeps
    assert posts == []


def test_seconds_until_next_day():
    """BUDGET_STOP waits until 00:05 on the next calendar day."""
    assert poll.seconds_until_next_day(datetime(2026, 11, 5, 23, 0, tzinfo=VANCOUVER)) == 3900
    assert poll.seconds_until_next_day(datetime(2026, 11, 5, 12, 0, tzinfo=VANCOUVER)) == 43500


def test_budget_stop_sleeps_until_0005_and_continues(tmp_path, monkeypatch, posts, caplog):
    """At the cap the loop sleeps to 00:05 next day, then polls again with a fresh count."""
    cfg = {**CFG, "api": {**CFG["api"], "safety_cap": 2}}
    clock = FakeClock(datetime(2026, 11, 5, 23, 0, tzinfo=VANCOUVER))
    monkeypatch.setattr(poll.time, "sleep", clock.sleep)
    calls = []
    monkeypatch.setattr(
        poll.requests, "get", lambda *a, **k: calls.append(clock()) or FakeResponse(200, b"feed")
    )
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        code = poll.run_loop(cfg, tmp_path, SECRET, max_ticks=3, clock=clock, webhook_url=WEBHOOK)
    assert code == 0
    assert "BUDGET_STOP" in caplog.text
    assert posts[0]["content"].startswith("BUDGET_STOP")
    budget_wait = clock.sleeps[1]
    assert budget_wait == pytest.approx(3600 + 5 * 60 - clock.sleeps[0])  # 23:02:30 -> 00:05
    assert [c.date().day for c in calls] == [5, 5, 6, 6]
    resumed = calls[2] - datetime(2026, 11, 6, 0, 5, tzinfo=VANCOUVER)
    assert abs(resumed.total_seconds()) < 1


def test_dry_run_budget_stop_does_not_exit(tmp_path, caplog):
    """With max_ticks set, a BUDGET_STOP tick still counts and the loop returns 0."""
    cfg = {**CFG, "api": {**CFG["api"], "safety_cap": 0}}
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        assert poll.run_loop(cfg, tmp_path, None, dry_run=True, max_ticks=1) == 0
    assert "BUDGET_STOP" in caplog.text


def test_notify_failure_does_not_log_the_webhook(monkeypatch, caplog):
    """A failed Discord post logs only the error type; no webhook means no post at all."""

    def boom(url, **kwargs):
        raise requests.ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(poll.requests, "post", boom)
    with caplog.at_level(logging.WARNING, logger="transit.logger.poll"):
        poll.notify("hello", WEBHOOK)
        poll.notify("hello", None)
    assert "Discord post failed (ConnectionError)" in caplog.text
    assert "secret-token" not in caplog.text


def test_run_loop_logs_errors_and_continues(tmp_path, monkeypatch, caplog):
    """Any other exception is logged as ERR for that feed, and the loop keeps going."""

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(poll, "save_raw", broken)
    monkeypatch.setattr(poll.time, "sleep", lambda s: None)
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        assert poll.run_loop(CFG, tmp_path, None, dry_run=True, max_ticks=2) == 0
    assert caplog.text.count("ERR disk full") == 2 * len(CFG["api"]["feeds"])


def test_log_formatter_puts_utc_first_then_vancouver_time():
    """Lines read "<UTC>Z [<local> PT] LEVEL message"; 07:43:21Z is 00:43:21 in Vancouver."""
    created = datetime(2026, 11, 13, 7, 43, 21, tzinfo=timezone.utc).timestamp()
    record = logging.makeLogRecord(
        {"msg": "trip_updates OK x", "levelname": "INFO", "levelno": 20, "created": created}
    )
    line = poll.LogFormatter().format(record)
    assert line == "2026-11-13T07:43:21Z [00:43:21 PT] INFO trip_updates OK x"


def test_log_formatter_local_time_crosses_midnight():
    """Just after 07:00Z the local time is just after midnight, still on the previous date."""
    created = datetime(2026, 11, 14, 7, 0, 5, tzinfo=timezone.utc).timestamp()
    record = logging.makeLogRecord({"msg": "m", "levelname": "INFO", "created": created})
    assert poll.LogFormatter().format(record).startswith("2026-11-14T07:00:05Z [00:00:05 PT] ")


def test_health_check_pattern_matches_real_log_lines(tmp_path):
    """The OK-line pattern in deploy/health_check.sh matches setup_logging's output and the older
    format, and its first token is the UTC timestamp. Runs everywhere, unlike the bash tests."""
    import re

    script = (poll.find_repo_root() / "deploy" / "health_check.sh").read_text(encoding="utf-8")
    pattern = re.search(r"grep -E '([^']+)'", script).group(1)
    root = logging.getLogger()
    before, filters = list(poll.log.handlers), list(root.filters)
    factory, level = logging.getLogRecordFactory(), poll.log.level
    log_file = tmp_path / "logger.log"
    try:
        poll.setup_logging(log_file)
        poll.log.info("trip_updates OK trip_updates_074321.pb.gz rows=3 requests_today=2/990")
        poll.log.error("vehicle_positions ERR HTTP 500 after 3 attempts requests_today=5/990")
        for handler in poll.log.handlers:
            handler.flush()
        ok_line, err_line = log_file.read_text(encoding="utf-8").splitlines()
    finally:
        for handler in [h for h in poll.log.handlers if h not in before]:
            poll.log.removeHandler(handler)
            handler.close()
        root.filters[:] = filters
        logging.setLogRecordFactory(factory)
        poll.log.setLevel(level)
    assert re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ \[\d\d:\d\d:\d\d PT\] INFO ", ok_line)
    assert re.match(pattern, ok_line) and not re.match(pattern, err_line)
    old = "2026-11-12T05:07:04Z INFO trip_updates OK trip_updates_050704.pb.gz rows=3"
    assert re.match(pattern, old)
    stamp = datetime.strptime(ok_line.split(" ")[0], "%Y-%m-%dT%H:%M:%SZ")
    assert abs((datetime.now(timezone.utc).replace(tzinfo=None) - stamp).total_seconds()) < 60
