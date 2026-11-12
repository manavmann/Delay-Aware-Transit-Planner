"""Tests for the logger skeleton. Everything writes under tmp_path, never the real logs/."""

import gzip
import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
import requests

from transit.logger import poll

CFG = poll.load_config(poll.find_repo_root())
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


def test_run_loop_budget_stop_exits_1(tmp_path, caplog):
    """Hitting the safety cap logs BUDGET_STOP and returns exit code 1."""
    cfg = {**CFG, "api": {**CFG["api"], "safety_cap": 0}}
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        assert poll.run_loop(cfg, tmp_path, None, dry_run=True, max_ticks=1) == 1
    assert "BUDGET_STOP" in caplog.text


def test_run_loop_logs_errors_and_continues(tmp_path, monkeypatch, caplog):
    """Any other exception is logged as ERR for that feed, and the loop keeps going."""

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(poll, "save_raw", broken)
    monkeypatch.setattr(poll.time, "sleep", lambda s: None)
    with caplog.at_level(logging.INFO, logger="transit.logger.poll"):
        assert poll.run_loop(CFG, tmp_path, None, dry_run=True, max_ticks=2) == 0
    assert caplog.text.count("ERR disk full") == 2 * len(CFG["api"]["feeds"])
