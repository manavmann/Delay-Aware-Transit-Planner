"""Tests for scripts/live_check.py. requests.get is faked; nothing touches the network."""

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest
from google.transit import gtfs_realtime_pb2 as rt

from transit.gtfs.static import StaticIndex
from transit.logger import poll

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "live_check.py"
spec = importlib.util.spec_from_file_location("live_check", SCRIPT)
live_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_check)

# These tests cover the TransLink source, whatever configs/routes.yaml sets as the default.
CFG = {**poll.load_config(poll.find_repo_root()), "source": "translink"}
SECRET = "not-a-real-key-123"


class Response:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status_code, content=b""):
        """Store the status code and body."""
        self.status_code = status_code
        self.content = content


@pytest.fixture
def ctx(tmp_path):
    """Return a ParseContext where route 145 is route_id 6658 and trip T1 runs on it."""
    return poll.ParseContext(
        static=StaticIndex("2026-11-12", {"145": frozenset({"6658"})}, {"T1": "6658"}),
        target_route_ids={"6658"},
        feed_times=poll.LastFeedTimes(tmp_path / "logs" / "last_feed_time.json"),
        parsed_dir=tmp_path / "parsed",
    )


def run(tmp_path, ctx, monkeypatch, response, hour=22):
    """Run the check with a fake requests.get and return the URLs it was called with."""
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return response

    monkeypatch.setattr(poll.requests, "get", fake_get)
    code = live_check.run(CFG, tmp_path, SECRET, ctx, lambda: datetime(2026, 11, 11, hour))
    return code, calls


def test_one_request_per_feed_even_when_both_fail(tmp_path, ctx, monkeypatch, capsys):
    """A 403 is not retried: exactly one counted request per feed, and nothing secret printed."""
    code, calls = run(tmp_path, ctx, monkeypatch, Response(403))
    out = capsys.readouterr().out
    assert code == 1
    assert [url for url, _ in calls] == list(CFG["api"]["feeds"].values())
    assert (
        poll.Counter(tmp_path / "logs" / "request_count.json", lambda: datetime(2026, 11, 11)).count
        == 2
    )
    assert SECRET not in out
    assert not any(url in out for url in CFG["api"]["feeds"].values())
    assert "gtfsapi" not in out


def test_success_prints_rows_without_secrets(tmp_path, ctx, monkeypatch, capsys):
    """A good feed is saved raw, parsed, and summarized with its target route."""
    message = rt.FeedMessage()
    message.header.gtfs_realtime_version = "2.0"
    message.header.timestamp = 1_800_000_000
    update = message.entity.add(id="e1").trip_update
    update.trip.trip_id = "T1"
    stop = update.stop_time_update.add(stop_sequence=1, stop_id="S1")
    stop.arrival.time = 1_800_000_060
    code, calls = run(tmp_path, ctx, monkeypatch, Response(200, message.SerializeToString()))
    out = capsys.readouterr().out
    assert code == 0 and len(calls) == 2
    assert "rows kept (target routes): 1" in out
    assert "target routes seen: ['145']" in out
    assert SECRET not in out and "gtfsapi" not in out


def test_blackout_makes_no_requests(tmp_path, ctx, monkeypatch):
    """At 03:00 local the check refuses to poll."""
    code, calls = run(tmp_path, ctx, monkeypatch, Response(200), hour=3)
    assert code == 1 and calls == []
