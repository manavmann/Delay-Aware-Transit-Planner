"""Tests for deploy/health_check.sh. Linux only (needs bash, GNU date and tzdata); no network."""

import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "health_check.sh"
VANCOUVER = ZoneInfo("America/Vancouver")

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux")
    or shutil.which("bash") is None
    or not Path("/usr/share/zoneinfo/America/Vancouver").exists(),
    reason="health_check.sh runs on the Linux server (needs bash, GNU date and tzdata)",
)


def log_line(when, feed="trip_updates", status="OK", local=True):
    """Return one logger.log line: UTC timestamp with a Z, then (unless local=False, the older
    format) the Vancouver time in brackets."""
    stamp = when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if local:
        stamp += when.astimezone(VANCOUVER).strftime(" [%H:%M:%S PT]")
    return f"{stamp} INFO {feed} {status} {feed}_x.pb.gz requests_today=1/1000"


def run_check(tmp_path, now_local, lines=None, env_text=None, path="/usr/bin:/bin"):
    """Copy the script into a fake repo under tmp_path, run it at now_local, return the result."""
    (tmp_path / "deploy").mkdir(exist_ok=True)
    script = tmp_path / "deploy" / "health_check.sh"
    script.write_bytes(SCRIPT.read_bytes())
    if lines is not None:
        (tmp_path / "logs").mkdir(exist_ok=True)
        (tmp_path / "logs" / "logger.log").write_text("\n".join(lines) + "\n")
    if env_text is not None:
        (tmp_path / ".env").write_text(env_text)
    now = str(int(now_local.timestamp()))
    return subprocess.run(
        ["bash", str(script)],
        env={"PATH": path, "HEALTH_CHECK_NOW": now},
        capture_output=True,
        text=True,
        timeout=30,
    )


EVENING = datetime(2026, 11, 11, 20, 0, tzinfo=VANCOUVER)


def test_recent_ok_line_is_healthy(tmp_path):
    """An OK line from 2 minutes ago passes quietly."""
    result = run_check(tmp_path, EVENING, [log_line(EVENING - timedelta(minutes=2))])
    assert (result.returncode, result.stdout) == (0, "")


def test_older_lines_without_local_time_still_count(tmp_path):
    """Lines written before the [HH:MM:SS PT] part was added are still read."""
    line = log_line(EVENING - timedelta(minutes=2), local=False)
    result = run_check(tmp_path, EVENING, [line])
    assert (result.returncode, result.stdout) == (0, "")


def test_stale_new_format_line_reports_utc_timestamp(tmp_path):
    """The age comes from the leading UTC timestamp, which the warning quotes."""
    result = run_check(tmp_path, EVENING, [log_line(EVENING - timedelta(minutes=9))])
    assert result.returncode == 1
    assert "last OK line is 9 min old (2026-11-12T02:51:00Z)" in result.stdout


def test_stale_ok_line_warns(tmp_path):
    """The newest OK line is 7 minutes old (ERR lines since then do not count)."""
    lines = [
        log_line(EVENING - timedelta(minutes=7)),
        log_line(EVENING - timedelta(minutes=1), status="ERR HTTP 403"),
    ]
    result = run_check(tmp_path, EVENING, lines)
    assert result.returncode == 1
    assert "WARNING" in result.stdout and ": last OK line is 7 min old" in result.stdout


def test_missing_log_warns(tmp_path):
    """No log file at all is a warning."""
    result = run_check(tmp_path, EVENING)
    assert result.returncode == 1
    assert "does not exist" in result.stdout


@pytest.mark.parametrize("hour, minute", [(1, 0), (3, 30), (5, 5)])
def test_blackout_and_start_grace_are_quiet(tmp_path, hour, minute):
    """01:00-04:59 and the first 10 minutes after 05:00 never warn, even with a stale log."""
    now = datetime(2026, 11, 12, hour, minute, tzinfo=VANCOUVER)
    result = run_check(tmp_path, now, [log_line(now - timedelta(hours=4))])
    assert (result.returncode, result.stdout) == (0, "")


def test_service_hours_use_vancouver_time(tmp_path):
    """00:30 Vancouver (07:30 UTC) is in service, so a stale log warns."""
    now = datetime(2026, 11, 12, 0, 30, tzinfo=VANCOUVER)
    assert now.astimezone(timezone.utc).hour == 7
    assert run_check(tmp_path, now, [log_line(now - timedelta(hours=1))]).returncode == 1


def test_webhook_failure_does_not_print_url(tmp_path):
    """With a webhook set but unreachable, the warning still prints and the URL never does."""
    url = "http://127.0.0.1:9/api/webhooks/123/secret-token"
    result = run_check(tmp_path, EVENING, [], env_text=f'DISCORD_WEBHOOK_URL="{url}"\r\n')
    assert result.returncode == 1
    assert "could not post the warning to Discord" in result.stdout
    assert "secret-token" not in result.stdout + result.stderr


def test_webhook_url_goes_to_curl_on_stdin_not_argv(tmp_path):
    """curl gets the URL as config on stdin (-K -), so it never shows in ps."""
    url = "https://discord.com/api/webhooks/123/secret-token"
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    fake_curl = bin_dir / "curl"
    fake_curl.write_text(
        f'#!/bin/bash\nprintf "%s\n" "$@" > "{tmp_path}/curl_args"\ncat > "{tmp_path}/curl_stdin"\n'
    )
    fake_curl.chmod(0o755)
    result = run_check(
        tmp_path,
        EVENING,
        [],
        env_text=f"DISCORD_WEBHOOK_URL={url}\n",
        path=f"{bin_dir}:/usr/bin:/bin",
    )
    assert result.returncode == 1
    args = (tmp_path / "curl_args").read_text()
    assert "secret-token" not in args and "-K" in args.split("\n")
    assert (tmp_path / "curl_stdin").read_text() == f'url = "{url}"\n'
