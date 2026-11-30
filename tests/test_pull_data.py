"""Tests for scripts/pull_data.ps1 with a fake ssh (a Python script). Needs PowerShell, cmd.exe
and tar; no network.

The fake ssh answers the two remote commands the script sends: the folder listing, and
"cd '<repo>/data/<kind>' && tar cf - '<day>'", for which it writes a real tar archive of that
folder to stdout. So the tests exercise the byte-exact stream, tar extraction and the
.partial/rename steps for real.
"""

import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pull_data.ps1"
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
pytestmark = pytest.mark.skipif(
    POWERSHELL is None or shutil.which("tar") is None or os.name != "nt",
    reason="needs Windows PowerShell, cmd.exe and tar",
)

TODAY = datetime.now(timezone.utc).date()
DAYS = {n: (TODAY - timedelta(days=n)).isoformat() for n in range(4)}

FAKE_SSH = r'''
"""Fake ssh: argv = [target, remote command]. Writes a log line per call to FAKE_SSH_LOG."""
import io, os, re, sys, tarfile
from pathlib import Path

target, command = sys.argv[1], sys.argv[2]
with open(os.environ["FAKE_SSH_LOG"], "a", encoding="utf-8") as log:
    log.write(f"{target}\t{command}\n")
if os.environ.get("FAKE_SSH_EXIT", "0") != "0":
    sys.exit(int(os.environ["FAKE_SSH_EXIT"]))
LISTING = r"cd '(?P<repo>[^']+)/data' \|\| exit 3; ls -1d (?P<pats>.+?) 2>/dev/null"
listing = re.match(LISTING, command)
stream = re.match(r"cd '(?P<dir>[^']+)' && tar cf - '(?P<day>[^']+)'$", command)
if listing:
    data = Path(listing["repo"]) / "data"
    if not data.is_dir():
        sys.exit(3)
    for pattern in listing["pats"].split():
        kind = pattern.split("/")[0]
        if (data / kind).is_dir():
            for d in sorted((data / kind).iterdir()):
                print(f"{kind}/{d.name}")
elif stream:
    if os.environ.get("FAKE_SSH_FAIL_STREAM") == "1":
        sys.exit(1)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        tar.add(str(Path(stream["dir"]) / stream["day"]), arcname=stream["day"])
    sys.stdout.buffer.write(buf.getvalue())
else:
    sys.exit(f"unexpected remote command: {command}")
'''


def make_folder(path, text="x"):
    """Create a date folder holding one text file."""
    path.mkdir(parents=True)
    (path / "part.txt").write_text(text)


def run(tmp_path, env_text="TRANSIT_SERVER=me@203.0.113.25\n", ssh_exit=0, fail_stream=False):
    """Write env_text to a .env (None = no .env), run pull_data.ps1 with the fake ssh and return
    (completed process, list of remote commands the fake received)."""
    env_file = tmp_path / ".env"
    if env_text is not None:
        env_file.write_text(env_text)
    fake = tmp_path / "fake_ssh.py"
    fake.write_text(FAKE_SSH)
    log = tmp_path / "ssh.log"
    env = {
        **os.environ,
        "FAKE_SSH_LOG": str(log),
        "FAKE_SSH_EXIT": str(ssh_exit),
        "FAKE_SSH_FAIL_STREAM": "1" if fail_stream else "0",
    }
    args = [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT)]
    args += ["-ENV_FILE", str(env_file), "-REPO_DIR", str(tmp_path / "server")]
    args += ["-LOCAL_DIR", str(tmp_path / "local"), "-SSH", f'"{sys.executable}" "{fake}"']
    args += ["-RENAME_TRIES", "3"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=180, env=env)
    commands = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return result, commands


def test_copies_only_missing_finished_days(tmp_path):
    """Missing past days are copied, existing ones untouched, today skipped, partials redone."""
    server, local = tmp_path / "server" / "data", tmp_path / "local"
    for n in (0, 1, 2):
        make_folder(server / "raw" / DAYS[n], f"server raw {n}")
    make_folder(server / "parsed" / DAYS[1])
    make_folder(server / "static" / DAYS[3])
    make_folder(local / "raw" / DAYS[2], "already here")
    make_folder(local / "raw" / f"{DAYS[1]}.partial", "interrupted")

    result, commands = run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "copied 3 new folders, 1 already here" in result.stdout
    assert (local / "raw" / DAYS[1] / "part.txt").read_text() == "server raw 1"
    assert (local / "parsed" / DAYS[1] / "part.txt").exists()
    assert (local / "static" / DAYS[3] / "part.txt").exists()
    assert (local / "raw" / DAYS[2] / "part.txt").read_text() == "already here"
    assert not (local / "raw" / DAYS[0]).exists()
    assert not list(local.rglob("*.partial")) and not list(local.rglob("*.partial.tar"))
    # One listing, then one tar stream per copied folder.
    streams = [c for c in commands if "tar cf -" in c]
    assert len(commands) == 4 and len(streams) == 3
    assert all(c.startswith("me@203.0.113.25\t") for c in commands)


def test_binary_files_and_nested_folders_arrive_byte_exact(tmp_path):
    """Gzip-like bytes (every byte value, CR/LF included) and subfolders survive the stream."""
    folder = tmp_path / "server" / "data" / "parsed" / DAYS[1]
    (folder / "trip_updates").mkdir(parents=True)
    payload = bytes(range(256)) * 200 + b"\r\n\n\r\x1a\x00"
    (folder / "trip_updates" / "part_000001.parquet").write_bytes(payload)
    (folder / "SOURCE.txt").write_text("transitland\n")
    result, _ = run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    got = tmp_path / "local" / "parsed" / DAYS[1]
    assert (got / "trip_updates" / "part_000001.parquet").read_bytes() == payload
    assert (got / "SOURCE.txt").read_text() == "transitland\n"


def test_second_run_copies_nothing(tmp_path):
    """Running again right away finds everything already present."""
    make_folder(tmp_path / "server" / "data" / "raw" / DAYS[1])
    assert run(tmp_path)[0].returncode == 0
    result, commands = run(tmp_path)
    assert "copied 0 new folders, 1 already here" in result.stdout
    assert not any("tar cf -" in c for c in commands[-1:])


def test_failed_stream_leaves_no_finished_folder(tmp_path):
    """If the tar stream fails, the script stops and the day is not marked as copied."""
    make_folder(tmp_path / "server" / "data" / "raw" / DAYS[1])
    result, _ = run(tmp_path, fail_stream=True)
    assert result.returncode != 0
    assert "ssh tar stream failed" in " ".join((result.stdout + result.stderr).split())
    assert not (tmp_path / "local" / "raw" / DAYS[1]).exists()
    # The next (working) run cleans up the leftovers and copies the day.
    result, _ = run(tmp_path)
    assert result.returncode == 0 and "copied 1 new folders" in result.stdout
    assert not list((tmp_path / "local").rglob("*.partial*"))


@pytest.mark.parametrize(
    "env_text",
    [
        None,  # no .env at all
        "TRANSLINK_API_KEY=x\n",  # no TRANSIT_SERVER line
        "TRANSIT_SERVER=\n",  # blank, as copied from .env.example
        "TRANSIT_SERVER=ubuntu@<ip>\n",  # placeholder not filled in
    ],
)
def test_missing_server_stops_before_ssh(tmp_path, env_text):
    """Without a usable TRANSIT_SERVER in .env the script stops with a clear message."""
    make_folder(tmp_path / "server" / "data" / "raw" / DAYS[1])
    result, commands = run(tmp_path, env_text=env_text)
    assert result.returncode != 0
    assert "TRANSIT_SERVER is missing" in result.stdout + result.stderr
    assert not commands and not (tmp_path / "local").exists()


def test_server_read_from_env_with_quotes_and_other_keys(tmp_path):
    """TRANSIT_SERVER is found among other keys; surrounding quotes are removed."""
    env_text = 'TRANSLINK_API_KEY=x\n# comment\nTRANSIT_SERVER="me@203.0.113.25"\n'
    result, commands = run(tmp_path, env_text=env_text, ssh_exit=255)
    assert "ssh to me@203.0.113.25 failed" in result.stdout + result.stderr
    assert commands[0].startswith("me@203.0.113.25\t")


def test_ssh_failure_stops_the_script(tmp_path):
    """If ssh fails (exit 255) nothing is copied and the script fails."""
    result, _ = run(tmp_path, ssh_exit=255)
    assert result.returncode != 0
    assert "ssh to me@203.0.113.25 failed" in result.stdout + result.stderr
    assert not (tmp_path / "local").exists()


def test_missing_data_folder_on_server(tmp_path):
    """Exit code 3 from the listing means the repo folder has no data/ on the server."""
    result, _ = run(tmp_path)  # tmp_path/server/data does not exist
    assert result.returncode != 0
    assert "No folder" in result.stdout + result.stderr
