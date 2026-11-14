"""Tests for scripts/pull_data.ps1 with fake ssh and scp. Needs PowerShell; no network."""

import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pull_data.ps1"
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed")

TODAY = datetime.now(timezone.utc).date()
DAYS = {n: (TODAY - timedelta(days=n)).isoformat() for n in range(4)}

# Functions win over executables in PowerShell, so these replace ssh and scp for the script.
WRAPPER = r"""
param($Script, $EnvFile, $Repo, $Local, $SshExit)
function ssh {
    param($target, $command)
    $global:ssh_command = $command
    if ($SshExit -ne 0) { $global:LASTEXITCODE = [int]$SshExit; return }
    foreach ($kind in "raw", "parsed", "static") {
        $dir = Join-Path (Join-Path $Repo "data") $kind
        if (Test-Path $dir) {
            Get-ChildItem $dir -Directory | ForEach-Object { "$kind/$($_.Name)" }
        }
    }
    $global:LASTEXITCODE = 0
}
function scp {
    $source = $args[-2]
    Copy-Item -Recurse $source.Substring($source.IndexOf(":") + 1) $args[-1]
    $global:LASTEXITCODE = 0
}
& $Script -ENV_FILE $EnvFile -REPO_DIR $Repo -LOCAL_DIR $Local
"""


def make_folder(path, text="x"):
    """Create a date folder holding one file."""
    path.mkdir(parents=True)
    (path / "part.txt").write_text(text)


def run(tmp_path, env_text="TRANSIT_SERVER=me@203.0.113.25\n", ssh_exit=0):
    """Write env_text to a .env (None = no .env), run pull_data.ps1 through the wrapper and
    return the completed process."""
    env_file = tmp_path / ".env"
    if env_text is not None:
        env_file.write_text(env_text)
    wrapper = tmp_path / "wrapper.ps1"
    wrapper.write_text(WRAPPER)
    args = [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)]
    args += [str(SCRIPT), str(env_file), str(tmp_path / "server"), str(tmp_path / "local")]
    args += [str(ssh_exit)]
    return subprocess.run(args, capture_output=True, text=True, timeout=120)


def test_copies_only_missing_finished_days(tmp_path):
    """Missing past days are copied, existing ones untouched, today skipped, partials redone."""
    server, local = tmp_path / "server" / "data", tmp_path / "local"
    for n in (0, 1, 2):
        make_folder(server / "raw" / DAYS[n], f"server raw {n}")
    make_folder(server / "parsed" / DAYS[1])
    make_folder(server / "static" / DAYS[3])
    make_folder(local / "raw" / DAYS[2], "already here")
    make_folder(local / "raw" / f"{DAYS[1]}.partial", "interrupted")

    result = run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "copied 3 new folders, 1 already here" in result.stdout
    assert (local / "raw" / DAYS[1] / "part.txt").read_text() == "server raw 1"
    assert (local / "parsed" / DAYS[1] / "part.txt").exists()
    assert (local / "static" / DAYS[3] / "part.txt").exists()
    assert (local / "raw" / DAYS[2] / "part.txt").read_text() == "already here"
    assert not (local / "raw" / DAYS[0]).exists()
    assert not list(local.rglob("*.partial"))


def test_second_run_copies_nothing(tmp_path):
    """Running again right away finds everything already present."""
    make_folder(tmp_path / "server" / "data" / "raw" / DAYS[1])
    assert run(tmp_path).returncode == 0
    assert "copied 0 new folders, 1 already here" in run(tmp_path).stdout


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
    result = run(tmp_path, env_text=env_text)
    assert result.returncode != 0
    assert "TRANSIT_SERVER is missing" in result.stdout + result.stderr
    assert not (tmp_path / "local").exists()


def test_server_read_from_env_with_quotes_and_other_keys(tmp_path):
    """TRANSIT_SERVER is found among other keys; surrounding quotes are removed."""
    env_text = 'TRANSLINK_API_KEY=x\n# comment\nTRANSIT_SERVER="me@203.0.113.25"\n'
    result = run(tmp_path, env_text=env_text, ssh_exit=255)
    assert "ssh to me@203.0.113.25 failed" in result.stdout + result.stderr


def test_ssh_failure_stops_the_script(tmp_path):
    """If ssh fails (exit 255) nothing is copied and the script fails."""
    result = run(tmp_path, ssh_exit=255)
    assert result.returncode != 0
    assert "ssh to me@203.0.113.25 failed" in result.stdout + result.stderr
    assert not (tmp_path / "local").exists()
