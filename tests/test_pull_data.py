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
param($Script, $Server, $Repo, $Local, $SshExit)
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
& $Script -SERVER $Server -REPO_DIR $Repo -LOCAL_DIR $Local
"""


def make_folder(path, text="x"):
    """Create a date folder holding one file."""
    path.mkdir(parents=True)
    (path / "part.txt").write_text(text)


def run(tmp_path, server="me@203.0.113.25", ssh_exit=0):
    """Run pull_data.ps1 through the wrapper and return the completed process."""
    wrapper = tmp_path / "wrapper.ps1"
    wrapper.write_text(WRAPPER)
    args = [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)]
    args += [str(SCRIPT), server, str(tmp_path / "server"), str(tmp_path / "local"), str(ssh_exit)]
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


def test_placeholder_server_is_refused(tmp_path):
    """The unedited <SERVER_USER>@<SERVER_IP> placeholder stops the script before ssh."""
    result = run(tmp_path, server="<SERVER_USER>@<SERVER_IP>")
    assert result.returncode != 0
    assert "Edit $SERVER" in result.stdout + result.stderr


def test_ssh_failure_stops_the_script(tmp_path):
    """If ssh fails (exit 255) nothing is copied and the script fails."""
    result = run(tmp_path, ssh_exit=255)
    assert result.returncode != 0
    assert "ssh to me@203.0.113.25 failed" in result.stdout + result.stderr
    assert not (tmp_path / "local").exists()
