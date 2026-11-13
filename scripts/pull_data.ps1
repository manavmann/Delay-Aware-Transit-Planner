<#
Copy finished date folders from the logging server to this PC, skipping the ones you already have.

Run from the repo root in PowerShell (edit $SERVER below first):
    powershell -ExecutionPolicy Bypass -File scripts\pull_data.ps1

It lists the server's data/raw, data/parsed and data/static date folders (YYYY-MM-DD) over ssh,
compares them with the folders under $LOCAL_DIR, and scp's only the missing ones. Today's UTC
date is skipped because the logger is still writing it (folders are named by UTC date). Each
folder is copied to "<date>.partial" and renamed when complete, so an interrupted copy is retried
on the next run instead of looking finished.
#>
param(
    # EDIT THIS: your server login, as in deploy/SETUP.md (for example ubuntu@203.0.113.25).
    [string]$SERVER = "<SERVER_USER>@<SERVER_IP>",
    # The repo folder on the server: relative to the server user's home folder, or absolute.
    # Do not use ~ here.
    [string]$REPO_DIR = "Delay-Aware-Transit-Planner",
    # Where the copies go on this PC. Kept outside the repo's data/raw, so a copy never mixes
    # with files in the working tree.
    [string]$LOCAL_DIR = "$env:USERPROFILE\transit-server-data",
    # Which data/<kind> folders to sync. static holds the GTFS version in effect on each day.
    [string[]]$KINDS = @("raw", "parsed", "static")
)

$ErrorActionPreference = "Stop"

if ($SERVER -match "[<>]") {
    Write-Error "Edit `$SERVER at the top of scripts\pull_data.ps1 first (for example ubuntu@203.0.113.25)."
}

$today = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd")
$patterns = ($KINDS | ForEach-Object { "$_/????-??-??" }) -join " "

# One ssh call lists every date folder as "raw/2026-11-12". Exit code 3 = no data folder there.
$listing = @(ssh $SERVER "cd '$REPO_DIR/data' || exit 3; ls -1d $patterns 2>/dev/null; exit 0")
if ($LASTEXITCODE -eq 3) {
    Write-Error "No folder '$REPO_DIR/data' on $SERVER. Check `$REPO_DIR."
}
elseif ($LASTEXITCODE -ne 0) {
    Write-Error "ssh to $SERVER failed (exit code $LASTEXITCODE)."
}

$copied = 0
$present = 0
foreach ($line in $listing) {
    if ("$line".Trim() -notmatch '^(?<kind>[a-z]+)/(?<day>\d{4}-\d{2}-\d{2})$') {
        continue
    }
    $kind = $Matches.kind
    $day = $Matches.day
    if ($day -ge $today) {
        continue  # today's folder is still being written
    }
    $kindDir = Join-Path $LOCAL_DIR $kind
    $dest = Join-Path $kindDir $day
    if (Test-Path $dest) {
        $present++
        continue
    }
    $partial = "$dest.partial"
    if (Test-Path $partial) {
        Remove-Item -Recurse -Force $partial  # left over from an interrupted copy
    }
    New-Item -ItemType Directory -Force $kindDir | Out-Null
    Write-Host "copying $kind/$day ..."
    scp -r -q "${SERVER}:$REPO_DIR/data/$kind/$day" $partial
    if ($LASTEXITCODE -ne 0) {
        Write-Error "scp failed for $kind/$day (exit code $LASTEXITCODE). Run the script again to retry."
    }
    # Antivirus can briefly lock freshly copied files, so retry the rename a few times.
    for ($try = 1; $try -le 5; $try++) {
        try {
            Rename-Item $partial $day
            break
        }
        catch {
            if ($try -eq 5) { throw }
            Start-Sleep -Seconds 1
        }
    }
    $copied++
}

Write-Host "Done: copied $copied new folders, $present already here, today ($today UTC) skipped."
Write-Host "Local copy: $LOCAL_DIR"
