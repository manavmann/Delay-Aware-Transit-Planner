<#
Copy finished date folders from the logging server to this PC, skipping the ones you already have.

Run from the repo root in PowerShell:
    powershell -ExecutionPolicy Bypass -File scripts\pull_data.ps1

The server login comes from TRANSIT_SERVER in the repo's .env (for example
TRANSIT_SERVER=ubuntu@203.0.113.25), so the address never sits in a tracked file.

It lists the server's data/raw, data/parsed and data/static date folders (YYYY-MM-DD) over ssh,
compares them with the folders under $LOCAL_DIR, and copies only the missing ones. Today's UTC
date is skipped because the logger is still writing it (folders are named by UTC date).

Each folder comes over as one tar stream (ssh "tar cf - <date>"), saved to "<date>.partial.tar"
and unpacked into "<date>.partial", which is renamed to "<date>" when complete. One stream per
folder is much faster than copying its ~1,000 small files one by one, and an interrupted copy is
retried on the next run instead of looking finished. The rename is retried for a while because
antivirus can briefly lock freshly written files.

The ssh and tar steps run through cmd.exe because Windows PowerShell 5.1 cannot pass binary data
through a pipe or a redirection without corrupting it. Needs ssh and tar on the PATH (both ship
with Windows 10 and later).
#>
param(
    # The .env file that holds TRANSIT_SERVER, the logging server's login (deploy/SETUP.md).
    [string]$ENV_FILE = (Join-Path (Split-Path -Parent $PSScriptRoot) ".env"),
    # The repo folder on the server: relative to the server user's home folder, or absolute.
    # Do not use ~ here.
    [string]$REPO_DIR = "transit-planner",
    # Where the copies go on this PC. Kept outside the repo's data/raw, so a copy never mixes
    # with files in the working tree.
    [string]$LOCAL_DIR = "$env:USERPROFILE\transit-server-data",
    # Which data/<kind> folders to sync. static holds the GTFS version in effect on each day.
    [string[]]$KINDS = @("raw", "parsed", "static"),
    # The command that runs ssh (a quoted path plus arguments is fine). Tests point it at a fake.
    [string]$SSH = "ssh",
    # How many times, one second apart, to retry renaming a finished copy into place.
    [int]$RENAME_TRIES = 30,
    # tar used to unpack. Windows' own bsdtar by default: a GNU tar earlier on the PATH (e.g. Git
    # for Windows) would read "C:\..." as a remote host name.
    [string]$TAR = $(if (Test-Path "$env:SystemRoot\System32\tar.exe") {
            "$env:SystemRoot\System32\tar.exe" } else { "tar" })
)

$ErrorActionPreference = "Stop"

function Read-EnvValue([string]$Path, [string]$Name) {
    # Returns the last NAME=value in a .env file (surrounding quotes removed), or "" if absent.
    $value = ""
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        foreach ($line in Get-Content -LiteralPath $Path) {
            if ($line -match "^\s*(export\s+)?$Name\s*=\s*(?<value>.*?)\s*$") {
                $value = $Matches.value -replace '^"(.*)"$', '$1' -replace "^'(.*)'$", '$1'
            }
        }
    }
    return $value
}

function Invoke-CmdLine([string]$Line) {
    # Runs one cmd.exe command line (pipes and > redirections are byte-exact there) and returns
    # its exit code. Start-Process passes the arguments through verbatim.
    $proc = Start-Process -FilePath "cmd.exe" -ArgumentList "/d /s /c `"$Line`"" `
        -NoNewWindow -Wait -PassThru
    return $proc.ExitCode
}

function Remove-IfPresent([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        Remove-Item -LiteralPath $Path -Recurse -Force
    }
}

$SERVER = Read-EnvValue $ENV_FILE "TRANSIT_SERVER"
if (-not $SERVER -or $SERVER -match "[<>\s]") {
    Write-Error ("TRANSIT_SERVER is missing or not filled in. Add a line like " +
        "TRANSIT_SERVER=ubuntu@203.0.113.25 to $ENV_FILE (see .env.example).")
}

$today = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd")
$patterns = ($KINDS | ForEach-Object { "$_/????-??-??" }) -join " "

# One ssh call lists every date folder as "raw/2026-11-12". Exit code 3 = no data folder there.
$listFile = [System.IO.Path]::GetTempFileName()
$code = Invoke-CmdLine ("$SSH $SERVER `"cd '$REPO_DIR/data' || exit 3; " +
    "ls -1d $patterns 2>/dev/null; exit 0`" > `"$listFile`"")
$listing = @(if (Test-Path $listFile) { Get-Content $listFile })
Remove-IfPresent $listFile
if ($code -eq 3) {
    Write-Error "No folder '$REPO_DIR/data' on $SERVER. Check `$REPO_DIR."
}
elseif ($code -ne 0) {
    Write-Error "ssh to $SERVER failed (exit code $code)."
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
    $tarFile = "$dest.partial.tar"
    Remove-IfPresent $partial  # left over from an interrupted copy
    Remove-IfPresent $tarFile
    New-Item -ItemType Directory -Force $partial | Out-Null
    Write-Host "copying $kind/$day ..."
    $code = Invoke-CmdLine ("$SSH $SERVER `"cd '$REPO_DIR/data/$kind' && tar cf - '$day'`"" +
        " > `"$tarFile`"")
    if ($code -ne 0) {
        Write-Error "ssh tar stream failed for $kind/$day (exit code $code). Run the script again to retry."
    }
    $code = Invoke-CmdLine "`"$TAR`" -xf `"$tarFile`" -C `"$partial`" --strip-components=1"
    if ($code -ne 0) {
        Write-Error "unpacking $kind/$day failed (exit code $code). Run the script again to retry."
    }
    Remove-IfPresent $tarFile
    if (-not (Get-ChildItem -LiteralPath $partial -Force | Select-Object -First 1)) {
        Write-Error "$kind/$day arrived empty. Run the script again to retry."
    }
    for ($try = 1; $try -le $RENAME_TRIES; $try++) {
        try {
            Rename-Item -LiteralPath $partial $day
            break
        }
        catch {
            if ($try -eq $RENAME_TRIES) {
                Write-Error ("could not rename $partial to $day after $RENAME_TRIES tries " +
                    "(a file is locked). The copy is complete; rename it by hand or rerun.")
            }
            Start-Sleep -Seconds 1
        }
    }
    $copied++
}

Write-Host "Done: copied $copied new folders, $present already here, today ($today UTC) skipped."
Write-Host "Local copy: $LOCAL_DIR"
