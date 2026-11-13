#!/usr/bin/env bash
# Health check for the transit logger, run by cron every 10 minutes (deploy/SETUP.md, step 8).
#
# During service hours (05:00-01:00 America/Vancouver) it warns if logs/logger.log has no OK
# line from the last 6 minutes. The warning is printed and, if DISCORD_WEBHOOK_URL is set in
# .env, posted to that Discord webhook (skipped silently if it is not set). The webhook URL is
# never printed.
#
# The first 10 minutes after 05:00 are skipped too: the logger resumes at 05:00, and the last
# OK line before that is from around 01:00.
#
# Exit code: 0 = healthy or outside service hours, 1 = warning, 2 = tzdata missing.
# HEALTH_CHECK_NOW (POSIX seconds) overrides the current time; it exists for the tests.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="$REPO_DIR/logs/logger.log"
ENV_FILE="$REPO_DIR/.env"
MAX_AGE_S=360
START_GRACE_MIN=10

# Without tzdata, `TZ=America/Vancouver date` silently falls back to UTC (7 hours off).
if [[ ! -e /usr/share/zoneinfo/America/Vancouver ]]; then
  echo "ERROR: tzdata is missing (no /usr/share/zoneinfo/America/Vancouver): sudo apt install tzdata" >&2
  exit 2
fi

now=${HEALTH_CHECK_NOW:-$(date -u +%s)}
hhmm=$(TZ=America/Vancouver date -d "@$now" +%H%M)
# 10# forces base 10, so "08" is not read as octal.
minute_of_day=$((10#${hhmm:0:2} * 60 + 10#${hhmm:2:2}))
if ((minute_of_day >= 60 && minute_of_day < 5 * 60 + START_GRACE_MIN)); then
  exit 0
fi

problem=""
if [[ ! -f "$LOG_FILE" ]]; then
  problem="logs/logger.log does not exist"
else
  # Log lines look like:
  #   2026-11-13T07:43:21Z [00:43:21 PT] INFO trip_updates OK trip_updates_074321.pb.gz ...
  # The bracketed local time is optional, so lines written before it was added still match.
  # Only the leading UTC timestamp is parsed.
  last_ok=$(tail -n 2000 "$LOG_FILE" | grep -E '^[0-9T:-]+Z (\[[0-9:]+ PT\] )?INFO [a-z_]+ OK ' | tail -n 1 || true)
  if [[ -z "$last_ok" ]]; then
    problem="no OK line in the last 2000 lines of logs/logger.log"
  else
    ts=${last_ok%% *}
    age=$((now - $(date -u -d "$ts" +%s)))
    if ((age > MAX_AGE_S)); then
      problem="last OK line is $((age / 60)) min old ($ts)"
    fi
  fi
fi

if [[ -z "$problem" ]]; then
  exit 0
fi

message="WARNING transit-logger on $(hostname): $problem. Check: journalctl -u transit-logger -n 50"
echo "$(date -u -d "@$now" +%Y-%m-%dT%H:%M:%SZ) $message"

webhook=""
if [[ -f "$ENV_FILE" ]]; then
  webhook=$(grep -E '^DISCORD_WEBHOOK_URL=' "$ENV_FILE" | tail -n 1 | cut -d= -f2- | tr -d "\"'\r" || true)
fi
if [[ -n "$webhook" ]]; then
  # The message has no quotes or backslashes (the timestamp matched the regex above), so it can
  # go into the JSON as is. The URL reaches curl as config on stdin (-K -), never as an argument,
  # so it does not show in ps; printf is a bash builtin, so it starts no process either.
  if ! printf 'url = "%s"\n' "$webhook" | curl -fsS -m 15 -o /dev/null -K - \
    -H "Content-Type: application/json" -d "{\"content\": \"$message\"}" 2>/dev/null; then
    echo "could not post the warning to Discord (webhook URL not shown)"
  fi
fi
exit 1
