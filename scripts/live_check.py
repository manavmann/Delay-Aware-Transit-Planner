"""Make exactly one real request per feed (no retries), parse it, and print a short summary.

Run from the repo root: python scripts/live_check.py [--source translink|transitland]
The source defaults to `source:` in configs/routes.yaml. Each request counts against that
source's daily budget. Never prints the API key or the request URL.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv
from google.protobuf.message import DecodeError
from google.transit import gtfs_realtime_pb2

from transit.logger import poll


def header_time(raw: bytes, now_utc: datetime) -> str:
    """Return the feed header timestamp as UTC text with its age, or a note if it is unset."""
    message = gtfs_realtime_pb2.FeedMessage()
    message.ParseFromString(raw)
    ts = message.header.timestamp
    if not ts:
        return "not set"
    when = datetime.fromtimestamp(ts, timezone.utc)
    return f"{when:%Y-%m-%d %H:%M:%S} UTC ({(now_utc - when).total_seconds():.0f} s old)"


def summarize(feed: str, result: poll.ParseResult, ctx: poll.ParseContext, root: Path) -> None:
    """Print the row count, unknown-trip count, target routes seen and 3 sample rows."""
    if result.duplicate:
        print("DUPLICATE header timestamp; skipped")
        return
    df = pd.DataFrame(result.rows, columns=poll.FEED_SCHEMAS[feed].names)
    print(f"rows kept (target routes): {len(df)}")
    print(f"trips not in static schedule: {len(result.unknown_trips)}")
    if result.path:
        print(f"parsed file: {result.path.relative_to(root)}")
    if len(df):
        short_by_id = {
            rid: name for name, ids in ctx.static.route_ids_by_short_name.items() for rid in ids
        }
        print("target routes seen:", sorted({short_by_id.get(r, r) for r in df["route_id"]}))
        print(df.head(3).to_string())


def run(
    cfg: dict,
    root: Path,
    api_key: str,
    ctx: poll.ParseContext,
    clock: Callable[[], datetime],
    source: str | None = None,
) -> int:
    """Request each feed once (retries=0), save raw, parse and print; return 1 on any failure."""
    if not poll.in_service(clock(), cfg["polling"]["service_start_hour"]):
        print("inside the 01:00-04:59 blackout; not polling")
        return 1
    settings = poll.source_settings(cfg, source)
    counter = poll.Counter(root / settings["counter_file"], clock)
    monthly = None
    if settings.get("monthly_cap") is not None:
        monthly = poll.MonthlyCounter(root / settings["monthly_counter_file"], clock)
    print(f"source: {settings['name']}")
    print(f"static GTFS version: {ctx.static.version}")
    print(f"requests today before: {counter.count} (safety cap {settings['safety_cap']})")
    if monthly is not None:
        print(f"requests this month before: {monthly.count} (cap {settings['monthly_cap']})")
    status = 0
    for feed, url in settings["feeds"].items():
        print(f"\n===== {feed} =====")
        try:
            raw = poll.request_feed(
                feed,
                url,
                api_key,
                counter,
                safety_cap=settings["safety_cap"],
                retries=0,
                key_in=settings["key_in"],
                no_retry=settings["no_retry"],
                monthly=monthly,
                monthly_cap=settings.get("monthly_cap"),
            )
        except (poll.FeedError, poll.BudgetExhausted) as exc:  # messages hold no key or URL
            print(f"request failed: {exc}")
            status = 1
            continue
        print("HTTP status: 200")
        poll_time = datetime.now(timezone.utc)
        raw_path = poll.save_raw(raw, feed, root / cfg["paths"]["raw_dir"], poll_time)
        poll.record_source(raw_path.parent, settings["name"])
        print(f"raw saved: {raw_path.relative_to(root)} ({len(raw):,} bytes)")
        try:
            print(f"feed header timestamp: {header_time(raw, poll_time)}")
            result = poll.parse_feed(raw, feed, ctx, poll_time)
        except DecodeError:
            print("not a valid GTFS-Realtime protobuf; raw file kept for inspection")
            status = 1
            continue
        summarize(feed, result, ctx, root)
    print(f"\nrequests today after: {counter.count}")
    if monthly is not None:
        print(f"requests this month after: {monthly.count}")
    return status


def main(argv: list[str] | None = None) -> int:
    """Load config, key and static GTFS, then run the check."""
    parser = argparse.ArgumentParser(description="One request per feed, then a short summary.")
    parser.add_argument(
        "--source", choices=sorted(poll.SOURCES), help="default: source in configs/routes.yaml"
    )
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    root = poll.find_repo_root()
    cfg = poll.load_config(root)
    key_env = poll.source_settings(cfg, args.source)["key_env"]
    load_dotenv(root / ".env")
    api_key = os.environ.get(key_env)
    if not api_key:
        print(f"{key_env} is not set in .env", file=sys.stderr)
        return 2
    tz = ZoneInfo(cfg["polling"]["timezone"])
    ctx = poll.build_parse_context(cfg, root)
    return run(cfg, root, api_key, ctx, lambda: datetime.now(tz), args.source)


if __name__ == "__main__":
    sys.exit(main())
