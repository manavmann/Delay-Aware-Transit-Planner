"""Make exactly one real request per feed (no retries), parse it, and print a short summary.

Run from the repo root: python scripts/live_check.py
Each request counts against the daily budget. Never prints the API key or the request URL.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv

from transit.logger import poll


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
) -> int:
    """Request each feed once (retries=0), save raw, parse and print; return 1 on any failure."""
    if not poll.in_service(clock(), cfg["polling"]["service_start_hour"]):
        print("inside the 01:00-04:59 blackout; not polling")
        return 1
    counter = poll.Counter(root / cfg["paths"]["counter_file"], clock)
    print(f"static GTFS version: {ctx.static.version}")
    print(f"requests today before: {counter.count}")
    status = 0
    for feed, url in cfg["api"]["feeds"].items():
        print(f"\n===== {feed} =====")
        try:
            raw = poll.request_feed(
                feed, url, api_key, counter, safety_cap=cfg["api"]["safety_cap"], retries=0
            )
        except (poll.FeedError, poll.BudgetExhausted) as exc:  # messages hold no key or URL
            print(f"request failed: {exc}")
            status = 1
            continue
        poll_time = datetime.now(timezone.utc)
        raw_path = poll.save_raw(raw, feed, root / cfg["paths"]["raw_dir"], poll_time)
        print(f"raw saved: {raw_path.relative_to(root)} ({len(raw):,} bytes)")
        summarize(feed, poll.parse_feed(raw, feed, ctx, poll_time), ctx, root)
    print(f"\nrequests today after: {counter.count}")
    return status


def main() -> int:
    """Load config, key and static GTFS, then run the check."""
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    root = poll.find_repo_root()
    cfg = poll.load_config(root)
    load_dotenv(root / ".env")
    api_key = os.environ.get("TRANSLINK_API_KEY")
    if not api_key:
        print("TRANSLINK_API_KEY is not set in .env", file=sys.stderr)
        return 2
    tz = ZoneInfo(cfg["polling"]["timezone"])
    ctx = poll.build_parse_context(cfg, root)
    return run(cfg, root, api_key, ctx, lambda: datetime.now(tz))


if __name__ == "__main__":
    sys.exit(main())
