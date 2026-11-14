"""Print delay statistics for one service date's labels file (overall, per route, per hour).

Run from the repo root:
    python scripts/day_stats.py --date 2026-11-13 --data-root DIR

Reads DIR/labels/<date>.parquet and route numbers from the static GTFS in effect that day
(DIR/static). --data-root defaults to the repo's data/ folder; use the folder made by
scripts/pull_data.ps1 for the server copy. Target routes come from configs/routes.yaml.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from transit.gtfs.static import latest_version
from transit.logger import poll

LOCAL_TZ = "America/Vancouver"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --date (service date) and the optional --data-root."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="folder holding labels/ and static/ (default: the repo's data/ folder)",
    )
    return parser.parse_args(argv)


def target_routes(root: Path) -> list[str]:
    """Return the target route numbers from configs/routes.yaml, in config order."""
    config = yaml.safe_load((root / "configs" / "routes.yaml").read_text(encoding="utf-8"))
    return [route for group in config["target_routes"].values() for route in group]


def route_names(static_dir: Path, service_date: date) -> pd.Series:
    """Return route_short_name indexed by route_id from the static GTFS in effect that day."""
    zip_path = latest_version(static_dir, service_date)
    if zip_path is None:
        raise FileNotFoundError(f"no static GTFS saved on or before {service_date} in {static_dir}")
    with zipfile.ZipFile(zip_path) as archive, archive.open("routes.txt") as f:
        routes = pd.read_csv(f, dtype=str)
    routes.columns = [c.strip() for c in routes.columns]
    return routes.set_index("route_id")["route_short_name"]


def load_day(data_root: Path, service_date: date) -> pd.DataFrame:
    """Load one labels file with added route (public number) and hour (local scheduled) columns."""
    df = pd.read_parquet(Path(data_root) / "labels" / f"{service_date.isoformat()}.parquet")
    df["route"] = df["route_id"].map(route_names(Path(data_root) / "static", service_date))
    scheduled = pd.to_datetime(df["scheduled_arrival_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
    df["hour"] = scheduled.dt.hour
    return df


def delay_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Return rows, median, p90 and % more than 3 min late of delay_s, grouped by a column."""
    return df.groupby(by)["delay_s"].agg(
        rows="size",
        median="median",
        p90=lambda s: s.quantile(0.9),
        late3=lambda s: 100 * (s > 180).mean(),
    )


def summary_lines(df: pd.DataFrame) -> list[str]:
    """Return the overall summary: counts, time span, delay percentiles and label sources."""
    d = df["delay_s"]
    late, early = 100 * (d > 180).mean(), 100 * (d < -60).mean()
    local = pd.to_datetime(df["scheduled_arrival_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
    return [
        f"rows {len(df):,}  trips {df['trip_id'].nunique():,}  routes {df['route'].nunique()}",
        f"scheduled arrivals (local) {local.min():%H:%M} to {local.max():%H:%M}",
        f"median delay {d.median():.0f} s  p10 {d.quantile(0.1):.0f} s  "
        f"p90 {d.quantile(0.9):.0f} s  mean {d.mean():.0f} s",
        f"> 3 min late: {late:.1f}%   > 1 min early: {early:.1f}%",
        f"label_source: {df['label_source'].value_counts().to_dict()}",
    ]


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Print the statistics for --date; return 1 if the labels or static GTFS are missing."""
    args = parse_args(argv)
    root = root or poll.find_repo_root()
    data_root = args.data_root or root / "data"
    try:
        df = load_day(data_root, args.date)
    except FileNotFoundError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    print("\n".join(summary_lines(df)))
    print()
    routes = delay_table(df, "route").reindex(target_routes(root))
    routes["rows"] = routes["rows"].fillna(0).astype(int)
    print("per route (config order):")
    print(routes.round(1).to_string())
    print()
    print("per local hour (scheduled arrival):")
    print(delay_table(df, "hour").round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
