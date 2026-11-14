"""Build data/labels/<service_date>.parquet (the arrivals table) from the logged polls.

Run from the repo root: python scripts/build_labels.py --start YYYY-MM-DD --end YYYY-MM-DD
Reads data/parsed/, data/raw/<date>/SOURCE.txt and data/static/ (no network) and writes
data/labels/. Prints a cleaning table per service date and the vehicle-position cross-check.

--data-root DIR reads DIR/parsed, DIR/raw and DIR/static and writes DIR/labels instead, for
example the copy made by scripts/pull_data.ps1:
    python scripts/build_labels.py --start 2026-11-13 --end 2026-11-13 --data-root DIR
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from transit.labels.reconstruct import RULES, DayReport, build_day, cross_check_stats
from transit.logger import poll


def format_cross_check(diffs: np.ndarray) -> str:
    """Return one line with n, median and 90th percentile of |trip update - vehicle position|."""
    n, median, p90 = cross_check_stats(diffs)
    if n == 0:
        return "vehicle-position cross-check: no rows with both labels"
    return f"vehicle-position cross-check: n={n:,}  median |diff| {median:.0f} s  p90 {p90:.0f} s"


def format_report(report: DayReport) -> str:
    """Return the cleaning table for one service date."""
    total = report.reconstructed
    lines = [
        f"service date {report.service_date}  static GTFS {report.static_version}",
        f"  {'rule':<24}{'rows':>10}{'%':>9}",
        f"  {'reconstructed':<24}{total:>10,}{100.0 if total else 0.0:>8.1f}%",
    ]
    for rule in RULES:
        n = report.removed[rule]
        lines.append(f"  {rule:<24}{n:>10,}{100 * n / total if total else 0.0:>8.1f}%")
    final_pct = 100 * report.final / total if total else 0.0
    lines.append(f"  {'final':<24}{report.final:>10,}{final_pct:>8.1f}%")
    lines.append("  " + format_cross_check(report.vp_abs_diff_s))
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --start and --end (inclusive service dates) and the optional --data-root."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="folder holding parsed/, raw/ and static/; labels go to <data-root>/labels "
        "(default: the repo's data/ folders from configs/routes.yaml)",
    )
    args = parser.parse_args(argv)
    if args.end < args.start:
        parser.error("--end is before --start")
    return args


def data_dirs(paths: dict, root: Path, data_root: Path | None = None) -> dict[str, Path]:
    """Return the parsed, raw, static and labels folders as build_day keyword arguments.

    Without data_root they are the configured paths under the repo root (data/parsed, ...).
    With data_root each one is data_root/<last part of the configured path>, e.g.
    data_root/parsed, matching the layout scripts/pull_data.ps1 creates.
    """
    configured = {key: Path(paths[key]) for key in ("parsed_dir", "raw_dir", "static_dir")}
    configured["labels_dir"] = Path(paths.get("labels_dir", "data/labels"))
    if data_root is None:
        return {key: root / path for key, path in configured.items()}
    return {key: Path(data_root) / path.name for key, path in configured.items()}


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Build every service date from --start to --end; return 1 if a date had no static GTFS."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    root = root or poll.find_repo_root()
    dirs = data_dirs(poll.load_config(root)["paths"], root, args.data_root)
    status, all_diffs = 0, []
    day = args.start
    while day <= args.end:
        try:
            path, report = build_day(day, **dirs)
        except FileNotFoundError as exc:
            print(f"service date {day}: ERROR {exc}", file=sys.stderr)
            status = 1
        else:
            print(format_report(report))
            print(f"  wrote {path}" if path else "  no trip_updates parsed for this date")
            all_diffs.append(report.vp_abs_diff_s)
        print()
        day += timedelta(days=1)
    if all_diffs:
        print("all dates: " + format_cross_check(np.concatenate(all_diffs)))
    return status


if __name__ == "__main__":
    sys.exit(main())
