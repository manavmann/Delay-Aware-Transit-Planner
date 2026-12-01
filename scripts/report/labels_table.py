"""Build labels for a range of service dates and write the label cleaning table.

Uses the same build_day as scripts/build_labels.py, prints one summary line per day plus a totals
row, flags unusual days, and writes label_cleaning.csv / .md and labels_full_report.txt to the
output folder. Run through scripts/report/build_report.py.
"""

from __future__ import annotations

import importlib.util
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from transit.labels.reconstruct import RULES, build_day, cross_check_stats
from transit.logger import poll

TZ = ZoneInfo("America/Vancouver")
UTC = ZoneInfo("UTC")
POLL_START, POLL_END = time(5, 0), time(1, 0)  # logger window, local; the end is the next day
EXPECTED_POLLS = 20 * 3600 // 150  # 480 polls per service day, one every 150 s
GAP_FLAG_MIN = 10
COUNT_COLUMNS = ["reconstructed", *RULES, "final"]


def _build_labels_module(root: Path):
    """Import scripts/build_labels.py (for data_dirs and format_report)."""
    spec = importlib.util.spec_from_file_location(
        "build_labels", root / "scripts" / "build_labels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def poll_times(parsed_dir: Path, service_date: date, feed: str = "trip_updates") -> list[datetime]:
    """Return the local times of a feed's polls inside the service date's logger window.

    Read from the part file names (part_HHMMSS.parquet, UTC, in the UTC-date folders the service
    date spans), so no data is loaded.
    """
    times = []
    for day in (service_date, service_date + timedelta(days=1)):
        folder = Path(parsed_dir) / day.isoformat() / feed
        if not folder.is_dir():
            continue
        for path in folder.glob("part_*.parquet"):
            hms = path.stem.split("_")[1]
            utc = datetime.combine(day, time(int(hms[:2]), int(hms[2:4]), int(hms[4:6])))
            times.append(utc.replace(tzinfo=UTC).astimezone(TZ))
    start = datetime.combine(service_date, POLL_START, TZ)
    end = datetime.combine(service_date + timedelta(days=1), POLL_END, TZ)
    return sorted(t for t in times if start <= t < end)


def longest_gap_min(times: list[datetime], service_date: date) -> float:
    """Return the longest stretch without a poll in the logger window, in minutes (window edges
    count, so no polls at all gives the whole 20 h)."""
    edges = [
        datetime.combine(service_date, POLL_START, TZ),
        *times,
        datetime.combine(service_date + timedelta(days=1), POLL_END, TZ),
    ]
    return float(max(np.diff([t.timestamp() for t in edges]) / 60))


def flag_days(df: pd.DataFrame) -> list[str]:
    """Return a '; '-joined list of reasons per day that looks unusual (empty when none).

    Weekdays are compared with weekdays and weekend days with weekend days.
    """
    weekend = df["weekday"].isin(["Sat", "Sun"])
    kept_median = df["final_pct"].median()
    cross_median = df["vp_crosscheck_median_s"].median()
    flags = []
    for i, r in df.iterrows():
        peers = df[weekend == weekend[i]]
        f = []
        if not r["next_utc_folder"]:
            f.append("next UTC folder missing: evening after 16:00 local not labelled")
        if r["polls"] < 0.95 * EXPECTED_POLLS:
            f.append(f"{r['polls']} of {EXPECTED_POLLS} polls")
        if r["longest_poll_gap_min"] > GAP_FLAG_MIN:
            f.append(f"trip_updates gap {r['longest_poll_gap_min']:.0f} min")
        if r["longest_vp_gap_min"] > GAP_FLAG_MIN:
            f.append(f"vehicle_positions gap {r['longest_vp_gap_min']:.0f} min")
        if r["final"] < 0.8 * peers["final"].median():
            f.append(f"final rows {100 * r['final'] / peers['final'].median():.0f}% of peer median")
        if r["final_pct"] < kept_median - 5:
            f.append(f"kept {r['final_pct']}% (median {kept_median}%)")
        med = r["vp_crosscheck_median_s"]
        if pd.notna(med) and med > 2 * cross_median:
            f.append(f"cross-check median {med:.0f} s")
        flags.append("; ".join(f))
    return flags


def totals_row(df: pd.DataFrame, all_diffs: list[np.ndarray]) -> dict:
    """Return the TOTAL row: summed counts, overall kept %, pooled cross-check."""
    total = {"service_date": "TOTAL", "weekday": "", "static_gtfs": ""}
    for c in [*COUNT_COLUMNS, "vp_crosscheck_n", "polls"]:
        total[c] = int(df[c].sum())
    total["final_pct"] = round(100 * total["final"] / total["reconstructed"], 1)
    _, med, p90 = cross_check_stats(np.concatenate(all_diffs) if all_diffs else np.empty(0))
    total["vp_crosscheck_median_s"] = None if med is None else round(med, 1)
    total["vp_crosscheck_p90_s"] = None if p90 is None else round(p90, 1)
    total["longest_poll_gap_min"] = df["longest_poll_gap_min"].max()
    total["longest_vp_gap_min"] = df["longest_vp_gap_min"].max()
    total["next_utc_folder"] = ""
    total["flags"] = ""
    return total


def summary_line(r: pd.Series) -> str:
    """Return the one-line summary of a day (or the totals row)."""
    removed = " ".join(f"{rule}={int(r[rule]):,}" for rule in RULES)
    med = r["vp_crosscheck_median_s"]
    cross = "n/a" if pd.isna(med) else f"{med:.0f}s"
    line = (
        f"{r['service_date']:<10} {r['weekday']:<3} recon={int(r['reconstructed']):>9,} | "
        f"{removed} | final={int(r['final']):>9,} ({r['final_pct']}%) | xcheck med {cross}"
    )
    return line + (f"  <-- {r['flags']}" if r["flags"] else "")


def markdown(table: pd.DataFrame, start: date, end: date) -> str:
    """Return the cleaning table as a markdown document."""
    cols = ["service_date", "weekday", *COUNT_COLUMNS, "final_pct", "vp_crosscheck_median_s"]
    cols += ["polls", "longest_poll_gap_min", "flags"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in COUNT_COLUMNS or c == "polls":
                cells.append(f"{int(v):,}")
            else:
                cells.append("" if pd.isna(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    note = (
        f"# Label cleaning, service dates {start} to {end}\n\n"
        "Rows removed by each rule (applied in this order) by "
        "`transit.labels.reconstruct.build_day`. Cross-check = median |trip-update label - "
        "vehicle-position arrival| in seconds. Polls = trip_updates polls in the 05:00-01:00 "
        f"logger window (expected {EXPECTED_POLLS}).\n\n"
    )
    return note + "\n".join(lines) + "\n"


def build(data_root: Path, start: date, end: date, out_dir: Path, root: Path) -> pd.DataFrame:
    """Build labels for start..end under data_root, print the summary, write the tables and
    return the table (days plus TOTAL)."""
    build_labels = _build_labels_module(root)
    dirs = build_labels.data_dirs(poll.load_config(root)["paths"], root, data_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, all_diffs, full = [], [], []
    day = start
    while day <= end:
        path, rep = build_day(day, **dirs)
        full.append(build_labels.format_report(rep))
        full.append(f"  wrote {path}" if path else "  no trip_updates parsed for this date")
        n, med, p90 = cross_check_stats(rep.vp_abs_diff_s)
        all_diffs.append(rep.vp_abs_diff_s)
        tu_polls = poll_times(dirs["parsed_dir"], day)
        vp_polls = poll_times(dirs["parsed_dir"], day, "vehicle_positions")
        recon = rep.reconstructed
        rows.append(
            {
                "service_date": day.isoformat(),
                "weekday": f"{day:%a}",
                "static_gtfs": rep.static_version,
                "reconstructed": recon,
                **{rule: rep.removed[rule] for rule in RULES},
                "final": rep.final,
                "final_pct": round(100 * rep.final / recon, 1) if recon else 0.0,
                "vp_crosscheck_n": n,
                "vp_crosscheck_median_s": None if med is None else round(med, 1),
                "vp_crosscheck_p90_s": None if p90 is None else round(p90, 1),
                "polls": len(tu_polls),
                "longest_poll_gap_min": round(longest_gap_min(tu_polls, day), 1),
                "longest_vp_gap_min": round(longest_gap_min(vp_polls, day), 1),
                "next_utc_folder": (
                    dirs["parsed_dir"] / (day + timedelta(days=1)).isoformat()
                ).is_dir(),
            }
        )
        day += timedelta(days=1)
    df = pd.DataFrame(rows)
    df["flags"] = flag_days(df)
    table = pd.concat([df, pd.DataFrame([totals_row(df, all_diffs)])], ignore_index=True)
    for _, r in table.iterrows():
        print(summary_line(r))
    table.to_csv(out_dir / "label_cleaning.csv", index=False)
    (out_dir / "label_cleaning.md").write_text(markdown(table, start, end), encoding="utf-8")
    (out_dir / "labels_full_report.txt").write_text("\n".join(full) + "\n", encoding="utf-8")
    return table
