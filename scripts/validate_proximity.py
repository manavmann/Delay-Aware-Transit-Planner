"""Check GPS-proximity arrivals against trip-update labels on middle stops, and apply the gate.

Run from the repo root:
    python scripts/validate_proximity.py --data-root DIR [--days 2026-11-18,2026-11-20,2026-11-22]

For each day (train-window days only; anything else is refused) and radius R (default 50, 75 and
100 m), the proximity method of src/transit/labels/proximity.py is applied to the MIDDLE stops
(neither a trip's first nor its last scheduled stop) that already have a trip_update label.
Reported per R: coverage (share of those stops the method resolves) and the difference
proximity - trip-update label in seconds, signed and absolute (median and 90th percentile). Also
shown: the share of trips that ran whose final stop the method resolves.

Gate: the best R (among radii with median absolute difference <= GATE_MAX_MEDIAN_ABS_S, the one
with the highest coverage; if none, the smallest median absolute difference) passes when its
median absolute difference is <= 90 s and its coverage >= 70%. Results go to
<data root>/outputs/eval/labels/proximity_validation.md and .json (outside outputs/report/).
No network requests.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from transit.eval.splits import load_splits, resolve_split
from transit.gtfs.static import latest_version
from transit.labels import proximity as px
from transit.labels import reconstruct as rc
from transit.logger.poll import find_repo_root

DEFAULT_DAYS = "2026-11-18,2026-11-20,2026-11-22"  # Wed, Fri, Sun of the train window
GATE_MAX_MEDIAN_ABS_S = 90.0
GATE_MIN_COVERAGE = 0.70
OUT = Path("outputs") / "eval" / "labels"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--days", default=DEFAULT_DAYS, help="comma-separated train days")
    parser.add_argument("--radii", default="50,75,100", help="comma-separated radii in metres")
    args = parser.parse_args(argv)
    args.days = [date.fromisoformat(d) for d in args.days.split(",") if d]
    args.radii = [float(r) for r in args.radii.split(",") if r]
    if not args.days or not args.radii or min(args.radii) <= 0:
        parser.error("need at least one day and positive radii")
    return args


def check_train_days(days: list[date], root: Path, labels_dir: Path) -> None:
    """Raise ValueError unless every day is in the final split's train window."""
    train = set(
        resolve_split(load_splits(root / "configs" / "splits.yaml"), "final", labels_dir)["train"]
    )
    outside = [d for d in days if d not in train]
    if outside:
        raise ValueError(f"not train days (refused): {', '.join(map(str, outside))}")


def day_differences(data_root: Path, day: date, radii: list[float]) -> dict:
    """Return per radius the middle-stop differences (s; NaN = unresolved) and the final-stop
    resolution flags for one day."""
    tu = rc._frame(rc.load_polls(data_root / "parsed", day, "trip_updates"))
    tu = tu[tu["start_date"] == day.strftime("%Y%m%d")].dropna(subset=["trip_id"])
    windows = tu.groupby("trip_id")["poll_time_utc"].agg(first_ms="min", last_ms="max")
    vp_all = rc._frame(rc.load_polls(data_root / "parsed", day, "vehicle_positions"))
    switches = px.switch_times(vp_all)
    positions = px.window_positions(vp_all, windows)
    zip_path = latest_version(data_root / "static", day)
    coords = px.load_stop_coords(zip_path)
    seqs = px.previous_sequences(rc.load_schedule(zip_path))
    labels = pd.read_parquet(data_root / "labels" / f"{day}.parquet")
    labels = labels[labels["label_source"] == "trip_update"]
    labels = labels.assign(stop_sequence=labels["stop_sequence"].astype("int64"))
    middle = labels.merge(
        seqs.drop(columns="stop_id"), on=["trip_id", "stop_sequence"], how="inner"
    )
    middle = middle[~middle["is_first"] & ~middle["is_last"]].reset_index(drop=True)
    epoch = pd.Timestamp(0, tz="UTC")
    observed = (
        (pd.to_datetime(middle["observed_arrival_utc"], utc=True) - epoch)
        / pd.Timedelta(milliseconds=1)
    ).to_numpy(
        "float64"
    )  # UTC ms, whatever unit the parquet column has
    finals = seqs[seqs["is_last"] & seqs["trip_id"].isin(set(labels["trip_id"]))]
    finals = finals.reset_index(drop=True)
    out = {}
    for radius in radii:
        prox = px.proximity_arrivals(positions, middle, coords, switches, radius)
        final = px.proximity_arrivals(positions, finals, coords, switches, radius)
        out[radius] = {
            "diff_s": (prox - observed) / 1000,
            "final_resolved": ~np.isnan(final),
        }
    return out


def summarise(diffs: np.ndarray, final_resolved: np.ndarray, radius: float) -> dict:
    """Return coverage and difference statistics for one radius."""
    ok = diffs[~np.isnan(diffs)]
    absolute = np.abs(ok)

    def q(values, p):
        return float(np.quantile(values, p)) if len(values) else float("nan")

    return {
        "radius_m": radius,
        "middle_stops": int(len(diffs)),
        "coverage": float(len(ok) / len(diffs)) if len(diffs) else float("nan"),
        "signed_median_s": q(ok, 0.5),
        "signed_p10_s": q(ok, 0.1),
        "signed_p90_s": q(ok, 0.9),
        "abs_median_s": q(absolute, 0.5),
        "abs_p90_s": q(absolute, 0.9),
        "final_stop_coverage": float(final_resolved.mean()) if len(final_resolved) else 0.0,
    }


def gate(rows: list[dict]) -> tuple[dict, bool]:
    """Return (best radius row, passed) by the rule in the module docstring."""
    good = [r for r in rows if r["abs_median_s"] <= GATE_MAX_MEDIAN_ABS_S]
    if good:
        best = max(good, key=lambda r: r["coverage"])
    else:
        best = min(rows, key=lambda r: r["abs_median_s"])
    passed = best["abs_median_s"] <= GATE_MAX_MEDIAN_ABS_S and best["coverage"] >= GATE_MIN_COVERAGE
    return best, passed


def markdown(rows: list[dict], best: dict, passed: bool, days: list[date]) -> str:
    """Return the validation report as markdown."""
    lines = [
        "# GPS-proximity arrivals vs trip-update labels (middle stops)",
        "",
        f"Days: {', '.join(map(str, days))} (train window). Difference = proximity - trip-update "
        "label, seconds (positive = proximity later).",
        "",
        "| R (m) | middle stops | coverage | signed median | signed p10 / p90 | abs median | "
        "abs p90 | final-stop coverage |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['radius_m']:g} | {r['middle_stops']:,} | {r['coverage']:.1%} | "
            f"{r['signed_median_s']:+.0f} | {r['signed_p10_s']:+.0f} / {r['signed_p90_s']:+.0f} | "
            f"{r['abs_median_s']:.0f} | {r['abs_p90_s']:.0f} | {r['final_stop_coverage']:.1%} |"
        )
    verdict = "PASSED" if passed else "FAILED"
    lines += [
        "",
        f"Gate (median abs <= {GATE_MAX_MEDIAN_ABS_S:g} s and coverage >= "
        f"{GATE_MIN_COVERAGE:.0%} on middle stops): best R = {best['radius_m']:g} m, "
        f"**{verdict}** (median abs {best['abs_median_s']:.0f} s, "
        f"coverage {best['coverage']:.1%}).",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Run the validation; return 0 when the gate passes, 2 when it fails, 1 on an error."""
    args = parse_args(argv)
    root = root or find_repo_root()
    data_root = args.data_root.resolve()
    try:
        check_train_days(args.days, root, data_root / "labels")
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    per_radius = {r: ([], []) for r in args.radii}
    for day in args.days:
        for radius, result in day_differences(data_root, day, args.radii).items():
            per_radius[radius][0].append(result["diff_s"])
            per_radius[radius][1].append(result["final_resolved"])
    rows = [summarise(np.concatenate(d), np.concatenate(f), r) for r, (d, f) in per_radius.items()]
    best, passed = gate(rows)
    md = markdown(rows, best, passed, args.days)
    out = data_root / OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "proximity_validation.md").write_text(md, encoding="utf-8")
    record = {
        "days": [d.isoformat() for d in args.days],
        "radii": rows,
        "best_radius_m": best["radius_m"],
        "passed": passed,
        "gate": {"max_median_abs_s": GATE_MAX_MEDIAN_ABS_S, "min_coverage": GATE_MIN_COVERAGE},
    }
    (out / "proximity_validation.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(md)
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
