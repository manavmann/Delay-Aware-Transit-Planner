"""Evaluate the planners by replaying their itineraries on what the buses actually did.

Run from the repo root:
    python scripts/evaluate.py --split final --data-root DIR [--workers 4]

Days: the scored part of the split (final: calibration window; milestone1 and smoke: test),
weekdays only. held_out_test is only used with --split final --final, which prints the same
warning banner as the other scripts; without --final its days are never selected or read.

For --n-requests seeded random requests (src/transit/eval/replay.py: target-route stops at
different hubs, departure 06:00-21:00, deadline = departure + fastest scheduled travel time +
5-30 min), three planners each pick one itinerary: schedule-only (earliest scheduled arrival),
mean-delay (earliest expected arrival, median mode) and risk-aware (highest Monte Carlo
p_on_time with --scenarios scenarios, then earliest median arrival). Each itinerary is replayed
on the observed arrival labels (observed arrival also used as departure; scheduled departure at a
trip's first stop; SkyTrain on schedule; minimum transfer time applied; a missed connection
takes the next trip of the route that actually ran). Requests with a missing label are counted as
unreplayable for that planner. A trip's last stop is never labelled (the trip_updates feed never
lists it, and GPS-proximity arrivals failed their validation gate on coverage: see
scripts/validate_proximity.py), so by default (--impute-last-stop) the arrival there is estimated
from the trip's last observed stop plus the scheduled running time (counted in the summary);
--no-impute-last-stop applies the strict rule (unreplayable) instead.

Writes <prefix>_rows.csv, _comparison.csv, _calibration.csv, _calibration.png, _summary.md and
_summary.json to <data root>/outputs/eval/practice/ (prefix eval_practice), or with --final to
<data root>/outputs/eval/heldout/ (prefix eval_heldout); --out-prefix changes the prefix. That
folder is outside outputs/report/, which build_report.py clears. Results do not depend on
--workers. No network requests.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from transit.eval import metrics, replay
from transit.eval.splits import (
    SplitError,
    add_split_arguments,
    check_split_arguments,
    describe_days,
    select_split_days,
    warn_held_out,
)
from transit.logger.poll import find_repo_root, load_config
from transit.planner.astar import MIN_TRANSFER_S

EVAL = Path("outputs") / "eval"


def output_dir(data_root: Path, held_out: bool) -> Path:
    """Return <data root>/outputs/eval/heldout with --final, else .../eval/practice."""
    return Path(data_root) / EVAL / ("heldout" if held_out else "practice")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options; --final only with --split final."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_split_arguments(parser)
    parser.add_argument("--n-requests", type=int, default=500, help="random requests")
    parser.add_argument("--seed", type=int, default=310, help="seed of requests and Monte Carlo")
    parser.add_argument("--scenarios", type=int, default=500, help="Monte Carlo scenarios")
    parser.add_argument(
        "--k", type=int, default=5, help="itineraries the risk-aware planner scores"
    )
    parser.add_argument("--workers", type=int, default=1, help="worker processes")
    parser.add_argument("--model", type=Path, default=None, help="quantile model JSON")
    parser.add_argument("--out-prefix", default=None, help="output file prefix")
    parser.add_argument(
        "--impute-last-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="estimate the (never labelled) arrival at a trip's last stop from its last observed "
        "stop plus the scheduled running time (default); --no-impute-last-stop counts it "
        "unreplayable",
    )
    args = parser.parse_args(argv)
    check_split_arguments(parser, args)
    for name in ("n_requests", "scenarios", "k", "workers"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    return args


def scored_weekdays(root: Path, data_root: Path, split: str, final: bool):
    """Return (SplitDays, weekday scored days). Raises SplitError when there are none."""
    days = select_split_days(root / "configs" / "splits.yaml", data_root / "labels", split, final)
    weekdays = [d for d in days.test_days if d.weekday() < 5]
    if not weekdays:
        raise SplitError(f"split {split}: no labelled weekday in {days.score_part}")
    return days, weekdays


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Select the days (printing the held-out banner with --final) and run the evaluation."""
    args = parse_args(argv)
    root = root or find_repo_root()
    data_root = (args.data_root or root / "data").resolve()
    if args.final:
        warn_held_out()
    try:
        split_days, days = scored_weekdays(root, data_root, args.split, args.final)
    except SplitError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    return run(args, split_days, days, root, data_root)


def markdown_table(frame: pd.DataFrame, formats: dict[str, str]) -> str:
    """Return a markdown table of frame; formats maps a column to a format spec."""
    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "|" + "---|" * len(frame.columns),
    ]
    for _, r in frame.iterrows():
        cells = []
        for c in frame.columns:
            v = r[c]
            if c in formats and isinstance(v, int | float | np.floating | np.integer):
                cells.append("n/a" if pd.isna(v) else format(v, formats[c]))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


COMPARISON_FORMATS = {
    "pct_unreplayable": ".1f",
    "on_time_rate": ".1%",
    "missed_transfers_per_trip": ".3f",
    "missed_first_rate": ".1%",
    "mean_slack_min": ".1f",
    "median_slack_min": ".1f",
    "median_travel_min": ".1f",
}
CALIBRATION_FORMATS = {"mean_predicted": ".3f", "observed_on_time": ".3f", "gap": "+.3f"}


def reason_counts(rows: pd.DataFrame) -> pd.DataFrame:
    """Return counts of unreplayable reasons per planner, with ids stripped."""
    bad = rows[~rows["replayable"].astype(bool)].copy()
    if bad.empty:
        return pd.DataFrame(columns=["planner", "reason", "n"])
    kind = bad["reason"].fillna("").str.replace(r"(trip|stop) \S+", r"\1 _", regex=True)
    kind = kind.str.replace(r"^no itinerary: .*", "no itinerary", regex=True)
    kind = kind.str.replace(r"^planner error: .*", "planner error", regex=True)
    bad["reason"] = kind
    return bad.groupby(["planner", "reason"]).size().reset_index(name="n")


def run(args, split_days, days: list[date], root: Path, data_root: Path) -> int:
    """Load each day, make the requests, plan and replay them, and write the results."""
    from transit.planner import delays

    started = time.perf_counter()
    cfg = load_config(root)
    cfg["paths"]["static_dir"] = str(data_root / "static")
    try:
        model_path = delays.find_model(data_root / "models", args.model)
    except FileNotFoundError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    contexts = {
        day: replay.load_day_context(cfg, root, data_root, day, model_path, args.impute_last_stop)
        for day in days
    }
    loaded = time.perf_counter()
    min_transfer = int(cfg["planner"].get("min_transfer_s", MIN_TRANSFER_S))
    rail = set(cfg["planner"]["rail_routes"])
    requests, redrawn = replay.make_requests(
        {d: c.graph for d, c in contexts.items()}, args.n_requests, args.seed, rail, min_transfer
    )
    drawn = time.perf_counter()
    settings = replay.Settings(
        k=args.k,
        scenarios=args.scenarios,
        seed=args.seed,
        min_transfer_s=min_transfer,
        timezone=cfg["planner"]["timezone"],
    )
    rows = pd.DataFrame(replay.run_all(contexts, requests, settings, args.workers))
    evaluated = time.perf_counter()

    comparison = metrics.compare(rows, replay.PLANNERS)
    risk = rows[(rows["planner"] == "risk_aware") & rows["replayable"].astype(bool)]
    calibration = metrics.calibration_bins(risk["p_on_time"], risk["on_time"])
    brier = metrics.brier_score(risk["p_on_time"], risk["on_time"])
    reasons = reason_counts(rows)
    found = rows[rows["found"].astype(bool)]
    plan_time = found.groupby("planner")["plan_s"].mean()
    first_stop = int(found["first_stop_departures"].fillna(0).sum())
    imputed = int(found["imputed_last_stops"].fillna(0).sum())
    runtime = {
        "load_s": round(loaded - started, 1),
        "requests_s": round(drawn - loaded, 1),
        "plan_and_replay_s": round(evaluated - drawn, 1),
        "total_s": round(evaluated - started, 1),
        "mean_plan_s": {p: round(float(plan_time.get(p, np.nan)), 3) for p in replay.PLANNERS},
    }

    held_out = split_days.held_out
    prefix = args.out_prefix or ("eval_heldout" if held_out else "eval_practice")
    out = output_dir(data_root, held_out)
    out.mkdir(parents=True, exist_ok=True)
    title = f"Planner evaluation, split {args.split} {split_days.score_part}"
    plot = metrics.plot_calibration(
        calibration, out / f"{prefix}_calibration.png", f"Risk-aware P(on time): {title}"
    )
    rows.to_csv(out / f"{prefix}_rows.csv", index=False)
    comparison.to_csv(out / f"{prefix}_comparison.csv", index=False)
    calibration.to_csv(out / f"{prefix}_calibration.csv", index=False)

    in_sample = (
        "Practice run on the calibration window: the conformal adjustment and the delay tails "
        "(and their shares) were fitted on these days, so the calibration check is in-sample."
        if args.split == "final" and not held_out
        else ""
    )
    lines = [
        f"# {title}",
        "",
        *(["**SCORED ON HELD-OUT TEST (--final).**", ""] if held_out else []),
        f"Days: {describe_days(days, 0)} (weekdays of {split_days.score_part}). "
        f"{len(requests)} requests (seed {args.seed}; redrawn: "
        + ", ".join(f"{k} {v}" for k, v in redrawn.items())
        + f"). Risk-aware: k {args.k}, {args.scenarios} scenarios. Minimum transfer "
        f"{min_transfer} s. Model {model_path.name}. Workers {args.workers}.",
        "",
        "Replay: observed arrival labels are used as both arrival and departure times; at a "
        "trip's first stop (never labelled) the scheduled departure is used "
        f"({first_stop} boardings); SkyTrain runs on schedule; a missed connection takes the "
        "next trip of the route that actually ran. "
        + (
            "Last-stop arrivals imputed (last observed stop + scheduled running time): "
            f"{imputed} alightings."
            if args.impute_last_stop
            else "A trip's last stop is never labelled; alighting there is unreplayable."
        ),
        "",
        *([in_sample, ""] if in_sample else []),
        "## Planner comparison",
        "",
        markdown_table(comparison, COMPARISON_FORMATS),
        "",
        f"Common subset: {len(metrics.common_requests(rows))} requests replayable by all three.",
        "",
        "## Calibration of risk-aware P(on time)",
        "",
        markdown_table(calibration, CALIBRATION_FORMATS),
        "",
        f"Brier score {brier:.4f} over {len(risk)} replayable requests. Plot: {plot.name}.",
        "",
        "## Unreplayable reasons",
        "",
        markdown_table(reasons, {}) if len(reasons) else "None.",
        "",
        "## Runtime",
        "",
        f"Load {runtime['load_s']} s, requests {runtime['requests_s']} s, plan + replay "
        f"{runtime['plan_and_replay_s']} s, total {runtime['total_s']} s. Mean planning time per "
        "request: " + ", ".join(f"{p} {s:.3f} s" for p, s in runtime["mean_plan_s"].items()) + ".",
        "",
    ]
    summary_md = "\n".join(lines)
    (out / f"{prefix}_summary.md").write_text(summary_md, encoding="utf-8")
    record = {
        "split": args.split,
        "scored_part": split_days.score_part,
        "held_out": held_out,
        "days": [d.isoformat() for d in days],
        "n_requests": len(requests),
        "seed": args.seed,
        "scenarios": args.scenarios,
        "k": args.k,
        "workers": args.workers,
        "model": str(model_path),
        "redrawn": redrawn,
        "comparison": comparison.to_dict(orient="records"),
        "calibration": calibration.to_dict(orient="records"),
        "brier": brier,
        "unreplayable_reasons": reasons.to_dict(orient="records"),
        "first_stop_departures": first_stop,
        "impute_last_stop": args.impute_last_stop,
        "imputed_last_stops": imputed,
        "runtime_s": runtime,
    }
    (out / f"{prefix}_summary.json").write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8"
    )
    print(summary_md)
    print(f"saved {out / prefix}_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
