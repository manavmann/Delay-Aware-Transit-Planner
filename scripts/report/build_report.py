"""Regenerate every file in <data-root>/outputs/report/ from the logged data.

Run from the repo root:
    python scripts/report/build_report.py --data-root DIR --start 2026-11-13 --end 2026-11-28

Steps, in order (each script's console output is saved next to its results):
  1. build labels for --start..--end and write the label cleaning table
  2. scripts/run_baseline.py --split milestone1
  3. scripts/train_lgbm.py --split milestone1
  4. scripts/train_quantile.py --split final   (calibration window only; never --final)
  5. scripts/plot_delay_heatmap.py             (milestone1 train window)
  6. notebooks/eda.ipynb executed to eda.html  (milestone1 train window)
  7. scripts/plan_trip.py --from/--to/--time on --plan-date, schedule and median mode
     (median mode uses the quantile model from step 4)
  8. tables (baseline vs LightGBM, feature importance, quantile coverage/pinball), the heatmap
     PNG and report_summary.md / .json

--skip-labels reuses the labels already in DIR/labels (and their cleaning table). The other files
directly in the report folder are deleted first, so it only holds this run's results. No network
requests are made, and held_out_test is never read: no step is ever run with --final.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import labels_table  # noqa: E402
import tables  # noqa: E402

from transit.logger.poll import find_repo_root  # noqa: E402
from transit.planner.graph import next_weekday  # noqa: E402

REPORT = Path("outputs") / "report"


@dataclass
class Step:
    """One script run: its argv after the interpreter, and the text file its output goes to."""

    name: str
    argv: list[str]
    output: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, help="first service date to label")
    parser.add_argument("--end", type=date.fromisoformat, help="last service date to label")
    parser.add_argument("--skip-labels", action="store_true", help="reuse the existing labels")
    parser.add_argument("--from", dest="origin", default="51861", help="itinerary origin stop_code")
    parser.add_argument("--to", dest="destination", default="52692", help="destination stop_code")
    parser.add_argument("--time", default="08:00", help="itinerary departure time HH:MM")
    parser.add_argument(
        "--plan-date", type=date.fromisoformat, help="itinerary date (default: next weekday)"
    )
    parser.add_argument("--label", default="sfu_metrotown", help="itinerary file name prefix")
    args = parser.parse_args(argv)
    if not args.skip_labels and (args.start is None or args.end is None):
        parser.error("--start and --end are required unless --skip-labels is given")
    if args.start and args.end and args.end < args.start:
        parser.error("--end is before --start")
    return args


def script_steps(root: Path, data_root: Path, args: argparse.Namespace, plan_date: date):
    """Return the script runs of steps 2-7 in order."""
    out = data_root / REPORT
    dr = ["--data-root", str(data_root)]
    scripts = root / "scripts"
    stem = f"{args.label}_{args.time.replace(':', '')}"
    plan = [
        str(scripts / "plan_trip.py"),
        "--from",
        args.origin,
        "--to",
        args.destination,
        "--date",
        plan_date.isoformat(),
        "--time",
        args.time,
        *dr,
    ]
    model = data_root / "models" / tables.QUANTILE_RECORD
    return [
        Step(
            "baseline",
            [str(scripts / "run_baseline.py"), "--split", "milestone1", *dr],
            "run_baseline_milestone1.txt",
        ),
        Step(
            "LightGBM",
            [str(scripts / "train_lgbm.py"), "--split", "milestone1", *dr],
            "train_lgbm_milestone1.txt",
        ),
        Step(
            "quantile models",
            [str(scripts / "train_quantile.py"), "--split", "final", *dr],
            "train_quantile_final.txt",
        ),
        Step("heatmap", [str(scripts / "plot_delay_heatmap.py"), *dr], "plot_delay_heatmap.txt"),
        Step(
            "EDA notebook",
            [
                str(HERE / "notebook_html.py"),
                str(root / "notebooks" / "eda.ipynb"),
                str(data_root),
                str(out / "eda.html"),
            ],
            "eda_notebook.txt",
        ),
        Step("itineraries (schedule)", plan, f"{stem}_schedule.txt"),
        Step(
            "itineraries (median)",
            [*plan, "--cost", "median", "--model", str(model)],
            f"{stem}_median.txt",
        ),
    ]


def check_never_final(steps: list[Step]) -> None:
    """Refuse to run anything that would score held_out_test."""
    for step in steps:
        if "--final" in step.argv:
            raise ValueError(f"step {step.name!r} would run with --final; refused")


def run_step(step: Step, out_dir: Path, root: Path, runner=subprocess.run) -> str:
    """Run one step with this interpreter from the repo root, save its output, and return it.

    Raises RuntimeError (with the output) when the step exits with a non-zero status.
    """
    result = runner(
        [sys.executable, *step.argv],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    text = result.stdout + (result.stderr or "")
    (out_dir / step.output).write_text(text, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"{step.name} failed (exit {result.returncode}):\n{text}")
    return text


def itineraries_json(text: str) -> list:
    """Return the JSON list plan_trip.py prints before its summary."""
    value, _ = json.JSONDecoder().raw_decode(text[text.index("[") :])
    return value


LABEL_FILES = frozenset({"label_cleaning.csv", "label_cleaning.md", "labels_full_report.txt"})


def clear_report(out_dir: Path, keep: frozenset = frozenset()) -> int:
    """Delete the files directly inside the report folder, except those named in keep; return
    how many were deleted."""
    removed = 0
    if out_dir.is_dir():
        for path in out_dir.iterdir():
            if path.is_file() and path.name not in keep:
                path.unlink()
                removed += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    return removed


def main(argv: list[str] | None = None, root: Path | None = None, runner=subprocess.run) -> int:
    """Run every step; return 1 at the first failure."""
    args = parse_args(argv)
    root = root or find_repo_root()
    data_root = args.data_root.resolve()
    out = data_root / REPORT
    plan_date = args.plan_date or next_weekday(datetime.now(ZoneInfo("America/Vancouver")).date())
    steps = script_steps(root, data_root, args, plan_date)
    check_never_final(steps)
    if args.skip_labels and not (out / "label_cleaning.csv").is_file():
        print(f"ERROR --skip-labels needs {out / 'label_cleaning.csv'}", file=sys.stderr)
        return 1
    keep = LABEL_FILES if args.skip_labels else frozenset()
    print(f"report folder {out}: removed {clear_report(out, keep)} old files")

    if args.skip_labels:
        labels = None
        print("== labels: reusing existing labels and their cleaning table")
    else:
        print(f"== labels {args.start}..{args.end}")
        labels = labels_table.build(data_root, args.start, args.end, out, root)
    for step in steps:
        print(f"== {step.name}")
        try:
            text = run_step(step, out, root, runner)
        except RuntimeError as exc:
            print(f"ERROR {exc}", file=sys.stderr)
            return 1
        print(text.rstrip())
        if step.name.startswith("itineraries"):
            json_path = (out / step.output).with_suffix(".json")
            json_path.write_text(json.dumps(itineraries_json(text), indent=2), encoding="utf-8")
    print("== tables and summary")
    summary = tables.write_all(data_root, root, labels)
    print(tables.summary_markdown(summary))
    print(f"done: {len(list(out.iterdir()))} files in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
