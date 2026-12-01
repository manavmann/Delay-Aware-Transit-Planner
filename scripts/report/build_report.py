"""Regenerate every file in <data-root>/outputs/report/ from the logged data.

Run from the repo root:
    python scripts/report/build_report.py --data-root DIR --start 2026-11-13 --end 2026-11-28

Steps, in order (each script's console output is saved next to its results):
  1. build labels for --start..--end and write the label cleaning table; check the labels of
     --validation-days against vehicle positions (label_validation.md)
  2. scripts/run_baseline.py --split milestone1
  3. scripts/train_lgbm.py --split milestone1
  4. scripts/train_quantile.py --split final   (calibration window only; never --final)
  5. scripts/plot_delay_heatmap.py             (milestone1 train window)
  6. notebooks/eda.ipynb executed to eda.html  (milestone1 train window)
  7. scripts/plan_trip.py --from/--to/--time on --plan-date, schedule and median mode
     (median mode uses the quantile model from step 4)
  8. scripts/plan_trip.py --deadline for each Monte Carlo query (MC_QUERIES): itineraries ranked
     by P(on time), arrival range, transfer risks and the latest safe departure at --confidence,
     saved as montecarlo_<name>.json / .md / .txt
  9. tables (baseline vs LightGBM, feature importance, quantile coverage/pinball), the heatmap
     PNG and report_summary.md / .json

--skip-labels reuses the labels already in DIR/labels (and their cleaning table). The other files
directly in the report folder are deleted first, so it only holds this run's results. The
evaluation outputs in DIR/outputs/eval/ (scripts/evaluate.py) are never touched: clear_report
refuses any folder that is, or holds, that folder. No network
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

import label_validation  # noqa: E402
import labels_table  # noqa: E402
import montecarlo_md  # noqa: E402
import tables  # noqa: E402

from transit.logger.poll import find_repo_root  # noqa: E402
from transit.planner.graph import next_weekday  # noqa: E402

REPORT = Path("outputs") / "report"
EVAL = Path("outputs") / "eval"  # scripts/evaluate.py results; never cleared
VALIDATION_DAYS = "2026-11-18,2026-11-20,2026-11-22"  # Wed, Fri, Sun of the milestone1 train window
# (name, title, from stop_code, to stop_code, depart after, deadline)
MC_QUERIES = (
    ("sfu_metrotown", "SFU Exchange to Metrotown", "51861", "52692", "08:00", "09:00"),
    ("sfu_surrey_central", "SFU Exchange to Surrey Central", "51861", "61035", "08:00", "09:15"),
    (
        "lougheed_surrey_central",
        "Lougheed to Surrey Central",
        "58430",  # Lougheed Station @ Bay 6 (whole station: the bays the planner's routes use)
        "61035",
        "08:00",
        "08:45",
    ),
)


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
    parser.add_argument(
        "--validation-days",
        default=VALIDATION_DAYS,
        help="comma-separated train days checked against vehicle positions",
    )
    parser.add_argument("--confidence", default="0.9", help="latest safe departure confidence")
    args = parser.parse_args(argv)
    args.validation_days = [date.fromisoformat(d) for d in args.validation_days.split(",") if d]
    if not args.skip_labels and (args.start is None or args.end is None):
        parser.error("--start and --end are required unless --skip-labels is given")
    if args.start and args.end and args.end < args.start:
        parser.error("--end is before --start")
    return args


def script_steps(root: Path, data_root: Path, args: argparse.Namespace, plan_date: date):
    """Return the script runs of steps 2-8 in order."""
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
        *(
            Step(
                f"Monte Carlo {name}",
                [
                    str(scripts / "plan_trip.py"),
                    "--from",
                    origin,
                    "--to",
                    destination,
                    "--date",
                    plan_date.isoformat(),
                    "--time",
                    depart,
                    "--deadline",
                    deadline,
                    "--confidence",
                    str(args.confidence),
                    "--model",
                    str(model),
                    "--json-out",
                    str(out / f"montecarlo_{name}.json"),
                    *dr,
                ],
                f"montecarlo_{name}.txt",
            )
            for name, _, origin, destination, depart, deadline in MC_QUERIES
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


def clear_report(out_dir: Path, keep: frozenset = frozenset(), protect: Path | None = None) -> int:
    """Delete the files directly inside the report folder, except those named in keep; return
    how many were deleted. Raises ValueError if out_dir is protect, or lies inside or around it
    (the evaluation folder is never cleared)."""
    if protect is not None:
        out, guard = Path(out_dir).resolve(), Path(protect).resolve()
        if out == guard or guard in out.parents or out in guard.parents:
            raise ValueError(f"refusing to clear {out_dir}: it overlaps {protect}")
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
    removed = clear_report(out, keep, protect=data_root / EVAL)
    print(f"report folder {out}: removed {removed} old files")

    if args.skip_labels:
        labels = None
        print("== labels: reusing existing labels and their cleaning table")
    else:
        print(f"== labels {args.start}..{args.end}")
        labels = labels_table.build(data_root, args.start, args.end, out, root)
    if args.validation_days:
        print(f"== label validation {', '.join(map(str, args.validation_days))}")
        label_validation.write(data_root, args.validation_days, out, root)
        print((out / "label_validation.md").read_text(encoding="utf-8").rstrip())
    titles = {name: title for name, title, *_ in MC_QUERIES}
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
        if step.name.startswith("Monte Carlo"):
            name = step.output.removeprefix("montecarlo_").removesuffix(".txt")
            record_path = out / f"montecarlo_{name}.json"
            if record_path.is_file():  # written by plan_trip.py --json-out
                record = json.loads(record_path.read_text(encoding="utf-8"))
                md = montecarlo_md.summary_md(record, titles[name])
                (out / f"montecarlo_{name}.md").write_text(md, encoding="utf-8")
    print("== tables and summary")
    summary = tables.write_all(data_root, root, labels)
    print(tables.summary_markdown(summary))
    print(f"done: {len(list(out.iterdir()))} files in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
