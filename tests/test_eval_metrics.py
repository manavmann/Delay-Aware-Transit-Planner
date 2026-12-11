"""Tests for the evaluation metrics (src/transit/eval/metrics.py) and scripts/evaluate.py."""

import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transit.eval import metrics

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate", REPO / "scripts" / "evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evaluate
spec.loader.exec_module(evaluate)


def test_calibration_bins_by_hand():
    """Bins are [lo, hi) except the last, which includes 1.0; empty bins have NaN rates."""
    p = [0.1, 0.49, 0.5, 0.69, 0.95, 0.97, 1.0]
    on_time = [False, True, True, False, True, True, False]
    t = metrics.calibration_bins(p, on_time)
    assert t["bin"].tolist() == ["0.00-0.50", "0.50-0.70", "0.70-0.90", "0.90-0.97", "0.97-1.00"]
    assert t["n"].tolist() == [2, 2, 0, 1, 2]
    assert t["mean_predicted"].tolist()[:2] == pytest.approx([0.295, 0.595])
    assert np.isnan(t["mean_predicted"][2]) and np.isnan(t["observed_on_time"][2])
    assert t["observed_on_time"].tolist()[3:] == [1.0, 0.5]
    assert t["gap"][4] == pytest.approx(0.5 - 0.985)
    assert metrics.brier_score([1.0, 0.0, 0.5], [True, True, False]) == pytest.approx(
        (0 + 1 + 0.25) / 3
    )


def rows_frame():
    """Three requests for two planners; request 2 is unreplayable for planner b."""
    base = {"found": True, "missed_first": False}
    rows = [
        # planner a: on time (+5 min), late (-2 min, one missed transfer), never arrived
        dict(base, request_id=0, planner="a", replayable=True, on_time=True, arrival_s=100.0,
             slack_s=300.0, travel_s=1200.0, missed_transfers=0, never_arrived=False),
        dict(base, request_id=1, planner="a", replayable=True, on_time=False, arrival_s=200.0,
             slack_s=-120.0, travel_s=1800.0, missed_transfers=1, never_arrived=False),
        dict(base, request_id=2, planner="a", replayable=True, on_time=False,
             arrival_s=np.inf, slack_s=np.nan, travel_s=np.nan, missed_transfers=0,
             never_arrived=True, missed_first=True),
        dict(base, request_id=0, planner="b", replayable=True, on_time=True, arrival_s=90.0,
             slack_s=600.0, travel_s=600.0, missed_transfers=0, never_arrived=False),
        dict(base, request_id=1, planner="b", replayable=True, on_time=True, arrival_s=95.0,
             slack_s=60.0, travel_s=900.0, missed_transfers=0, never_arrived=False),
        dict(base, request_id=2, planner="b", replayable=False, on_time=False,
             arrival_s=np.nan, slack_s=np.nan, travel_s=np.nan, missed_transfers=0,
             never_arrived=False),
    ]  # fmt: skip
    return pd.DataFrame(rows)


def test_planner_metrics_by_hand():
    """On-time rate over replayable requests (never arriving = late); slack and travel time
    over requests that arrived; unreplayable share over all."""
    rows = rows_frame()
    a = metrics.planner_metrics(rows[rows["planner"] == "a"])
    assert a["on_time_rate"] == pytest.approx(1 / 3) and a["pct_unreplayable"] == 0
    assert a["missed_transfers_per_trip"] == pytest.approx(1 / 3)
    assert a["missed_first_rate"] == pytest.approx(1 / 3)
    assert a["mean_slack_min"] == pytest.approx(1.5) and a["median_slack_min"] == pytest.approx(1.5)
    assert a["median_travel_min"] == pytest.approx(25) and a["n_never_arrived"] == 1
    b = metrics.planner_metrics(rows[rows["planner"] == "b"])
    assert b["pct_unreplayable"] == pytest.approx(100 / 3) and b["on_time_rate"] == 1.0


def test_compare_reports_own_and_common_subsets():
    """The common subset keeps only requests every planner could replay (0 and 1)."""
    rows = rows_frame()
    assert metrics.common_requests(rows) == {0, 1}
    table = metrics.compare(rows, ("a", "b"))
    common_a = table[(table["subset"] == "common subset") & (table["planner"] == "a")].iloc[0]
    assert common_a["n_requests"] == 2 and common_a["on_time_rate"] == 0.5
    assert len(table) == 4


def test_calibration_plot_is_written(tmp_path):
    """The reliability diagram is saved as a PNG."""
    t = metrics.calibration_bins([0.3, 0.6, 0.8, 0.95, 0.99], [0, 1, 1, 1, 1])
    path = metrics.plot_calibration(t, tmp_path / "cal.png", "test")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- scripts/evaluate.py: held_out_test needs --final ------------------------------------------


def touch_labels(root: Path, *days: str) -> None:
    """Create empty labels files for the given dates (only their names are listed)."""
    folder = root / "labels"
    folder.mkdir(parents=True, exist_ok=True)
    for day in days:
        (folder / f"{day}.parquet").write_bytes(b"")


ALL_DAYS = ["2026-11-14", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-28"]


@pytest.fixture
def captured(tmp_path, monkeypatch):
    """Stub the evaluation itself; record the days it would run on."""
    touch_labels(tmp_path, *ALL_DAYS)
    seen = {}

    def run(args, split_days, days, root, data_root):
        seen["days"], seen["held_out"] = days, split_days.held_out
        return 0

    monkeypatch.setattr(evaluate, "run", run)
    return seen


def test_split_final_runs_on_the_calibration_window_and_never_held_out(tmp_path, captured, capsys):
    """Without --final: the calibration weekdays, no banner."""
    assert evaluate.main(["--split", "final", "--data-root", str(tmp_path)], root=REPO) == 0
    assert captured == {"days": [date(2026, 11, 24), date(2026, 11, 25)], "held_out": False}
    out, err = capsys.readouterr()
    assert "WARNING" not in out + err


def test_held_out_days_need_final_and_print_the_banner(tmp_path, captured, capsys):
    """--split final --final: held_out_test weekdays (Saturday 11-28 left out), with the same
    warning banner as the other scripts on stdout and stderr."""
    argv = ["--split", "final", "--final", "--data-root", str(tmp_path)]
    assert evaluate.main(argv, root=REPO) == 0
    assert captured == {"days": [date(2026, 11, 26), date(2026, 11, 27)], "held_out": True}
    out, err = capsys.readouterr()
    assert "WARNING: --final scores on held_out_test" in out
    assert "WARNING: --final scores on held_out_test" in err


def test_outputs_go_to_the_eval_folder_outside_the_report_folder(tmp_path):
    """Practice runs write to outputs/eval/practice, --final runs to outputs/eval/heldout; never
    to outputs/report (which build_report.py clears)."""
    assert evaluate.output_dir(tmp_path, False) == tmp_path / "outputs" / "eval" / "practice"
    assert evaluate.output_dir(tmp_path, True) == tmp_path / "outputs" / "eval" / "heldout"
    assert "report" not in evaluate.output_dir(tmp_path, False).parts


def test_final_flag_only_with_split_final_and_options_are_checked():
    """--final with another split, or a zero count, is a usage error."""
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--split", "milestone1", "--final"])
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--split", "final", "--workers", "0"])
    args = evaluate.parse_args(["--split", "final"])
    assert (args.n_requests, args.seed, args.scenarios, args.workers) == (500, 310, 500, 1)
    assert not args.final and args.impute_last_stop  # default since the proximity gate failed
    strict = evaluate.parse_args(["--split", "final", "--no-impute-last-stop"])
    assert not strict.impute_last_stop
