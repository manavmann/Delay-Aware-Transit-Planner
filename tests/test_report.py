"""Tests for scripts/report/ (label table, report tables, notebook HTML, build_report)."""

import json
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "report"))

import build_report  # noqa: E402
import label_validation  # noqa: E402
import labels_table  # noqa: E402
import montecarlo_md  # noqa: E402
import notebook_html  # noqa: E402
import tables  # noqa: E402

TZ = ZoneInfo("America/Vancouver")
DAY = date(2026, 11, 18)


# --- labels_table --------------------------------------------------------------------------


def touch_parts(parsed: Path, utc_times: list[datetime], feed="trip_updates") -> None:
    """Create empty part_HHMMSS.parquet files named like the logger's, in UTC-date folders."""
    for t in utc_times:
        folder = parsed / t.date().isoformat() / feed
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"part_{t:%H%M%S}.parquet").write_bytes(b"")


def local(h, m=0) -> datetime:
    """A local time on DAY (hours may exceed 24), as UTC."""
    midnight = datetime(DAY.year, DAY.month, DAY.day, tzinfo=TZ)
    return (midnight + timedelta(hours=h, minutes=m)).astimezone(timezone.utc)


def test_poll_times_read_part_names_across_both_utc_days_within_the_window(tmp_path):
    """Polls from 05:00 to 00:59 local count (spanning two UTC folders); others do not."""
    inside = [local(5), local(16, 30), local(24, 50)]  # 16:30 local is the next UTC day
    outside = [local(4, 55), local(25, 5)]
    touch_parts(tmp_path, inside + outside)
    times = labels_table.poll_times(tmp_path, DAY)
    assert [t.astimezone(timezone.utc) for t in times] == inside
    assert labels_table.poll_times(tmp_path, DAY, "vehicle_positions") == []


def test_longest_gap_counts_the_window_edges():
    """Gaps between polls and to the window's start and end; no polls = the whole 20 h."""
    times = [local(5, 0).astimezone(TZ), local(6, 0).astimezone(TZ), local(24, 59).astimezone(TZ)]
    assert labels_table.longest_gap_min(times, DAY) == pytest.approx(18 * 60 + 59)
    assert labels_table.longest_gap_min([], DAY) == pytest.approx(20 * 60)


def day_frame(**overrides) -> pd.DataFrame:
    """Four normal weekdays plus one weekend day; overrides apply to the first row."""
    rows = []
    for d, wd in (
        ("11-16", "Mon"),
        ("11-17", "Tue"),
        ("11-18", "Wed"),
        ("11-19", "Thu"),
        ("11-21", "Sat"),
    ):
        rows.append(
            {
                "service_date": f"2026-{d}",
                "weekday": wd,
                "final": 60_000 if wd == "Sat" else 80_000,
                "final_pct": 86.0,
                "vp_crosscheck_median_s": 145.0,
                "polls": 480,
                "longest_poll_gap_min": 2.5,
                "longest_vp_gap_min": 2.5,
                "next_utc_folder": True,
            }
        )
    rows[0].update(overrides)
    return pd.DataFrame(rows)


def test_flag_days_quiet_on_normal_days_and_weekends_compared_with_weekends():
    """A weekend day with fewer rows than weekdays is not flagged; normal days have no flags."""
    assert labels_table.flag_days(day_frame()) == [""] * 5


@pytest.mark.parametrize(
    ("override", "text"),
    [
        ({"polls": 427, "longest_poll_gap_min": 135.0}, "427 of 480 polls; trip_updates gap 135"),
        ({"longest_vp_gap_min": 183.0}, "vehicle_positions gap 183 min"),
        ({"next_utc_folder": False}, "next UTC folder missing"),
        ({"final": 50_000}, "final rows 62% of peer median"),
        ({"final_pct": 80.0}, "kept 80.0%"),
        ({"vp_crosscheck_median_s": 400.0}, "cross-check median 400 s"),
    ],
)
def test_flag_days_reasons(override, text):
    """Each unusual condition is named on that day only."""
    flags = labels_table.flag_days(day_frame(**override))
    assert text in flags[0] and flags[1:] == [""] * 4


def test_totals_row_sums_counts_and_pools_the_cross_check():
    """Counts add up, kept % is recomputed, and the cross-check median pools every day."""
    df = day_frame()
    for c in labels_table.COUNT_COLUMNS:
        df[c] = 0
    df["reconstructed"], df["final"], df["polling_gap"] = 100, 80, 5
    df["vp_crosscheck_n"] = 2
    total = labels_table.totals_row(df, [np.array([10.0, 20.0]), np.array([30.0])])
    assert (total["reconstructed"], total["final"], total["polling_gap"]) == (500, 400, 25)
    assert total["final_pct"] == 80.0 and total["vp_crosscheck_median_s"] == 20.0


def test_summary_line_and_markdown():
    """The one-line summary names every rule and the flags; the markdown has a header row."""
    df = day_frame(longest_poll_gap_min=65.0)
    for c in labels_table.COUNT_COLUMNS:
        df[c] = 1_000
    df["flags"] = labels_table.flag_days(df)
    line = labels_table.summary_line(df.iloc[0])
    assert (
        "polling_gap=1,000" in line and "final=    1,000" in line and "<-- trip_updates gap" in line
    )
    md = labels_table.markdown(df, DAY, DAY)
    assert md.startswith("# Label cleaning") and "| service_date | weekday |" in md


# --- tables --------------------------------------------------------------------------------


LGBM_RECORD = {
    "settings": {"best_iteration": 812, "num_boost_round_max": 3000},
    "train_days": ["2026-11-14", "2026-11-23"],
    "scored_days": ["2026-11-24", "2026-11-25"],
    "n_train_rows": 1000,
    "n_scored_rows": 200,
    "scores_s": {
        "always 0 delay": {"mae": 170.0, "median_ae": 110.0},
        "historical average": {"mae": 160.0, "median_ae": 100.0},
        "LightGBM (L1)": {"mae": 128.0, "median_ae": 75.0},
    },
    "feature_importance_gain": {"stop_id": 30.0, "hour_local": 10.0, "is_holiday": 0.0},
}
Q_RECORD = {
    "settings": {
        f"{a:g}": {"best_iteration": i}
        for a, i in zip((0.05, 0.25, 0.5, 0.75, 0.95), (900, 1200, 1500, 700, 120), strict=True)
    },
    "train_days": ["2026-11-14", "2026-11-23"],
    "n_fit_rows": 1000,
    "n_scored_rows": 100,
    "calibration_rule": "calibration_halves",
    "intervals": {
        "90%": {
            "target": 0.9,
            "coverage_before": 0.86,
            "coverage_after": 0.895,
            "width_before_s": 500.0,
            "width_after_s": 520.0,
        },
        "50%": {
            "target": 0.5,
            "coverage_before": 0.47,
            "coverage_after": 0.5,
            "width_before_s": 160.0,
            "width_after_s": 165.0,
        },
    },
    "pinball_loss_s": {"q05": {"before": 14.0, "after": 13.9}},
    "mae_s": {"median quantile model (q50)": 130.0},
}


def test_baseline_table_improvements_are_relative_to_the_historical_average():
    """LightGBM 128 vs 160 is +20%; always-0 170 vs 160 is -6.25%; the baseline itself is 0."""
    t = tables.baseline_table(LGBM_RECORD).set_index("model")
    col = "MAE improvement vs historical average (%)"
    assert t.loc["LightGBM (L1)", col] == pytest.approx(20.0)
    assert t.loc["always 0 delay", col] == pytest.approx(-6.25)
    assert t.loc["historical average", col] == 0.0
    assert t.loc["LightGBM (L1)", "median AE improvement vs historical average (%)"] == 25.0


def test_importance_shares_and_quantile_tables():
    """Shares sum to 100 and are sorted; quantile tables keep every interval and quantile."""
    imp = tables.importance_table(LGBM_RECORD)
    assert imp["feature"].tolist() == ["stop_id", "hour_local", "is_holiday"]
    assert imp["share (%)"].tolist() == [75.0, 25.0, 0.0]
    intervals, pinball, mae = tables.quantile_tables(Q_RECORD)
    assert intervals["interval"].tolist() == ["90%", "50%"]
    assert intervals["coverage after"].tolist() == [0.895, 0.5]
    assert len(pinball) == 1 and mae["MAE (s)"].tolist() == [130.0]
    assert tables.best_iterations(Q_RECORD) == {
        "q05": 900,
        "q25": 1200,
        "q50": 1500,
        "q75": 700,
        "q95": 120,
    }


def test_md_table_formats_floats_and_blanks_nan():
    """Floats use the format, NaN is blank, other values are shown as they are."""
    df = pd.DataFrame({"a": ["x"], "b": [1234.5678], "c": [float("nan")]})
    assert tables.md_table(df).splitlines()[2] == "| x | 1,234.6 |  |"


def test_heatmap_cells_counts_the_real_heatmap_grid(data_root, write_labels):
    """Runs the heatmap code on one labelled milestone1 train weekday: 2 routes in the tiny
    GTFS give 2 non-empty cells of the full route x hour grid."""
    write_labels(data_root, date(2026, 11, 18), {("T1", 1): 60, ("T1", 3): 120, ("T2", 1): 30})
    cells = tables.heatmap_cells(REPO, data_root)
    assert cells["min_obs"] == 30 and cells["cells"] > 0
    assert cells["cells"] - cells["empty"] == 2  # T1 08:00 and T2 00:00 (one hour each)
    assert cells["under_min_obs"] == cells["cells"]


def test_write_all_writes_every_table_and_the_summary(tmp_path, monkeypatch):
    """With model records, labels and the heatmap PNG present, every report file is written."""
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / tables.LGBM_RECORD).write_text(json.dumps(LGBM_RECORD))
    (tmp_path / "models" / tables.QUANTILE_RECORD).write_text(json.dumps(Q_RECORD))
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / tables.HEATMAP_PNG).write_bytes(b"png")
    labels = pd.DataFrame(
        [
            {
                "service_date": "2026-11-13",
                "reconstructed": 10,
                "final": 8,
                "final_pct": 80.0,
                "polling_gap": 1,
                "unresolved": 1,
            },
            {
                "service_date": "TOTAL",
                "reconstructed": 10,
                "final": 8,
                "final_pct": 80.0,
                "polling_gap": 1,
                "unresolved": 1,
            },
        ]
    )
    cells = {"cells": 400, "empty": 3, "under_min_obs": 5, "min_obs": 30}
    monkeypatch.setattr(tables, "heatmap_cells", lambda root, data_root: cells)
    s = tables.write_all(tmp_path, REPO, labels)
    out = tmp_path / "outputs" / "report"
    for name in (
        "baseline_vs_lightgbm.csv",
        "baseline_vs_lightgbm.md",
        "lightgbm_feature_importance.csv",
        "lightgbm_feature_importance.md",
        "quantile_intervals.csv",
        "quantile_pinball.csv",
        "quantile_mae.csv",
        "quantile_calibration.md",
        tables.HEATMAP_PNG,
        "report_summary.json",
        "report_summary.md",
    ):
        assert (out / name).is_file(), name
    assert s["heatmap_empty_cells"] == 3 and s["lightgbm_best_iteration"] == 812
    assert s["lightgbm_mae_improvement_pct"] == pytest.approx(20.0)
    assert "q50 1500" in (out / "quantile_calibration.md").read_text()
    assert "89.5%" in (out / "report_summary.md").read_text()


# --- notebook_html -------------------------------------------------------------------------


def test_md_to_html_headings_lists_and_inline_marks():
    """Headings, a list, inline code/bold/italic, and HTML escaping."""
    html_text = notebook_html.md_to_html("# Title\n\nSome `x<1` **bold** *it*\n\n- one\n- two\n")
    assert "<h1>Title</h1>" in html_text
    assert "<code>x&lt;1</code>" in html_text and "<strong>bold</strong>" in html_text
    assert "<em>it</em>" in html_text and "<ul><li>one</li><li>two</li></ul>" in html_text


def test_execute_captures_output_figures_and_errors_and_leaves_the_notebook(tmp_path, monkeypatch):
    """Cells share a namespace; prints, plt.show() figures and exceptions are captured;
    TRANSIT_DATA_ROOT is set while running and restored after; the .ipynb is unchanged."""
    monkeypatch.delenv("TRANSIT_DATA_ROOT", raising=False)
    cells = [
        {"cell_type": "markdown", "source": ["# Demo"]},
        {
            "cell_type": "code",
            "source": ["import os\nx = 41\nprint(os.environ['TRANSIT_DATA_ROOT'])"],
        },
        {
            "cell_type": "code",
            "source": [
                "import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.show()\nprint(x + 1)"
            ],
        },
        {"cell_type": "code", "source": ["raise SystemExit('stop here')"]},
        {"cell_type": "code", "source": ["print('still runs')"]},
    ]
    nb = tmp_path / "demo.ipynb"
    nb.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    before = nb.read_bytes()
    result = notebook_html.execute(nb, "DATA-ROOT")
    code = [c for c in result if c.kind == "code"]
    assert code[0].stdout == "DATA-ROOT\n"
    assert code[1].stdout == "42\n" and len(code[1].figures) == 1
    assert "stop here" in code[2].error and code[3].stdout == "still runs\n"
    page = notebook_html.render(result, "T", "note")
    assert page.count("data:image/png;base64,") == 1 and page.count('class="err"') == 1
    assert nb.read_bytes() == before and "TRANSIT_DATA_ROOT" not in __import__("os").environ


def test_notebook_html_main_exit_status(tmp_path):
    """main writes the HTML and returns 1 when a cell failed, 0 otherwise."""
    for source, status in (("print(1)", 0), ("1 / 0", 1)):
        nb = tmp_path / "n.ipynb"
        nb.write_text(json.dumps({"cells": [{"cell_type": "code", "source": [source]}]}))
        out = tmp_path / "out" / "n.html"
        assert notebook_html.main([str(nb), str(tmp_path), str(out)]) == status
        assert out.is_file()


# --- build_report --------------------------------------------------------------------------


ARGS = ["--data-root", "DR", "--start", "2026-11-13", "--end", "2026-11-28"]


def steps(extra=()):
    """Return the script steps for ARGS + extra."""
    args = build_report.parse_args([*ARGS, *extra])
    return build_report.script_steps(REPO, Path("/data"), args, date(2026, 11, 30))


def test_steps_never_use_final_and_point_at_existing_scripts():
    """Every step's script exists, every analysis step gets the data root, none has --final."""
    all_steps = steps()
    build_report.check_never_final(all_steps)
    names = [Path(s.argv[0]).name for s in all_steps]
    assert names == [
        "run_baseline.py",
        "train_lgbm.py",
        "train_quantile.py",
        "plot_delay_heatmap.py",
        "notebook_html.py",
        "plan_trip.py",
        "plan_trip.py",
        "plan_trip.py",
        "plan_trip.py",
        "plan_trip.py",
    ]
    assert all(Path(s.argv[0]).is_file() for s in all_steps)
    assert all(
        s.argv[s.argv.index("--data-root") + 1] == str(Path("/data"))
        for s in all_steps
        if "--data-root" in s.argv
    )
    quantile = all_steps[2].argv
    assert quantile[quantile.index("--split") + 1] == "final" and "--final" not in quantile
    median = all_steps[6].argv
    assert median[median.index("--model") + 1].endswith("quantile_final_calibration.json")
    assert "2026-11-30" in median and all_steps[6].output == "sfu_metrotown_0800_median.txt"
    mc_steps = all_steps[7:]
    assert [s.output for s in mc_steps] == [
        "montecarlo_sfu_metrotown.txt",
        "montecarlo_sfu_surrey_central.txt",
        "montecarlo_lougheed_surrey_central.txt",
    ]
    first = mc_steps[0].argv
    assert first[first.index("--deadline") + 1] == "09:00"
    assert first[first.index("--confidence") + 1] == "0.9"
    assert first[first.index("--json-out") + 1].endswith("montecarlo_sfu_metrotown.json")


def test_check_never_final_refuses():
    """A step list containing --final is refused before anything runs."""
    bad = build_report.Step("x", ["train_quantile.py", "--split", "final", "--final"], "x.txt")
    with pytest.raises(ValueError, match="--final"):
        build_report.check_never_final([bad])


def test_parse_args_needs_dates_unless_skipping_labels():
    """--start/--end are required to build labels, and must be in order."""
    with pytest.raises(SystemExit):
        build_report.parse_args(["--data-root", "DR"])
    with pytest.raises(SystemExit):
        build_report.parse_args(
            ["--data-root", "DR", "--start", "2026-11-28", "--end", "2026-11-13"]
        )
    assert build_report.parse_args(["--data-root", "DR", "--skip-labels"]).skip_labels


def fake_runner(fail_on=None):
    """Return a subprocess.run stand-in that records calls and prints an itinerary list."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        name = Path(cmd[1]).name
        out = '[{"legs": []}]\nsummary' if name == "plan_trip.py" else f"ran {name}"
        return subprocess.CompletedProcess(cmd, 1 if name == fail_on else 0, out, "")

    run.calls = calls
    return run


def test_run_step_saves_output_and_raises_on_failure(tmp_path):
    """The step's output is written to its file; a non-zero exit raises with the output."""
    step = build_report.Step("heatmap", ["plot_delay_heatmap.py"], "heatmap.txt")
    assert build_report.run_step(step, tmp_path, REPO, fake_runner()) == "ran plot_delay_heatmap.py"
    assert (tmp_path / "heatmap.txt").read_text() == "ran plot_delay_heatmap.py"
    with pytest.raises(RuntimeError, match="heatmap failed"):
        build_report.run_step(step, tmp_path, REPO, fake_runner(fail_on="plot_delay_heatmap.py"))


def test_itineraries_json_reads_the_list_before_the_summary():
    """The JSON list printed by plan_trip.py is parsed; the text after it is ignored."""
    assert build_report.itineraries_json('[{"a": 1}]\n\n#1 summary [x]') == [{"a": 1}]


def test_clear_report_keeps_named_files_and_subfolders(tmp_path):
    """Only files directly in the folder are removed, except the kept names."""
    (tmp_path / "old.txt").write_text("x")
    (tmp_path / "label_cleaning.csv").write_text("x")
    (tmp_path / "sub").mkdir()
    assert build_report.clear_report(tmp_path, frozenset({"label_cleaning.csv"})) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["label_cleaning.csv", "sub"]


def test_clear_report_refuses_the_evaluation_folder(tmp_path):
    """The evaluation folder, a folder inside it, or one holding it is never cleared."""
    eval_dir = tmp_path / "outputs" / "eval"
    (eval_dir / "practice").mkdir(parents=True)
    for target in (eval_dir, eval_dir / "practice", tmp_path / "outputs"):
        with pytest.raises(ValueError):
            build_report.clear_report(target, protect=eval_dir)
    report = tmp_path / "outputs" / "report"
    report.mkdir()
    assert build_report.clear_report(report, protect=eval_dir) == 0


def test_main_runs_every_step_in_order_and_stops_at_a_failure(tmp_path, monkeypatch, capsys):
    """With labels reused: all seven scripts run in order, itinerary JSON is saved, tables are
    written; a failing step stops the run with exit status 1."""
    out = tmp_path / "outputs" / "report"
    out.mkdir(parents=True)
    (out / "label_cleaning.csv").write_text("kept")
    (out / "stale.txt").write_text("old")
    practice = tmp_path / "outputs" / "eval" / "practice"
    practice.mkdir(parents=True)
    (practice / "eval_practice_summary.md").write_text("evaluation")
    written = []
    monkeypatch.setattr(build_report.tables, "write_all", lambda *a: written.append(a) or {})
    monkeypatch.setattr(build_report.tables, "summary_markdown", lambda s: "summary")
    argv = ["--data-root", str(tmp_path), "--skip-labels", "--plan-date", "2026-11-30"]
    argv += ["--validation-days", ""]  # no labels or feeds in tmp_path
    runner = fake_runner()
    assert build_report.main(argv, root=REPO, runner=runner) == 0
    assert [Path(c[1]).name for c in runner.calls][:3] == [
        "run_baseline.py",
        "train_lgbm.py",
        "train_quantile.py",
    ]
    assert not (out / "stale.txt").exists() and (out / "label_cleaning.csv").read_text() == "kept"
    assert (practice / "eval_practice_summary.md").read_text() == "evaluation"  # never cleared
    assert json.loads((out / "sfu_metrotown_0800_median.json").read_text()) == [{"legs": []}]
    assert written and all("--final" not in c for c in runner.calls)

    failing = fake_runner(fail_on="train_lgbm.py")
    assert build_report.main(argv, root=REPO, runner=failing) == 1
    assert len(failing.calls) == 2 and "LightGBM failed" in capsys.readouterr().err


def test_bracket_stats_shares_and_signed_median():
    """Rows before, inside and after [lower, vp]; rows without a bracket are left out."""
    obs = np.array([100.0, 150.0, 250.0, 300.0, 50.0]) * 1000
    vp = np.array([200.0, 200.0, 200.0, 400.0, np.nan]) * 1000
    low = np.array([120.0, 120.0, 120.0, 100.0, 0.0]) * 1000
    s = label_validation.bracket_stats(obs, vp, low)
    assert s["rows_with_bracket"] == 4
    assert (s["too_early_pct"], s["inside_pct"], s["too_late_pct"]) == (25.0, 50.0, 25.0)
    assert s["signed_label_minus_vp_median_s"] == -75.0  # of -100, -50, +50, -100
    assert s["bracket_width_median_s"] == 80.0
    md = label_validation.markdown(
        [{"day": "d", "rows": 5, **{k: v for k, v in s.items() if k != "rows"}}]
    )
    assert "| d | 5 | 4 | 50.0% | 25.0% | 25.0% | -75 | 80 |" in md


def test_montecarlo_summary_markdown():
    """The summary names the safe departure, ranks itineraries and lists transfer risks."""
    it = {
        "origin": {"stop_name": "A"},
        "destination": {"stop_name": "B"},
        "legs": [
            {
                "mode": "walk",
                "route_short_name": None,
                "scheduled_departure": "2026-11-30T08:00:00-07:00",
                "scheduled_arrival": "2026-11-30T08:02:00-07:00",
            },
            {
                "mode": "ride",
                "route_short_name": "145",
                "scheduled_departure": "2026-11-30T08:08:00-07:00",
                "scheduled_arrival": "2026-11-30T08:29:00-07:00",
            },
            {
                "mode": "ride",
                "route_short_name": "Expo Line",
                "scheduled_departure": "2026-11-30T08:35:00-07:00",
                "scheduled_arrival": "2026-11-30T08:58:00-07:00",
            },
        ],
        "p_on_time": 0.913,
        "arrival_quantiles": {
            "p05": "2026-11-30T08:58:00-07:00",
            "p50": "2026-11-30T08:58:00-07:00",
            "p95": None,
        },
        "p_miss_first_vehicle": 0.0,
        "transfer_risks": [{"from_route": "145", "to_route": "Expo Line", "p_miss": 0.08}],
    }
    record = {
        "query": {
            "from": "1",
            "to": "2",
            "service_date": "2026-11-30",
            "depart_after": "08:00",
            "deadline": "09:00",
            "confidence": 0.9,
            "cost": "schedule",
            "scenarios": 1000,
            "seed": 310,
            "min_transfer_s": 120,
            "static_gtfs": "2026-11-28",
        },
        "itineraries": [it],
        "latest_safe_departure": {
            "departure": "08:05",
            "p_on_time": 0.91,
            "confidence": 0.9,
            "evaluated": {"08:00": 0.913, "08:05": 0.91},
        },
        "runtime_s": {"load_s": 9.0, "plan_and_monte_carlo_s": 0.6, "latest_safe_departure_s": 4},
    }
    md = montecarlo_md.summary_md(record, "Demo")
    assert md.startswith("# Demo") and "**08:05**" in md
    assert "| 1 | 145 > Expo Line | 08:08 | 08:58 | 91.3% | 08:58 / 08:58 / never |" in md
    assert "first 0%, 145>Expo Line 8%" in md
    assert "left out as clutter" not in md
    record["latest_safe_departure"].update(
        first_vehicle={"route": "145", "stop_name": "SFU Bay 1", "scheduled_departure": "08:08"},
        origin_buffer_s=120,
    )
    record["query"].update(max_extra_transfers=2, max_later_min=30)
    record["dropped_itineraries"] = 2
    md = montecarlo_md.summary_md(record, "Demo")
    assert (
        "be at the stop by **08:05** at SFU Bay 1 for the 145 scheduled at 08:08 (120 s buffer)"
        in md
    )
    assert "2 itinerary(ies) left out as clutter (more than 2 transfers" in md
    record["latest_safe_departure"].update(departure=None, p_on_time=0.4)
    assert "**none**" in montecarlo_md.summary_md(record, "Demo")
