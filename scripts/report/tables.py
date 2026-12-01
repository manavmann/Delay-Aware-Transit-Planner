"""Write the report tables (CSV + markdown) from the models' saved JSON records, plus a one-page
summary of the headline numbers. Run through scripts/report/build_report.py.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

LGBM_RECORD = "lgbm_milestone1_test.json"
QUANTILE_RECORD = "quantile_final_calibration.json"
HEATMAP_PNG = "figure1_delay_heatmap.png"
BASE, LGBM, ZERO = "historical average", "LightGBM (L1)", "always 0 delay"


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.1f}") -> str:
    """Return a GitHub markdown table for a small frame (floats formatted with floatfmt)."""
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def improvement(base: float, new: float) -> float:
    """Return the % reduction from base to new (positive = new is better; NaN if base is 0)."""
    return 100 * (base - new) / base if base else float("nan")


def baseline_table(record: dict) -> pd.DataFrame:
    """Return MAE / median AE of always-0, historical average and LightGBM, with the %
    improvement of each over the historical average."""
    scores = record["scores_s"]
    base = scores[BASE]
    rows = []
    for name in (ZERO, BASE, LGBM):
        s = scores[name]
        rows.append(
            {
                "model": name,
                "MAE (s)": s["mae"],
                "median abs error (s)": s["median_ae"],
                "MAE improvement vs historical average (%)": improvement(base["mae"], s["mae"]),
                "median AE improvement vs historical average (%)": improvement(
                    base["median_ae"], s["median_ae"]
                ),
            }
        )
    return pd.DataFrame(rows)


def importance_table(record: dict) -> pd.DataFrame:
    """Return feature gains, largest first, with each feature's share of the total."""
    gains = pd.Series(record["feature_importance_gain"], name="gain").sort_values(ascending=False)
    df = gains.rename_axis("feature").reset_index()
    total = df["gain"].sum()
    df["share (%)"] = 100 * df["gain"] / total if total else 0.0
    return df


def quantile_tables(record: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (intervals, pinball, MAE) tables from a quantile model record."""
    intervals = pd.DataFrame(
        [
            {
                "interval": name,
                "target coverage": float(v["target"]),
                "coverage before": float(v["coverage_before"]),
                "coverage after": float(v["coverage_after"]),
                "mean width before (s)": v["width_before_s"],
                "mean width after (s)": v["width_after_s"],
            }
            for name, v in record["intervals"].items()
        ]
    )
    pinball = pd.DataFrame(
        [
            {"quantile": k, "pinball before (s)": v["before"], "pinball after (s)": v["after"]}
            for k, v in record["pinball_loss_s"].items()
        ]
    )
    mae = pd.DataFrame([{"model": k, "MAE (s)": v} for k, v in record["mae_s"].items()])
    return intervals, pinball, mae


def best_iterations(record: dict) -> dict[str, int]:
    """Return {qNN: best iteration} from a quantile model record's per-quantile settings."""
    out = {}
    for alpha, s in record["settings"].items():
        out[f"q{round(float(alpha) * 100):02d}"] = s["best_iteration"]
    return out


def heatmap_cells(root: Path, data_root: Path) -> dict[str, int]:
    """Count the default (milestone1 train window) heatmap cells: all, empty, and under MIN_OBS."""
    spec = importlib.util.spec_from_file_location(
        "plot_delay_heatmap", root / "scripts" / "plot_delay_heatmap.py"
    )
    hm = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = hm  # its dataclasses look their module up in sys.modules
    spec.loader.exec_module(hm)
    days, _ = hm.plot_window(
        root / "configs" / "splits.yaml", data_root / "labels", "milestone1", False, None, None
    )
    labels = hm.add_route_names(hm.load_labels(data_root / "labels", days), data_root / "static")
    counts = hm.heatmap_cells(labels).counts.to_numpy()
    return {
        "cells": int(counts.size),
        "empty": int((counts == 0).sum()),
        "under_min_obs": int((counts < hm.MIN_OBS).sum()),
        "min_obs": hm.MIN_OBS,
    }


def summary(labels: pd.DataFrame, lg: dict, q: dict, cells: dict) -> dict:
    """Return the headline numbers of the report."""
    total = labels[labels["service_date"] == "TOTAL"].iloc[0]
    scores = lg["scores_s"]
    iv = q["intervals"]
    return {
        "label_days": f"{labels['service_date'].iloc[0]}..{labels['service_date'].iloc[-2]}",
        "rows_reconstructed": int(total["reconstructed"]),
        "rows_kept": int(total["final"]),
        "rows_kept_pct": float(total["final_pct"]),
        "polling_gap_removed": int(total["polling_gap"]),
        "unresolved_removed": int(total["unresolved"]),
        "heatmap_cells": cells["cells"],
        "heatmap_empty_cells": cells["empty"],
        "heatmap_cells_under_min_obs": cells["under_min_obs"],
        "baseline_mae_s": scores[BASE]["mae"],
        "lightgbm_mae_s": scores[LGBM]["mae"],
        "lightgbm_mae_improvement_pct": improvement(scores[BASE]["mae"], scores[LGBM]["mae"]),
        "lightgbm_best_iteration": lg["settings"]["best_iteration"],
        "lightgbm_round_cap": lg["settings"]["num_boost_round_max"],
        "quantile_best_iterations": best_iterations(q),
        "coverage_90_after": float(iv["90%"]["coverage_after"]),
        "coverage_50_after": float(iv["50%"]["coverage_after"]),
    }


def summary_markdown(s: dict) -> str:
    """Return the summary as a short markdown document."""
    rows = [
        ("label days", s["label_days"]),
        ("rows kept", f"{s['rows_kept']:,} of {s['rows_reconstructed']:,} ({s['rows_kept_pct']}%)"),
        ("polling_gap removals", f"{s['polling_gap_removed']:,}"),
        ("unresolved removals", f"{s['unresolved_removed']:,}"),
        (
            "heatmap empty cells",
            f"{s['heatmap_empty_cells']} of {s['heatmap_cells']} "
            f"({s['heatmap_cells_under_min_obs']} under n=30)",
        ),
        ("baseline MAE (milestone1 test)", f"{s['baseline_mae_s']:.1f} s"),
        (
            "LightGBM MAE (milestone1 test)",
            f"{s['lightgbm_mae_s']:.1f} s ({s['lightgbm_mae_improvement_pct']:+.1f}% vs baseline)",
        ),
        (
            "LightGBM best iteration",
            f"{s['lightgbm_best_iteration']} (cap {s['lightgbm_round_cap']})",
        ),
        (
            "quantile best iterations",
            ", ".join(f"{k} {v}" for k, v in s["quantile_best_iterations"].items()),
        ),
        ("90% interval coverage (after calibration)", f"{100 * s['coverage_90_after']:.1f}%"),
        ("50% interval coverage (after calibration)", f"{100 * s['coverage_50_after']:.1f}%"),
    ]
    body = "\n".join(f"| {k} | {v} |" for k, v in rows)
    return f"# Report summary\n\n| | |\n|---|---|\n{body}\n"


def write_all(data_root: Path, root: Path, labels: pd.DataFrame | None = None) -> dict:
    """Write every table and the summary into data_root/outputs/report; return the summary."""
    models, out = data_root / "models", data_root / "outputs" / "report"
    out.mkdir(parents=True, exist_ok=True)
    lg = json.loads((models / LGBM_RECORD).read_text(encoding="utf-8"))
    q = json.loads((models / QUANTILE_RECORD).read_text(encoding="utf-8"))
    if labels is None:
        labels = pd.read_csv(out / "label_cleaning.csv")

    base = baseline_table(lg)
    note = (
        f"Split milestone1: fit on train {lg['train_days'][0]}..{lg['train_days'][-1]} "
        f"({lg['n_train_rows']:,} rows), scored on test {', '.join(lg['scored_days'])} "
        f"({lg['n_scored_rows']:,} rows). Error = |predicted - observed delay| in seconds. "
        "Improvement = % reduction in error versus the historical-average baseline "
        f"(negative = worse). LightGBM best iteration {lg['settings']['best_iteration']} of at "
        f"most {lg['settings']['num_boost_round_max']}. From models/{LGBM_RECORD}."
    )
    base.to_csv(out / "baseline_vs_lightgbm.csv", index=False)
    (out / "baseline_vs_lightgbm.md").write_text(
        f"# Baseline vs LightGBM (milestone1 test)\n\n{note}\n\n{md_table(base)}\n",
        encoding="utf-8",
    )

    imp = importance_table(lg)
    imp.to_csv(out / "lightgbm_feature_importance.csv", index=False)
    (out / "lightgbm_feature_importance.md").write_text(
        "# LightGBM feature importance (gain)\n\nTotal split gain per feature for the "
        f"milestone1 model, and its share of the total.\n\n{md_table(imp)}\n",
        encoding="utf-8",
    )

    intervals, pinball, mae = quantile_tables(q)
    intervals.to_csv(out / "quantile_intervals.csv", index=False)
    pinball.to_csv(out / "quantile_pinball.csv", index=False)
    mae.to_csv(out / "quantile_mae.csv", index=False)
    shown = intervals.copy()
    for c in ("target coverage", "coverage before", "coverage after"):
        shown[c] = shown[c].map(lambda v: f"{100 * v:.1f}%")
    iterations = ", ".join(f"{k} {v}" for k, v in best_iterations(q).items())
    note = (
        f"Split final (held_out_test not read): fit on train {q['train_days'][0]}.."
        f"{q['train_days'][-1]} ({q['n_fit_rows']:,} rows); calibration rule "
        f"`{q['calibration_rule']}`: the conformal adjustment is fitted on the first half of the "
        f"calibration window (by scheduled time) and scored on the second half "
        f"({q['n_scored_rows']:,} rows). Best iterations: {iterations}. From models/"
        f"{QUANTILE_RECORD}."
    )
    (out / "quantile_calibration.md").write_text(
        "# Quantile model: interval coverage, width and pinball loss\n\n"
        f"{note}\n\n## Intervals\n\n{md_table(shown)}\n\n## Pinball loss\n\n"
        f"{md_table(pinball, '{:,.2f}')}\n\n## MAE on the scored rows\n\n{md_table(mae)}\n",
        encoding="utf-8",
    )

    png = data_root / "outputs" / HEATMAP_PNG
    shutil.copy2(png, out / HEATMAP_PNG)

    s = summary(labels, lg, q, heatmap_cells(root, data_root))
    (out / "report_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    (out / "report_summary.md").write_text(summary_markdown(s), encoding="utf-8")
    return s
