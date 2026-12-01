"""Train the delay quantile models, calibrate them with conformal prediction, and score them.

Run from the repo root: python scripts/train_quantile.py --split smoke|milestone1|final
    [--final] [--data-root PATH]

Split handling is the same as scripts/train_lgbm.py (held_out_test needs --final, which prints a
warning). Rows used for each step:

  split                fit quantile models on       calibrate on                 score on
  smoke, milestone1    train minus its last 20%     last 20% of train by time    test
  final                train                        calibration window, first    calibration window,
                                                    half by time                 second half by time
  final --final        train                        calibration window           held_out_test

Test and held_out_test rows are never used for calibration. The delay tails beyond the calibrated
q05 and q95 (how far real delays went past them; transit.models.tails) are fitted on the whole
calibration window for split final (both halves; they do not change any quantile, so the scored
half's numbers are unaffected) and on the calibration rows otherwise, and saved in the JSON for
the Monte Carlo. Prints coverage and mean width of
the 50% and 90% intervals before and after calibration, the pinball loss of each quantile, and
the median model's MAE next to the historical-average baseline and the point LightGBM (all three
fitted on the same rows). Saves the models and a JSON of settings and scores under
<data root>/models/.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from transit.eval.splits import (
    SplitDays,
    SplitError,
    add_split_arguments,
    available,
    check_split_arguments,
    describe_days,
    labelled_days,
    load_splits,
    resolve_split,
    select_split_days,
    warn_held_out,
)
from transit.features.build import TARGET, ensure_features, read_features
from transit.logger.poll import find_repo_root
from transit.models import conformal, lgbm
from transit.models.baseline import HistoricalAverage, mae
from transit.models.quantile import QUANTILE_COLUMNS, QUANTILES, pinball_loss

TRAIN_TAIL = "train_tail"
CALIBRATION_HALVES = "calibration_halves"
CALIBRATION_WINDOW = "calibration_window"


@dataclass
class CalibrationPlan:
    """Which days are read for calibration, and how calibration rows are chosen."""

    rule: str
    calibration_days: list[date]  # days read only for calibration (CALIBRATION_WINDOW)
    calibration_missing: int = 0


def plan_calibration(days: SplitDays, splits: dict, labels_dir: Path) -> CalibrationPlan:
    """Return the calibration plan for a split; raises SplitError if a needed window is empty."""
    if days.split != "final":
        return CalibrationPlan(TRAIN_TAIL, [])
    if not days.held_out:
        return CalibrationPlan(CALIBRATION_HALVES, [])
    window = resolve_split(splits, "final", labels_dir)["calibration"]
    kept, missing = available(window, set(labelled_days(labels_dir)))
    if not kept:
        raise SplitError(f"split final: no labelled days in calibration ({labels_dir})")
    return CalibrationPlan(CALIBRATION_WINDOW, kept, missing)


def choose_rows(
    plan: CalibrationPlan,
    train: pd.DataFrame,
    scored: pd.DataFrame,
    calibration_window: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Return (fit rows, calibration rows, score rows, description of the calibration rows)."""
    if plan.rule == TRAIN_TAIL:
        fit_rows, cal_rows = conformal.split_last_fraction(train, conformal.CALIBRATION_FRACTION)
        desc = f"last {conformal.CALIBRATION_FRACTION:.0%} of train by scheduled time"
        return fit_rows, cal_rows, scored, desc
    if plan.rule == CALIBRATION_HALVES:
        cal_rows, score_rows = conformal.split_last_fraction(scored, 0.5)
        desc = "first half of the calibration window by scheduled time (second half is scored)"
        return train, cal_rows, score_rows, desc
    desc = f"calibration window {describe_days(plan.calibration_days, plan.calibration_missing)}"
    return train, calibration_window, scored, desc


def tail_rows(
    plan: CalibrationPlan,
    cal_rows: pd.DataFrame,
    score_rows: pd.DataFrame,
    calibration_window: pd.DataFrame | None,
) -> pd.DataFrame:
    """Return the rows the delay tails are fitted on: the whole calibration window for split
    final (read for --final; the scored part of the split without it), else the calibration
    rows. Never test or held-out rows."""
    if plan.rule == CALIBRATION_WINDOW:
        return calibration_window
    if plan.rule == CALIBRATION_HALVES:
        return pd.concat([cal_rows, score_rows])
    return cal_rows


def format_tails(model) -> str:
    """Return the printed lines about the fitted delay tails."""
    t = model.tails.summary()
    lines = [f"  delay tails fitted on {t['n_rows']:,} calibration rows"]
    for side, name in (("upper", "above q95"), ("lower", "below q05")):
        r = t[side]
        reach = (
            f"; exceedance p50 {r['p50']:.0f} s, p90 {r['p90']:.0f} s, p99 {r['p99']:.0f} s"
            if r["n"]
            else "; none, linear extrapolation is used"
        )
        lines.append(f"    {name}: {r['n']:,} rows ({r['share']:.1%}){reach}")
    return "\n".join(lines)


def interval_rows(y: np.ndarray, raw: np.ndarray, cal: np.ndarray) -> dict:
    """Return {interval: target, coverage and mean width before/after calibration}."""
    out = {}
    for name, (target, lo, hi) in conformal.INTERVALS.items():
        cov_b, width_b = conformal.interval_stats(y, raw[:, lo], raw[:, hi])
        cov_a, width_a = conformal.interval_stats(y, cal[:, lo], cal[:, hi])
        out[name] = {
            "target": target,
            "coverage_before": cov_b,
            "coverage_after": cov_a,
            "width_before_s": width_b,
            "width_after_s": width_a,
        }
    return out


def pinball_rows(y: np.ndarray, raw: np.ndarray, cal: np.ndarray) -> dict:
    """Return {qNN: pinball loss before and after calibration}."""
    return {
        column: {
            "before": pinball_loss(y, raw[:, i], alpha),
            "after": pinball_loss(y, cal[:, i], alpha),
        }
        for i, (alpha, column) in enumerate(zip(QUANTILES, QUANTILE_COLUMNS, strict=True))
    }


def mae_rows(fit_rows: pd.DataFrame, score_rows: pd.DataFrame, cal: np.ndarray) -> dict:
    """Return MAE of the median quantile model, the baseline and the point LightGBM."""
    y = score_rows[TARGET].to_numpy(np.float64)
    baseline, _ = HistoricalAverage().fit(fit_rows).predict(score_rows)
    point = lgbm.fit(fit_rows).predict(score_rows)
    return {
        "median quantile model (q50)": mae(y, cal[:, QUANTILES.index(0.5)]),
        "historical average": mae(y, baseline),
        "LightGBM point (L1)": mae(y, point),
    }


def format_results(days, n_fit, n_score, model, desc, intervals, pinball, maes) -> str:
    """Return the printed report."""
    lines = days.header_lines(n_fit, n_score)
    a = model.adjustments
    iterations = ", ".join(
        f"{column} {model.models.models[alpha].best_iteration}"
        + ("*" if model.models.models[alpha].hit_cap else "")
        + (
            f" (learning rate {lr:g}, retried after hitting the cap)"
            if (lr := model.models.models[alpha].params.get("learning_rate"))
            != lgbm.PARAMS["learning_rate"]
            else ""
        )
        for alpha, column in zip(QUANTILES, QUANTILE_COLUMNS, strict=True)
    )
    capped = any(m.hit_cap for m in model.models.models.values())
    lines += [
        f"  best iteration (of at most {lgbm.NUM_BOOST_ROUND}): {iterations}"
        + ("  (* CAP REACHED: early stopping did not trigger)" if capped else ""),
        f"  calibrate on {desc}: {model.n_calibration:,} rows",
        f"  conformal adjustment: 90% interval {a['90%']:+.1f} s, 50% interval {a['50%']:+.1f} s"
        " (added to each end)",
        "",
        f"  {'interval':<10}{'target':>8}{'coverage before':>17}{'after':>8}"
        f"{'width before (s)':>18}{'after':>9}",
    ]
    for name, r in intervals.items():
        lines.append(
            f"  {name:<10}{r['target']:>8.0%}{r['coverage_before']:>17.1%}"
            f"{r['coverage_after']:>8.1%}{r['width_before_s']:>18.1f}{r['width_after_s']:>9.1f}"
        )
    lines += ["", f"  {'quantile':<10}{'pinball before (s)':>20}{'after (s)':>11}"]
    for column, r in pinball.items():
        lines.append(f"  {column:<10}{r['before']:>20.2f}{r['after']:>11.2f}")
    lines += ["", f"  {'MAE on scored rows (same fit rows)':<36}{'seconds':>9}"]
    for name, value in maes.items():
        lines.append(f"  {name:<36}{value:>9.1f}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --split, --final and --data-root; --final is only allowed with --split final."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_split_arguments(parser)
    args = parser.parse_args(argv)
    check_split_arguments(parser, args)
    return args


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Fit, calibrate, score and save for one split; return 1 if the data is not usable."""
    args = parse_args(argv)
    root = root or find_repo_root()
    data_root = args.data_root or root / "data"
    labels_dir = data_root / "labels"
    splits_path = root / "configs" / "splits.yaml"
    if args.final:
        warn_held_out()
    try:
        days = select_split_days(splits_path, labels_dir, args.split, args.final)
        plan = plan_calibration(days, load_splits(splits_path), labels_dir)
        ensure_features(days.train_days + plan.calibration_days + days.test_days, data_root)
    except (SplitError, FileNotFoundError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    features_dir = data_root / "features"
    train = read_features(features_dir, days.train_days)
    scored = read_features(features_dir, days.test_days)
    window = read_features(features_dir, plan.calibration_days) if plan.calibration_days else None
    try:
        fit_rows, cal_rows, score_rows, desc = choose_rows(plan, train, scored, window)
        model = conformal.fit_conformal(fit_rows, cal_rows, desc)
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1

    y = score_rows[TARGET].to_numpy(np.float64)
    raw = model.predict_raw(score_rows)
    cal = model.adjust(raw)
    intervals, pinball = interval_rows(y, raw, cal), pinball_rows(y, raw, cal)
    maes = mae_rows(fit_rows, score_rows, cal)
    model.fit_tails(tail_rows(plan, cal_rows, score_rows, window))
    print(
        format_results(days, len(fit_rows), len(score_rows), model, desc, intervals, pinball, maes)
    )
    print(format_tails(model))

    stem = f"quantile_{args.split}_{days.score_part}"
    json_path = model.save(
        data_root / "models",
        stem,
        {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "split": args.split,
            "pipeline_test_only": days.pipeline_test,
            "fit_part": days.fit_part,
            "scored_part": days.score_part,
            "calibration_rule": plan.rule,
            "train_days": [d.isoformat() for d in days.train_days],
            "calibration_window_days": [d.isoformat() for d in plan.calibration_days],
            "scored_days": [d.isoformat() for d in days.test_days],
            "n_fit_rows": len(fit_rows),
            "n_scored_rows": len(score_rows),
            "intervals": intervals,
            "pinball_loss_s": pinball,
            "mae_s": maes,
        },
    )
    print(f"\n  saved {json_path} (+ {len(QUANTILES)} model files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
