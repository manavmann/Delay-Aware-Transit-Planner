"""Train the LightGBM point model on a split and compare it with the baselines on the scored part.

Run from the repo root: python scripts/train_lgbm.py --split smoke|milestone1|final
    [--final] [--data-root PATH]

Split handling is the same as scripts/run_baseline.py: fit on train, score on test (smoke,
milestone1) or calibration (final); held_out_test is only scored with --final, which prints a
warning, and is not read at all otherwise. Early stopping uses a slice of the training days only.
Prints MAE and median absolute error of always-zero, the historical-average baseline and
LightGBM, the improvement of LightGBM over the baseline, and the top 10 feature importances
(gain). Saves the model and a JSON of its settings and scores under <data root>/models/.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from transit.eval.splits import (
    SplitDays,
    SplitError,
    add_split_arguments,
    check_split_arguments,
    select_split_days,
    warn_held_out,
)
from transit.features.build import TARGET, ensure_features, read_features
from transit.logger.poll import find_repo_root
from transit.models import lgbm
from transit.models.baseline import HistoricalAverage, mae, median_ae

TOP_FEATURES = 10


def score_all(train, test, model: lgbm.PointModel) -> dict[str, dict[str, float]]:
    """Return {model name: {"mae", "median_ae"}} for always-zero, baseline and LightGBM on test."""
    y = test[TARGET].to_numpy(np.float64)
    baseline_pred, _ = HistoricalAverage().fit(train).predict(test)
    preds = {
        "always 0 delay": np.zeros(len(y)),
        "historical average": baseline_pred,
        "LightGBM (L1)": model.predict(test),
    }
    return {name: {"mae": mae(y, p), "median_ae": median_ae(y, p)} for name, p in preds.items()}


def improvement(scores: dict, metric: str) -> float:
    """Return the % reduction of LightGBM's error versus the baseline (positive = better)."""
    base = scores["historical average"][metric]
    new = scores["LightGBM (L1)"][metric]
    return 100 * (base - new) / base if base else float("nan")


def format_results(days: SplitDays, n_train: int, n_test: int, model, scores: dict) -> str:
    """Return the comparison table, improvement line and top feature importances."""
    lines = days.header_lines(n_train, n_test)
    lines.append(
        f"  early stopping on {model.early_stopping} ({model.n_valid:,} rows); "
        f"best iteration {model.best_iteration} of at most {lgbm.NUM_BOOST_ROUND}"
        + (" (CAP REACHED: early stopping did not trigger)" if model.hit_cap else "")
    )
    lines += ["", f"  {'model (scored part)':<26}{'MAE (s)':>10}{'median AE (s)':>16}"]
    for name, s in scores.items():
        lines.append(f"  {name:<26}{s['mae']:>10.1f}{s['median_ae']:>16.1f}")
    lines.append(
        f"  {'LightGBM vs baseline':<26}{improvement(scores, 'mae'):>+9.1f}%"
        f"{improvement(scores, 'median_ae'):>+15.1f}%   (positive = LightGBM better)"
    )
    importances = model.importances()
    total = sum(g for _, g in importances) or 1.0
    lines += ["", f"  {'top features (gain)':<26}{'gain':>14}{'share':>9}"]
    for name, gain in importances[:TOP_FEATURES]:
        lines.append(f"  {name:<26}{gain:>14,.0f}{100 * gain / total:>8.1f}%")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --split, --final and --data-root; --final is only allowed with --split final."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_split_arguments(parser)
    args = parser.parse_args(argv)
    check_split_arguments(parser, args)
    return args


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Train, score and save the model for one split; return 1 if there is no data to use."""
    args = parse_args(argv)
    root = root or find_repo_root()
    data_root = args.data_root or root / "data"
    if args.final:
        warn_held_out()
    try:
        days = select_split_days(
            root / "configs" / "splits.yaml", data_root / "labels", args.split, args.final
        )
        ensure_features(days.train_days + days.test_days, data_root)
    except (SplitError, FileNotFoundError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    features_dir = data_root / "features"
    train = read_features(features_dir, days.train_days)
    test = read_features(features_dir, days.test_days)
    if train.empty or test.empty:
        print(f"ERROR split {args.split}: train or test has no rows", file=sys.stderr)
        return 1
    try:
        model = lgbm.fit(train)
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    scores = score_all(train, test, model)
    print(format_results(days, len(train), len(test), model, scores))

    stem = f"lgbm_{args.split}_{days.score_part}"
    model_path = data_root / "models" / f"{stem}.txt"
    json_path = data_root / "models" / f"{stem}.json"
    model.save(
        model_path,
        json_path,
        {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "split": args.split,
            "pipeline_test_only": days.pipeline_test,
            "fit_part": days.fit_part,
            "scored_part": days.score_part,
            "train_days": [d.isoformat() for d in days.train_days],
            "scored_days": [d.isoformat() for d in days.test_days],
            "n_train_rows": len(train),
            "n_scored_rows": len(test),
            "scores_s": scores,
            "improvement_over_baseline_pct": {
                m: improvement(scores, m) for m in ("mae", "median_ae")
            },
            "feature_importance_gain": dict(model.importances()),
        },
    )
    print(f"\n  saved {model_path}\n  saved {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
