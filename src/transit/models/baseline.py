"""Historical-average delay baseline.

The prediction for a test row is the mean training delay_s of its group, using the most specific
group that appeared in training:

  1. (route_id, stop_id, hour_local, day_of_week)
  2. (route_id, hour_local)
  3. (route_id)
  4. the global training mean

Groups only fall back when they are missing from training (no minimum count).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from transit.features.build import TARGET, assert_no_live_inputs

LEVELS: tuple[tuple[str, ...], ...] = (
    ("route_id", "stop_id", "hour_local", "day_of_week"),
    ("route_id", "hour_local"),
    ("route_id",),
    (),
)
LEVEL_NAMES = ("route+stop+hour+weekday", "route+hour", "route", "global")


def mae(y_true, y_pred) -> float:
    """Return the mean absolute error."""
    err = _abs_errors(y_true, y_pred)
    return float(err.mean())


def median_ae(y_true, y_pred) -> float:
    """Return the median absolute error."""
    err = _abs_errors(y_true, y_pred)
    return float(np.median(err))


def _abs_errors(y_true, y_pred) -> np.ndarray:
    """Return |y_true - y_pred| as floats; raises ValueError on empty or mismatched input."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("no rows to score")
    return np.abs(y_true - y_pred)


@dataclass
class HistoricalAverage:
    """Mean delay per group with a fixed fallback order (see LEVELS)."""

    tables: list[pd.DataFrame | None] = field(default_factory=list)
    global_mean: float | None = None

    def fit(self, train: pd.DataFrame) -> HistoricalAverage:
        """Store the mean delay_s of every group at each level; raises ValueError if empty."""
        if train.empty:
            raise ValueError("cannot fit the baseline on an empty training set")
        for keys in LEVELS:
            assert_no_live_inputs(keys)
        self.global_mean = float(train[TARGET].mean())
        self.tables = [
            (
                train.groupby(list(keys), observed=True)[TARGET].mean().rename("pred").reset_index()
                if keys
                else None
            )
            for keys in LEVELS
        ]
        return self

    def predict(self, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (predicted delay_s, level index into LEVELS) for each test row."""
        if self.global_mean is None:
            raise RuntimeError("fit() the baseline before predict()")
        pred = np.full(len(test), np.nan)
        level = np.full(len(test), -1, dtype=np.int8)
        for i, (keys, table) in enumerate(zip(LEVELS, self.tables, strict=True)):
            todo = np.isnan(pred)
            if not todo.any():
                break
            if table is None:
                pred[todo] = self.global_mean
            else:
                found = test[list(keys)].merge(table, on=list(keys), how="left")["pred"].to_numpy()
                todo &= ~np.isnan(found)
                pred[todo] = found[todo]
            level[todo] = i
        return pred, level


def evaluate(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit the baseline on train, score it on test and return the numbers for the report.

    Keys: n_train, n_test, mae, median_ae, zero_mae (MAE of always predicting 0 s delay) and
    fallback_counts (test rows per level, in LEVEL_NAMES order).
    """
    model = HistoricalAverage().fit(train)
    pred, level = model.predict(test)
    y = test[TARGET].to_numpy()
    return {
        "n_train": len(train),
        "n_test": len(test),
        "mae": mae(y, pred),
        "median_ae": median_ae(y, pred),
        "zero_mae": mae(y, np.zeros(len(y))),
        "fallback_counts": [int((level == i).sum()) for i in range(len(LEVELS))],
    }
