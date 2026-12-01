"""Conformalized quantile regression (CQR) for the delay quantile models.

Method (Romano, Patterson and Candes, 2019). For an interval [lo, hi] from the quantile models
with target coverage 1 - a, each calibration row gets the conformity score

    E_i = max(lo_i - y_i, y_i - hi_i)

(positive when y_i falls outside the interval, by how far). With n calibration rows, let Q be the
k-th smallest score, k = ceil((n + 1)(1 - a)). The calibrated interval is [lo - Q, hi + Q]; Q is
negative when the raw interval was too wide. If calibration and new rows are exchangeable, the
calibrated interval covers a new row with probability at least 1 - a.

This is done separately for the 90% interval (q05, q95) and the 50% interval (q25, q75); q50 is
left unchanged, and rows are sorted again so the five quantiles never cross. The calibration rows
must not overlap the rows the quantile models were fitted on, and are never test or held-out rows.

The model can also carry the empirical tails beyond [q05, q95] (transit.models.tails), fitted on
calibration rows with fit_tails and saved in the same JSON; the Monte Carlo samples from them.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from transit.models import tails as tail_model
from transit.models.quantile import (
    QUANTILE_COLUMNS,
    QUANTILES,
    QuantileModels,
    fit_quantiles,
    sort_quantiles,
)

# name -> (target coverage, column index of the lower and upper quantile)
INTERVALS = {"90%": (0.90, 0, 4), "50%": (0.50, 1, 3)}
CALIBRATION_FRACTION = 0.2


def conformity_scores(y, lo, hi) -> np.ndarray:
    """Return max(lo - y, y - hi) for each row (how far y lies outside [lo, hi])."""
    y, lo, hi = (np.asarray(a, dtype=np.float64) for a in (y, lo, hi))
    return np.maximum(lo - y, y - hi)


def conformal_adjustment(scores, coverage: float) -> float:
    """Return Q, the ceil((n + 1) * coverage)-th smallest score.

    Raises ValueError when there are too few scores for that coverage (k > n).
    """
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(scores)
    k = math.ceil((n + 1) * coverage)
    if n == 0 or k > n:
        need = math.ceil(coverage / (1 - coverage))
        raise ValueError(
            f"{n} calibration rows are too few for {coverage:.0%} coverage (need {need})"
        )
    return float(scores[k - 1])


def interval_stats(y, lo, hi) -> tuple[float, float]:
    """Return (share of y inside [lo, hi], mean width hi - lo)."""
    y, lo, hi = (np.asarray(a, dtype=np.float64) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))


def split_last_fraction(
    rows: pd.DataFrame, fraction: float = CALIBRATION_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into (earlier, last `fraction` by scheduled_arrival_utc); ties go to the later.

    Raises ValueError if either side would be empty.
    """
    times = np.sort(rows["scheduled_arrival_utc"].to_numpy())
    if len(times) < 2:
        raise ValueError("need at least 2 rows to split off a calibration slice")
    cutoff = times[len(times) - max(1, math.ceil(fraction * len(times)))]
    late = (rows["scheduled_arrival_utc"] >= cutoff).to_numpy()
    if late.all():
        raise ValueError("all rows share one scheduled time; cannot split by time")
    return rows[~late], rows[late]


@dataclass
class ConformalQuantiles:
    """Quantile models plus the conformal adjustment (seconds) of each interval."""

    models: QuantileModels
    adjustments: dict[str, float]
    n_calibration: int
    calibration_data: str
    tails: tail_model.TailExceedances | None = None

    def predict_raw(self, features: pd.DataFrame) -> np.ndarray:
        """Return (n, 5) uncalibrated quantiles, sorted within each row."""
        return self.models.predict(features)

    def adjust(self, raw: np.ndarray) -> np.ndarray:
        """Apply the interval adjustments to raw (n, 5) quantiles and sort each row again."""
        out = np.array(raw, dtype=np.float64, copy=True)
        for name, (_, lo, hi) in INTERVALS.items():
            out[:, lo] -= self.adjustments[name]
            out[:, hi] += self.adjustments[name]
        return sort_quantiles(out)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return (n, 5) calibrated quantiles in seconds, non-decreasing within each row."""
        return self.adjust(self.predict_raw(features))

    def fit_tails(self, rows: pd.DataFrame) -> tail_model.TailExceedances:
        """Fit and keep the delay tails past the calibrated q05 and q95 on rows (features +
        delay_s, calibration rows only); return them."""
        self.tails = tail_model.fit_tails(rows["delay_s"].to_numpy(np.float64), self.predict(rows))
        return self.tails

    def save(self, folder: Path, stem: str, extra: dict) -> Path:
        """Write the boosters and folder/<stem>.json (settings, adjustments, extra); return it."""
        folder = Path(folder)
        files = self.models.save(folder, stem)
        record = {
            "quantiles": list(QUANTILES),
            "quantile_columns": list(QUANTILE_COLUMNS),
            "model_files": files,
            "categories": self.models.models[0.5].categories,
            "settings": self.models.settings(),
            "conformal_adjustment_s": self.adjustments,
            "n_calibration_rows": self.n_calibration,
            "calibration_data": self.calibration_data,
            tail_model.RECORD_KEY: None if self.tails is None else self.tails.to_record(),
            **extra,
        }
        path = folder / f"{stem}.json"
        path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        return path

    @classmethod
    def load(cls, json_path: Path) -> ConformalQuantiles:
        """Load a model saved by save() from its JSON file (boosters are next to it)."""
        json_path = Path(json_path)
        record = json.loads(json_path.read_text(encoding="utf-8"))
        models = QuantileModels.load(json_path.parent, record["model_files"], record)
        tails = record.get(tail_model.RECORD_KEY)
        return cls(
            models,
            {k: float(v) for k, v in record["conformal_adjustment_s"].items()},
            int(record["n_calibration_rows"]),
            record["calibration_data"],
            None if tails is None else tail_model.TailExceedances.from_record(tails),
        )


def calibrate(
    models: QuantileModels, calibration: pd.DataFrame, description: str
) -> ConformalQuantiles:
    """Compute the 90% and 50% interval adjustments on calibration rows (features + delay_s)."""
    raw = models.predict(calibration)
    y = calibration["delay_s"].to_numpy(np.float64)
    adjustments = {
        name: conformal_adjustment(conformity_scores(y, raw[:, lo], raw[:, hi]), coverage)
        for name, (coverage, lo, hi) in INTERVALS.items()
    }
    return ConformalQuantiles(models, adjustments, len(calibration), description)


def fit_conformal(
    fit_rows: pd.DataFrame, calibration: pd.DataFrame, description: str
) -> ConformalQuantiles:
    """Fit the quantile models on fit_rows and calibrate them on separate calibration rows."""
    return calibrate(fit_quantiles(fit_rows), calibration, description)


def predict_delay_quantiles(rows: pd.DataFrame, model: ConformalQuantiles) -> pd.DataFrame:
    """Return the 5 calibrated delay quantiles (seconds) for each row.

    Input: a DataFrame with the planning-time input columns of the features table
    (features.FEATURE_COLUMNS: route_id, stop_id, stop_sequence, stop_frac, hour_local,
    day_of_week, is_holiday, minutes_since_trip_start); other columns are ignored, and a live
    column among the inputs raises LiveFeatureError. Output: a DataFrame with the same index and
    float columns q05, q25, q50, q75, q95 (delay in seconds, positive = late), non-decreasing
    along each row. See docs/contracts.md.
    """
    if rows.empty:
        return pd.DataFrame(index=rows.index, columns=list(QUANTILE_COLUMNS), dtype=np.float64)
    pred = model.predict(rows)
    return pd.DataFrame(pred, index=rows.index, columns=list(QUANTILE_COLUMNS))
