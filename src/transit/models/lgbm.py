"""LightGBM point model for delay_s on the planning-time features.

Objective: L1 (absolute error). The model is judged by MAE, and L1 is the loss that MAE measures:
its best constant is the median, so each leaf predicts a median delay. Bus delays have a long
right tail (a few buses 20-60 min late), which pulls an L2 (mean) fit upwards and costs MAE on
the many ordinary arrivals.

Only the inputs in features.FEATURE_COLUMNS are used (checked by assert_no_live_inputs);
route_id and stop_id are categorical. Early stopping uses a slice of the TRAINING rows only: the
last training service date, or the last 20% of rows by scheduled time when there is a single
training day. The scored split is never seen during fitting.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from transit.features.build import FEATURE_COLUMNS, TARGET, assert_no_live_inputs, model_inputs

SEED = 310
CATEGORICAL = ("route_id", "stop_id")
NUM_BOOST_ROUND = 3000
EARLY_STOPPING_ROUNDS = 50
VALID_FRACTION = 0.2
PARAMS = {
    "objective": "l1",
    "metric": "l1",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_data_in_leaf": 20,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}


def early_stopping_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split training rows into (rows to fit on, rows for early stopping, description).

    With two or more training service dates the early-stopping rows are the last date. With one,
    they are the last VALID_FRACTION of rows by scheduled_arrival_utc (rows tied at the cut-off
    time all go to the early-stopping side). Raises ValueError if either side would be empty.
    """
    days = sorted(pd.unique(train["service_date"]))
    if len(days) >= 2:
        valid = (train["service_date"] == days[-1]).to_numpy()
        desc = f"last training day {days[-1]}"
    else:
        times = np.sort(train["scheduled_arrival_utc"].to_numpy())
        n_valid = max(1, math.ceil(VALID_FRACTION * len(times)))
        cutoff = times[len(times) - n_valid]
        valid = (train["scheduled_arrival_utc"] >= cutoff).to_numpy()
        desc = f"last {VALID_FRACTION:.0%} of training rows by scheduled time ({days[0]})"
    if valid.all() or not valid.any():
        raise ValueError("training data is too small to hold out an early-stopping slice")
    return train[~valid], train[valid], desc


def to_model_frame(features: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Return the LightGBM input frame: planning-time inputs, categoricals fixed to training's."""
    x = model_inputs(features).copy()
    assert_no_live_inputs(x.columns)
    x["is_holiday"] = x["is_holiday"].astype(np.int8)
    for column in CATEGORICAL:
        values = x[column].astype(str)
        unseen_as_missing = values.where(values.isin(categories[column]))
        x[column] = pd.Categorical(unseen_as_missing, categories=categories[column])
    return x


@dataclass
class PointModel:
    """A fitted LightGBM delay model and what is needed to use and describe it."""

    booster: lgb.Booster
    categories: dict[str, list[str]]
    best_iteration: int
    early_stopping: str
    n_fit: int
    n_valid: int
    params: dict = field(default_factory=dict)

    @property
    def hit_cap(self) -> bool:
        """True when training ran to NUM_BOOST_ROUND without early stopping triggering.

        Early stopping ends training EARLY_STOPPING_ROUNDS after the best iteration, so it never
        triggered whenever the best iteration is later than NUM_BOOST_ROUND minus that (e.g. a
        best iteration of 2999 of 3000 is capped, not converged).
        """
        return self.best_iteration + EARLY_STOPPING_ROUNDS > NUM_BOOST_ROUND

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return predicted delay_s for each row of a features table."""
        x = to_model_frame(features, self.categories)
        return self.booster.predict(x, num_iteration=self.best_iteration)

    def importances(self) -> list[tuple[str, float]]:
        """Return (feature, total gain) pairs, largest first."""
        gains = self.booster.feature_importance("gain", iteration=self.best_iteration)
        names = self.booster.feature_name()
        return sorted(zip(names, map(float, gains), strict=True), key=lambda p: -p[1])

    def settings(self) -> dict:
        """Return the model settings as JSON-ready values."""
        return {
            "params": self.params,
            "num_boost_round_max": NUM_BOOST_ROUND,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "best_iteration": self.best_iteration,
            "hit_cap": self.hit_cap,
            "early_stopping_data": self.early_stopping,
            "n_fit_rows": self.n_fit,
            "n_early_stopping_rows": self.n_valid,
            "features": list(FEATURE_COLUMNS),
            "categorical": list(CATEGORICAL),
            "target": TARGET,
        }

    def save(self, model_path: Path, json_path: Path, extra: dict) -> None:
        """Write the booster (text format) and a JSON of settings plus extra (e.g. scores)."""
        model_path, json_path = Path(model_path), Path(json_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(model_path), num_iteration=self.best_iteration)
        record = {"settings": self.settings(), **extra}
        json_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def fit(train: pd.DataFrame, params: dict | None = None) -> PointModel:
    """Fit the point model on training rows only, early-stopping on a slice of them."""
    params = {**PARAMS, **(params or {})}
    fit_rows, valid_rows, desc = early_stopping_split(train)
    categories = {c: sorted(train[c].astype(str).unique()) for c in CATEGORICAL}
    dtrain = lgb.Dataset(
        to_model_frame(fit_rows, categories),
        label=fit_rows[TARGET].to_numpy(np.float64),
        categorical_feature=list(CATEGORICAL),
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        to_model_frame(valid_rows, categories),
        label=valid_rows[TARGET].to_numpy(np.float64),
        reference=dtrain,
    )
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dvalid],
        valid_names=["train_tail"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    best = booster.best_iteration or booster.current_iteration()
    return PointModel(booster, categories, best, desc, len(fit_rows), len(valid_rows), params)
