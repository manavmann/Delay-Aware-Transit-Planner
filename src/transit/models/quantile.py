"""LightGBM quantile regression of delay_s at the 5th, 25th, 50th, 75th and 95th percentiles.

One model per quantile, each fitted with transit.models.lgbm.fit: the same planning-time inputs
(checked by assert_no_live_inputs), categorical route_id and stop_id, seed, and early stopping
on a slice of the training rows only. The objective is LightGBM's "quantile" (pinball) loss at
that alpha. Separately fitted quantiles can cross, so every predicted row is sorted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from transit.models import lgbm

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
QUANTILE_COLUMNS = ("q05", "q25", "q50", "q75", "q95")


def quantile_params(alpha: float) -> dict:
    """Return the LightGBM parameters for the alpha quantile (point-model defaults otherwise)."""
    return {**lgbm.PARAMS, "objective": "quantile", "metric": "quantile", "alpha": alpha}


def pinball_loss(y_true, q_pred, alpha: float) -> float:
    """Return the mean pinball (quantile) loss of predictions q_pred at level alpha."""
    y_true = np.asarray(y_true, dtype=np.float64)
    q_pred = np.asarray(q_pred, dtype=np.float64)
    if y_true.shape != q_pred.shape or y_true.size == 0:
        raise ValueError("pinball_loss needs two non-empty arrays of the same shape")
    diff = y_true - q_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def sort_quantiles(pred: np.ndarray) -> np.ndarray:
    """Return predictions (rows x quantiles) sorted within each row, so quantiles never cross."""
    return np.sort(np.asarray(pred, dtype=np.float64), axis=1)


@dataclass
class QuantileModels:
    """One fitted LightGBM model per quantile in QUANTILES."""

    models: dict[float, lgbm.PointModel]

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return an (n rows, 5) array of delay_s quantiles, sorted within each row."""
        raw = np.column_stack([self.models[a].predict(features) for a in QUANTILES])
        return sort_quantiles(raw)

    def settings(self) -> dict:
        """Return JSON-ready settings of every quantile model."""
        return {f"{a:g}": self.models[a].settings() for a in QUANTILES}

    def save(self, folder: Path, stem: str) -> dict[str, str]:
        """Write each booster as folder/<stem>_<qNN>.txt; return {qNN: file name}."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for alpha, column in zip(QUANTILES, QUANTILE_COLUMNS, strict=True):
            name = f"{stem}_{column}.txt"
            model = self.models[alpha]
            model.booster.save_model(str(folder / name), num_iteration=model.best_iteration)
            files[column] = name
        return files

    @classmethod
    def load(cls, folder: Path, files: dict[str, str], record: dict) -> QuantileModels:
        """Rebuild the models saved by save(); record holds categories and per-model settings."""
        models = {}
        for alpha, column in zip(QUANTILES, QUANTILE_COLUMNS, strict=True):
            booster = lgb.Booster(model_file=str(Path(folder) / files[column]))
            s = record["settings"][f"{alpha:g}"]
            models[alpha] = lgbm.PointModel(
                booster=booster,
                categories=record["categories"],
                best_iteration=booster.current_iteration(),
                early_stopping=s["early_stopping_data"],
                n_fit=s["n_fit_rows"],
                n_valid=s["n_early_stopping_rows"],
                params=s["params"],
            )
        return cls(models)


CAP_RETRY_LEARNING_RATE = 0.1


def fit_quantile(train: pd.DataFrame, alpha: float) -> lgbm.PointModel:
    """Fit the alpha quantile model; if its best iteration hits the round cap (early stopping
    never triggered), refit it with learning rate CAP_RETRY_LEARNING_RATE. The model's params
    record the learning rate used."""
    model = lgbm.fit(train, quantile_params(alpha))
    if model.hit_cap:
        model = lgbm.fit(
            train, {**quantile_params(alpha), "learning_rate": CAP_RETRY_LEARNING_RATE}
        )
    return model


def fit_quantiles(train: pd.DataFrame) -> QuantileModels:
    """Fit the five quantile models on training rows (early stopping on a slice of them),
    retrying a capped one with a higher learning rate (fit_quantile)."""
    return QuantileModels({a: fit_quantile(train, a) for a in QUANTILES})
