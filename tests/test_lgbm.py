"""Tests for the LightGBM point model and scripts/train_lgbm.py on small hand-built tables."""

import importlib.util
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from transit.features import build as fb
from transit.models import lgbm

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train_lgbm", REPO / "scripts" / "train_lgbm.py")
train_lgbm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_lgbm)

HELD_OUT_DAY = date(2026, 11, 27)  # inside final.held_out_test in configs/splits.yaml


def make_features(days, per_day: int = 240) -> pd.DataFrame:
    """Return a features table: R1 runs 120 s late at 08:00-08:59 and on time otherwise, R2 at 0.

    Rows are spread evenly over 06:00-22:00 local on each service date; no randomness.
    """
    rows = []
    for day in days:
        zero = datetime(day.year, day.month, day.day, 7, tzinfo=timezone.utc)  # 00:00 UTC-7
        for k in range(per_day):
            route = "R1" if k % 2 == 0 else "R2"
            minute = 360 + (k * 960) // per_day
            hour = minute // 60
            late = route == "R1" and hour == 8
            rows.append(
                {
                    "trip_id": f"T{k % 12}",
                    "service_date": day,
                    "scheduled_arrival_utc": zero + timedelta(minutes=minute),
                    "route_id": route,
                    "stop_id": f"S{k % 6}",
                    "stop_sequence": k % 6 + 1,
                    "stop_frac": (k % 6) / 5,
                    "hour_local": hour,
                    "day_of_week": day.weekday(),
                    "is_holiday": False,
                    "minutes_since_trip_start": float((k % 6) * 4),
                    "delay_s": 120 + (k % 3) * 10 if late else (k % 3) * 10,
                }
            )
    frame = pd.DataFrame(rows)
    frame["scheduled_arrival_utc"] = pd.to_datetime(frame["scheduled_arrival_utc"], utc=True)
    return frame


TRAIN_DAYS = [date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)]


# --- early stopping only on training data ---------------------------------------------------


def test_early_stopping_uses_the_last_training_day():
    """With several training days, the early-stopping rows are exactly the last one."""
    train = make_features(TRAIN_DAYS)
    fit_rows, valid_rows, desc = lgbm.early_stopping_split(train)
    assert set(valid_rows["service_date"]) == {date(2026, 11, 4)}
    assert set(fit_rows["service_date"]) == {date(2026, 11, 2), date(2026, 11, 3)}
    assert len(fit_rows) + len(valid_rows) == len(train)
    assert "2026-11-04" in desc


def test_early_stopping_uses_the_last_20_percent_of_a_single_day():
    """With one training day, the early-stopping rows are the latest 20% by scheduled time."""
    train = make_features([date(2026, 11, 2)], per_day=100)
    fit_rows, valid_rows, _ = lgbm.early_stopping_split(train)
    assert len(valid_rows) == 20
    assert valid_rows["scheduled_arrival_utc"].min() > fit_rows["scheduled_arrival_utc"].max()
    assert valid_rows.index.isin(train.index).all() and fit_rows.index.isin(train.index).all()


def test_early_stopping_needs_rows_on_both_sides():
    """A single training row cannot be split."""
    with pytest.raises(ValueError, match="too small"):
        lgbm.early_stopping_split(make_features([date(2026, 11, 2)], per_day=1))


def test_fit_passes_only_training_rows_to_lightgbm(monkeypatch):
    """The Datasets given to lgb.train hold the fit and early-stopping slices of train only."""
    seen = {}
    real_train = lgb.train

    def spy(params, train_set, **kwargs):
        seen["fit"] = len(train_set.data)
        seen["valid"] = [len(v.data) for v in kwargs["valid_sets"]]
        return real_train(params, train_set, **kwargs)

    monkeypatch.setattr(lgbm.lgb, "train", spy)
    train = make_features(TRAIN_DAYS)
    model = lgbm.fit(train)
    assert seen == {"fit": 480, "valid": [240]}
    assert (model.n_fit, model.n_valid) == (480, 240)


def test_round_cap_is_3000_and_a_capped_fit_is_flagged(monkeypatch):
    """Early stopping normally ends well before the 3000-round cap; a fit that runs to the cap
    reports hit_cap (shown in the script output and saved in the settings)."""
    assert lgbm.NUM_BOOST_ROUND == 3000
    model = lgbm.fit(make_features(TRAIN_DAYS))
    assert model.best_iteration < lgbm.NUM_BOOST_ROUND and not model.hit_cap
    monkeypatch.setattr(lgbm, "NUM_BOOST_ROUND", 3)
    capped = lgbm.fit(make_features(TRAIN_DAYS))
    assert capped.best_iteration == 3 and capped.hit_cap
    assert capped.settings()["hit_cap"] is True and capped.settings()["num_boost_round_max"] == 3


# --- no live inputs ------------------------------------------------------------------------


def test_model_uses_only_planning_time_inputs():
    """Extra live columns in the table are ignored; the booster's features are FEATURE_COLUMNS."""
    train = make_features(TRAIN_DAYS).assign(
        label_age_s=5, vp_arrival_utc=pd.NaT, observed_arrival_utc=pd.NaT
    )
    model = lgbm.fit(train)
    assert model.booster.feature_name() == list(fb.FEATURE_COLUMNS)
    categories = {c: sorted(train[c].unique()) for c in lgbm.CATEGORICAL}
    x = lgbm.to_model_frame(train, categories)
    assert list(x.columns) == list(fb.FEATURE_COLUMNS)
    assert not set(x.columns) & fb.LIVE_COLUMNS
    assert all(isinstance(x[c].dtype, pd.CategoricalDtype) for c in lgbm.CATEGORICAL)


def test_a_live_column_in_the_feature_list_fails_loudly(monkeypatch):
    """If a live column were added to FEATURE_COLUMNS, building the model inputs raises."""
    monkeypatch.setattr(fb, "FEATURE_COLUMNS", fb.FEATURE_COLUMNS + ("label_age_s",))
    train = make_features(TRAIN_DAYS).assign(label_age_s=5)
    with pytest.raises(fb.LiveFeatureError, match="label_age_s"):
        lgbm.fit(train)


# --- fitting --------------------------------------------------------------------------------


def test_fit_learns_the_pattern_and_is_deterministic():
    """The model beats always-zero on a new day, and two fits give identical predictions."""
    train, test = make_features(TRAIN_DAYS), make_features([date(2026, 11, 5)])
    first, second = lgbm.fit(train), lgbm.fit(train)
    pred = first.predict(test)
    assert np.array_equal(pred, second.predict(test))
    y = test["delay_s"].to_numpy()
    assert np.abs(y - pred).mean() < np.abs(y).mean()
    assert first.importances()[0][1] > 0


def test_unseen_categories_still_predict():
    """A route or stop not seen in training gets a prediction, not an error."""
    model = lgbm.fit(make_features(TRAIN_DAYS))
    test = make_features([date(2026, 11, 5)], per_day=4).assign(route_id="NEW", stop_id="X")
    assert np.isfinite(model.predict(test)).all()


# --- scripts/train_lgbm.py ------------------------------------------------------------------


def touch_labels(root: Path, *days: str) -> None:
    """Create empty labels files for the given ISO dates (only their names are listed)."""
    folder = root / "labels"
    folder.mkdir(parents=True, exist_ok=True)
    for day in days:
        (folder / f"{day}.parquet").write_bytes(b"")


def spy_on_data(monkeypatch) -> list[date]:
    """Stub feature building/reading in train_lgbm; record every day asked for."""
    seen: list[date] = []

    def ensure(days, data_root):
        seen.extend(days)
        return []

    def read(features_dir, days):
        days = list(days)
        seen.extend(days)
        return make_features(days)

    monkeypatch.setattr(train_lgbm, "ensure_features", ensure)
    monkeypatch.setattr(train_lgbm, "read_features", read)
    return seen


def test_final_split_never_reads_held_out_test_without_final_flag(tmp_path, monkeypatch, capsys):
    """--split final trains on train and scores on calibration; held_out_test is never read."""
    touch_labels(tmp_path, "2026-11-17", "2026-11-18", "2026-11-24", HELD_OUT_DAY.isoformat())
    seen = spy_on_data(monkeypatch)
    assert train_lgbm.main(["--split", "final", "--data-root", str(tmp_path)], root=REPO) == 0
    assert HELD_OUT_DAY not in seen
    assert set(seen) == {date(2026, 11, 17), date(2026, 11, 18), date(2026, 11, 24)}
    out, err = capsys.readouterr()
    assert "calibration" in out and "WARNING" not in out + err
    assert (tmp_path / "models" / "lgbm_final_calibration.txt").is_file()


def test_final_flag_scores_held_out_test_with_a_loud_warning(tmp_path, monkeypatch, capsys):
    """--split final --final scores held_out_test and prints the banner on stdout and stderr."""
    touch_labels(tmp_path, "2026-11-17", "2026-11-18", HELD_OUT_DAY.isoformat())
    seen = spy_on_data(monkeypatch)
    argv = ["--split", "final", "--final", "--data-root", str(tmp_path)]
    assert train_lgbm.main(argv, root=REPO) == 0
    assert HELD_OUT_DAY in seen
    out, err = capsys.readouterr()
    assert "WARNING: --final scores on held_out_test" in out
    assert "WARNING: --final scores on held_out_test" in err
    assert "SCORED ON HELD-OUT TEST" in out


def test_final_flag_rejected_for_other_splits():
    """--final with any split but final is a usage error."""
    with pytest.raises(SystemExit):
        train_lgbm.main(["--split", "milestone1", "--final"], root=REPO)


def test_early_stopping_in_the_script_never_sees_test_days(tmp_path, monkeypatch):
    """The rows passed to early_stopping_split, and both slices, are training days only."""
    touch_labels(tmp_path, "2026-11-17", "2026-11-18", "2026-11-24")
    spy_on_data(monkeypatch)
    recorded = {}
    real_split = lgbm.early_stopping_split

    def spy(train):
        fit_rows, valid_rows, desc = real_split(train)
        recorded["input"] = set(train["service_date"])
        recorded["valid"] = set(valid_rows["service_date"])
        return fit_rows, valid_rows, desc

    monkeypatch.setattr(lgbm, "early_stopping_split", spy)
    assert train_lgbm.main(["--split", "milestone1", "--data-root", str(tmp_path)], root=REPO) == 0
    assert recorded["input"] == {date(2026, 11, 17), date(2026, 11, 18)}
    assert recorded["valid"] == {date(2026, 11, 18)}


def test_script_prints_comparison_and_saves_model(tmp_path, monkeypatch, capsys):
    """Table has the three models, the improvement and importances; model + JSON are saved."""
    touch_labels(tmp_path, "2026-11-17", "2026-11-18", "2026-11-24")
    spy_on_data(monkeypatch)
    assert train_lgbm.main(["--split", "milestone1", "--data-root", str(tmp_path)], root=REPO) == 0
    out = capsys.readouterr().out
    for text in ("always 0 delay", "historical average", "LightGBM (L1)", "LightGBM vs baseline"):
        assert text in out
    assert "top features (gain)" in out and "of at most 3000" in out
    record = json.loads((tmp_path / "models" / "lgbm_milestone1_test.json").read_text())
    assert record["settings"]["params"]["objective"] == "l1"
    assert record["settings"]["params"]["seed"] == lgbm.SEED
    assert record["scored_days"] == ["2026-11-24"]
    assert set(record["scores_s"]) == {"always 0 delay", "historical average", "LightGBM (L1)"}
    saved = lgb.Booster(model_file=str(tmp_path / "models" / "lgbm_milestone1_test.txt"))
    assert saved.feature_name() == list(fb.FEATURE_COLUMNS)


def test_smoke_end_to_end_from_labels(data_root, write_labels, capsys):
    """Real labels + static GTFS -> features -> model, on the one-day smoke split."""
    delays = {("T1", 1): 60, ("T1", 3): 120, ("T1", 7): 30, ("T2", 1): 0, ("T2", 2): 15}
    write_labels(data_root, date(2026, 11, 12), delays)
    write_labels(data_root, date(2026, 11, 13), delays)
    assert train_lgbm.main(["--split", "smoke", "--data-root", str(data_root)], root=REPO) == 0
    out = capsys.readouterr().out
    assert "PIPELINE TEST ONLY" in out and "last 20% of training rows" in out


def test_script_fails_without_labels(tmp_path, capsys):
    """No labels -> error and exit status 1."""
    assert train_lgbm.main(["--split", "smoke", "--data-root", str(tmp_path)], root=REPO) == 1
    assert "no labels files" in capsys.readouterr().err
