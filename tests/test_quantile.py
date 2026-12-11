"""Tests for the quantile models, conformal calibration and scripts/train_quantile.py.

All data here is synthetic: delays are a known function of route and hour plus normal noise.
"""

import importlib.util
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transit.features import build as fb
from transit.models import conformal, lgbm
from transit.models import quantile as qm

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "train_quantile", REPO / "scripts" / "train_quantile.py"
)
train_quantile = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = train_quantile  # dataclasses look their module up here
spec.loader.exec_module(train_quantile)

MEAN_S = {"R1": 60.0, "R2": 0.0, "R3": 180.0}
NOISE_SD_S = {"R1": 60.0, "R2": 30.0, "R3": 120.0}
PEAK_HOURS = (7, 8, 16, 17)


def synthetic(days, per_day: int, seed: int) -> pd.DataFrame:
    """Return a features table with delay_s = route mean (+90 s at peak) + N(0, route sd)."""
    rng = np.random.default_rng(seed)
    frames = []
    for day in days:
        n = per_day
        route = rng.choice(list(MEAN_S), size=n)
        minute = np.sort(rng.integers(6 * 60, 23 * 60, size=n))
        hour = minute // 60
        mean = np.array([MEAN_S[r] for r in route]) + np.isin(hour, PEAK_HOURS) * 90.0
        sd = np.array([NOISE_SD_S[r] for r in route])
        zero = datetime(day.year, day.month, day.day, 7, tzinfo=timezone.utc)  # 00:00 UTC-7
        stop = rng.integers(0, 8, size=n)
        frames.append(
            pd.DataFrame(
                {
                    "trip_id": [f"T{k % 40}" for k in range(n)],
                    "service_date": day,
                    "scheduled_arrival_utc": [zero + timedelta(minutes=int(m)) for m in minute],
                    "route_id": route,
                    "stop_id": [f"S{s}" for s in stop],
                    "stop_sequence": stop + 1,
                    "stop_frac": stop / 7,
                    "hour_local": hour,
                    "day_of_week": day.weekday(),
                    "is_holiday": False,
                    "minutes_since_trip_start": stop * 3.0,
                    "delay_s": np.round(mean + rng.normal(0, sd)).astype(int),
                }
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    frame["scheduled_arrival_utc"] = pd.to_datetime(frame["scheduled_arrival_utc"], utc=True)
    return frame


FIT_DAYS = [date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4)]
CAL_DAYS = [date(2026, 11, 5)]
FRESH_DAYS = [date(2026, 11, 9), date(2026, 11, 10)]


@pytest.fixture(scope="module")
def calibrated():
    """Quantile models fitted on 3 synthetic days and calibrated on a fourth."""
    fit_rows = synthetic(FIT_DAYS, 800, seed=1)
    cal_rows = synthetic(CAL_DAYS, 2000, seed=2)
    return conformal.fit_conformal(fit_rows, cal_rows, "synthetic calibration day")


# --- pinball loss and conformal arithmetic --------------------------------------------------


def test_pinball_loss_by_hand():
    """y=10, q=0 at alpha 0.9 costs 9; y=0, q=10 costs 1; mean 5."""
    assert qm.pinball_loss([10, 0], [0, 10], 0.9) == pytest.approx(5.0)
    assert qm.pinball_loss([3], [3], 0.5) == 0.0
    with pytest.raises(ValueError):
        qm.pinball_loss([], [], 0.5)


def test_conformity_scores_and_adjustment_by_hand():
    """Scores are distance outside the interval; Q is the ceil((n+1)(1-a))-th smallest."""
    scores = conformal.conformity_scores([5, 0, 12], [2, 2, 2], [10, 10, 10])
    assert scores.tolist() == [-3.0, 2.0, 2.0]
    ten = np.arange(1, 11)  # 1..10
    assert conformal.conformal_adjustment(ten, 0.90) == 10.0  # k = ceil(11 * 0.9) = 10
    assert conformal.conformal_adjustment(ten, 0.50) == 6.0  # k = ceil(5.5) = 6
    with pytest.raises(ValueError, match="too few"):
        conformal.conformal_adjustment(np.arange(5), 0.90)  # k = 6 > 5


def test_interval_stats():
    """Coverage counts y inside [lo, hi] inclusive; width is the mean of hi - lo."""
    cov, width = conformal.interval_stats([0, 5, 11], [0, 0, 0], [10, 10, 10])
    assert cov == pytest.approx(2 / 3) and width == 10.0


def test_split_last_fraction_takes_the_latest_rows():
    """The calibration slice is the last 20% by scheduled time; the rest comes before it."""
    rows = synthetic([date(2026, 11, 2)], 100, seed=3)
    early, late = conformal.split_last_fraction(rows)
    assert len(late) >= 20 and len(early) + len(late) == 100
    assert late["scheduled_arrival_utc"].min() > early["scheduled_arrival_utc"].max()


# --- quantiles never cross ------------------------------------------------------------------


def test_sort_quantiles_uncrosses_rows():
    """A crossed row is sorted; an ordered one is unchanged."""
    out = qm.sort_quantiles(np.array([[5.0, 1.0, 3.0, 2.0, 9.0], [1, 2, 3, 4, 5]]))
    assert out.tolist() == [[1, 2, 3, 5, 9], [1, 2, 3, 4, 5]]


def test_predicted_quantiles_never_cross(calibrated):
    """Raw and calibrated predictions are non-decreasing along every row."""
    fresh = synthetic(FRESH_DAYS, 500, seed=4)
    for pred in (calibrated.predict_raw(fresh), calibrated.predict(fresh)):
        assert pred.shape == (len(fresh), 5)
        assert (np.diff(pred, axis=1) >= 0).all()


def test_adjustments_that_would_cross_are_sorted(calibrated):
    """A big 50% widening with a 90% narrowing would cross; the output is still sorted."""
    model = conformal.ConformalQuantiles(
        calibrated.models, {"90%": -200.0, "50%": 300.0}, 10, "hand-set"
    )
    pred = model.predict(synthetic([date(2026, 11, 9)], 50, seed=5))
    assert (np.diff(pred, axis=1) >= 0).all()


# --- coverage on synthetic data with known noise --------------------------------------------


def test_calibrated_90_interval_covers_88_to_92_percent_of_fresh_data(calibrated):
    """On a fresh sample from the same distribution, calibrated 90% coverage is 88-92%."""
    fresh = synthetic(FRESH_DAYS, 2500, seed=6)
    pred = calibrated.predict(fresh)
    coverage, _ = conformal.interval_stats(fresh["delay_s"], pred[:, 0], pred[:, 4])
    assert 0.88 <= coverage <= 0.92
    coverage50, _ = conformal.interval_stats(fresh["delay_s"], pred[:, 1], pred[:, 3])
    assert 0.45 <= coverage50 <= 0.55


# --- no live inputs -------------------------------------------------------------------------


def test_quantile_models_use_only_planning_time_inputs(calibrated):
    """Every booster's features are exactly FEATURE_COLUMNS; extra live columns are ignored."""
    for model in calibrated.models.models.values():
        assert model.booster.feature_name() == list(fb.FEATURE_COLUMNS)
        assert model.params["objective"] == "quantile" and model.params["seed"] == lgbm.SEED
    rows = synthetic([date(2026, 11, 9)], 20, seed=7).assign(label_age_s=5, vp_arrival_utc=pd.NaT)
    out = conformal.predict_delay_quantiles(rows, calibrated)
    clean = conformal.predict_delay_quantiles(rows.drop(columns=["label_age_s"]), calibrated)
    pd.testing.assert_frame_equal(out, clean)


def test_a_live_column_in_the_inputs_fails_loudly(monkeypatch):
    """A live column added to FEATURE_COLUMNS stops the quantile fit."""
    monkeypatch.setattr(fb, "FEATURE_COLUMNS", fb.FEATURE_COLUMNS + ("label_age_s",))
    rows = synthetic(FIT_DAYS, 50, seed=8).assign(label_age_s=5)
    with pytest.raises(fb.LiveFeatureError, match="label_age_s"):
        qm.fit_quantiles(rows)


# --- predict_delay_quantiles ----------------------------------------------------------------


def test_predict_delay_quantiles_has_the_documented_shape(calibrated):
    """Same index as the input, float columns q05..q95, non-decreasing in each row."""
    rows = synthetic([date(2026, 11, 9)], 30, seed=9)
    rows.index = rows.index + 1000
    out = conformal.predict_delay_quantiles(rows, calibrated)
    assert list(out.columns) == ["q05", "q25", "q50", "q75", "q95"]
    assert out.index.equals(rows.index)
    assert all(out[c].dtype == np.float64 for c in out.columns)
    assert (np.diff(out.to_numpy(), axis=1) >= 0).all()
    empty = conformal.predict_delay_quantiles(rows.iloc[0:0], calibrated)
    assert list(empty.columns) == list(out.columns) and empty.empty


def test_save_and_load_round_trip(calibrated, tmp_path):
    """A saved model loads back and predicts the same quantiles."""
    path = calibrated.save(tmp_path, "q_test", {"note": "test"})
    loaded = conformal.ConformalQuantiles.load(path)
    rows = synthetic([date(2026, 11, 9)], 40, seed=10)
    assert np.allclose(loaded.predict(rows), calibrated.predict(rows))
    assert loaded.adjustments == calibrated.adjustments


def point_model(best_iteration: int, params: dict | None = None) -> lgbm.PointModel:
    """A PointModel stub with only the fields the cap logic reads."""
    return lgbm.PointModel(None, {}, best_iteration, "", 0, 0, params or {})


def test_hit_cap_counts_early_stopping_that_never_triggered():
    """With 50-round early stopping and a 3000-round cap, a best iteration after 2950 means
    training ran to the cap (2999 is capped); 2950 or earlier means it stopped by itself."""
    assert point_model(3000).hit_cap and point_model(2999).hit_cap and point_model(2951).hit_cap
    assert not point_model(2950).hit_cap and not point_model(1171).hit_cap


def test_a_capped_quantile_model_is_refit_with_learning_rate_0_1(monkeypatch):
    """fit_quantile refits only a model that hit the cap, with learning rate 0.1."""
    calls = []

    def fake_fit(train, params):
        calls.append(params["learning_rate"])
        return point_model(2999 if len(calls) == 1 else 412, params)

    monkeypatch.setattr(qm.lgbm, "fit", fake_fit)
    model = qm.fit_quantile(pd.DataFrame(), 0.25)
    assert calls == [0.05, 0.1] and model.best_iteration == 412
    assert model.params["learning_rate"] == 0.1 and model.params["alpha"] == 0.25
    calls.clear()
    monkeypatch.setattr(qm.lgbm, "fit", lambda t, p: calls.append(p) or point_model(800, p))
    assert qm.fit_quantile(pd.DataFrame(), 0.5).best_iteration == 800 and len(calls) == 1


def test_tails_are_fitted_past_calibrated_q05_q95_and_saved_with_the_model(calibrated, tmp_path):
    """fit_tails keeps how far real delays went past each row's calibrated q95 and below its
    q05; the tails round-trip through save/load (and load_tails reads only the JSON)."""
    from transit.models import tails as tm

    rows = synthetic(CAL_DAYS, 2000, seed=2)
    model = conformal.ConformalQuantiles(
        calibrated.models, calibrated.adjustments, calibrated.n_calibration, "copy"
    )
    fitted = model.fit_tails(rows)
    q, y = model.predict(rows), rows["delay_s"].to_numpy(float)
    assert fitted.n_rows == len(rows)
    assert fitted.n_upper == int((y > q[:, 4]).sum()) > 0
    assert fitted.n_lower == int((y < q[:, 0]).sum()) > 0
    assert fitted.upper[-1] == pytest.approx((y - q[:, 4]).max())
    assert fitted.lower[-1] == pytest.approx((q[:, 0] - y).max())
    path = model.save(tmp_path, "q_tails", {})
    loaded = conformal.ConformalQuantiles.load(path)
    assert np.allclose(loaded.tails.upper, fitted.upper, atol=0.05)
    assert np.allclose(tm.load_tails(path).lower, fitted.lower, atol=0.05)
    old = calibrated.save(tmp_path, "q_no_tails", {})  # a model without tails loads as None
    assert conformal.ConformalQuantiles.load(old).tails is None and tm.load_tails(old) is None


# --- scripts/train_quantile.py: calibration never reads test or held_out_test -----------------

M1_TRAIN = [date(2026, 11, 17), date(2026, 11, 18)]
M1_TEST = date(2026, 11, 24)
FINAL_TRAIN = [date(2026, 11, 17), date(2026, 11, 18)]
CALIBRATION = date(2026, 11, 24)
HELD_OUT = date(2026, 11, 27)


def touch_labels(root: Path, *days: date) -> None:
    """Create empty labels files for the given dates (only their names are listed)."""
    folder = root / "labels"
    folder.mkdir(parents=True, exist_ok=True)
    for day in days:
        (folder / f"{day}.parquet").write_bytes(b"")


def spy(monkeypatch) -> dict:
    """Stub feature reads with synthetic rows; record days read and days used to calibrate."""
    seen = {"read": set(), "calibration": set()}

    def ensure(days, data_root):
        seen["read"].update(days)
        return []

    def read(features_dir, days):
        days = list(days)
        seen["read"].update(days)
        return synthetic(days, 300, seed=days[0].toordinal())

    real_calibrate = conformal.calibrate

    def calibrate(models, calibration, description):
        seen["calibration"].update(calibration["service_date"])
        return real_calibrate(models, calibration, description)

    monkeypatch.setattr(train_quantile, "ensure_features", ensure)
    monkeypatch.setattr(train_quantile, "read_features", read)
    monkeypatch.setattr(conformal, "calibrate", calibrate)
    return seen


def run(root: Path, *args: str) -> int:
    """Run train_quantile.main with --data-root root."""
    return train_quantile.main([*args, "--data-root", str(root)], root=REPO)


def test_milestone1_calibrates_on_the_train_tail_only(tmp_path, monkeypatch, capsys):
    """milestone1: calibration rows come from the last train day's tail, never the test day."""
    touch_labels(tmp_path, *M1_TRAIN, M1_TEST)
    seen = spy(monkeypatch)
    assert run(tmp_path, "--split", "milestone1") == 0
    assert seen["calibration"] and seen["calibration"] <= set(M1_TRAIN)
    assert M1_TEST not in seen["calibration"]
    out = capsys.readouterr().out
    assert "last 20% of train by scheduled time" in out
    record = json.loads((tmp_path / "models" / "quantile_milestone1_test.json").read_text())
    assert record["calibration_rule"] == "train_tail"
    assert set(record["intervals"]) == {"90%", "50%"}
    assert set(record["pinball_loss_s"]) == set(qm.QUANTILE_COLUMNS)
    assert len(list((tmp_path / "models").glob("quantile_milestone1_test_q*.txt"))) == 5


def test_smoke_calibrates_on_the_last_20_percent_of_train(tmp_path, monkeypatch):
    """smoke: one train day; calibration is its latest 20%, never the test day."""
    touch_labels(tmp_path, date(2026, 11, 12), date(2026, 11, 13))
    seen = spy(monkeypatch)
    assert run(tmp_path, "--split", "smoke") == 0
    assert seen["calibration"] == {date(2026, 11, 12)}


def test_final_without_flag_never_reads_held_out(tmp_path, monkeypatch, capsys):
    """final: calibrate on the calibration window's first half; held_out_test is never read."""
    touch_labels(tmp_path, *FINAL_TRAIN, CALIBRATION, HELD_OUT)
    seen = spy(monkeypatch)
    assert run(tmp_path, "--split", "final") == 0
    assert HELD_OUT not in seen["read"]
    assert seen["calibration"] == {CALIBRATION}
    out, err = capsys.readouterr()
    assert "first half of the calibration window" in out and "WARNING" not in out + err


def test_final_flag_calibrates_on_calibration_and_scores_held_out(tmp_path, monkeypatch, capsys):
    """final --final: held_out_test is scored (with the warning) but never used to calibrate."""
    touch_labels(tmp_path, *FINAL_TRAIN, CALIBRATION, HELD_OUT)
    seen = spy(monkeypatch)
    assert run(tmp_path, "--split", "final", "--final") == 0
    assert HELD_OUT in seen["read"]
    assert seen["calibration"] == {CALIBRATION}
    out, err = capsys.readouterr()
    assert "WARNING: --final scores on held_out_test" in out
    assert "WARNING: --final scores on held_out_test" in err


def test_final_fits_tails_on_the_whole_calibration_window(tmp_path, monkeypatch, capsys):
    """final: the delay tails use both halves of the calibration window (not train, not
    held_out_test), are printed, and are saved in the model JSON."""
    touch_labels(tmp_path, *FINAL_TRAIN, CALIBRATION, HELD_OUT)
    spy(monkeypatch)
    used = {}
    real = conformal.ConformalQuantiles.fit_tails

    def fit_tails(self, rows):
        used["days"], used["n"] = set(rows["service_date"]), len(rows)
        return real(self, rows)

    monkeypatch.setattr(conformal.ConformalQuantiles, "fit_tails", fit_tails)
    assert run(tmp_path, "--split", "final") == 0
    assert used == {"days": {CALIBRATION}, "n": 300}  # spy reads 300 synthetic rows per call
    assert "delay tails fitted on 300 calibration rows" in capsys.readouterr().out
    record = json.loads((tmp_path / "models" / "quantile_final_calibration.json").read_text())
    assert record["tail_exceedances"]["n_rows"] == 300
    assert len(record["tail_exceedances"]["upper_s"]) == 1001


def test_final_flag_without_calibration_labels_fails(tmp_path, monkeypatch, capsys):
    """final --final with no calibration-window labels stops instead of calibrating elsewhere."""
    touch_labels(tmp_path, *FINAL_TRAIN, HELD_OUT)
    spy(monkeypatch)
    assert run(tmp_path, "--split", "final", "--final") == 1
    assert "no labelled days in calibration" in capsys.readouterr().err


def test_report_lists_coverage_pinball_and_mae(tmp_path, monkeypatch, capsys):
    """The printed report has the interval table, pinball rows and the three MAEs."""
    touch_labels(tmp_path, *M1_TRAIN, M1_TEST)
    spy(monkeypatch)
    assert run(tmp_path, "--split", "milestone1") == 0
    out = capsys.readouterr().out
    assert "best iteration (of at most 3000): q05 " in out
    for text in ("coverage before", "width before (s)", "pinball before (s)", "q05", "q95"):
        assert text in out
    for text in ("median quantile model (q50)", "historical average", "LightGBM point (L1)"):
        assert text in out


def test_too_few_calibration_rows_fail_clearly(data_root, write_labels, capsys):
    """Real labels, but too few for a 90% calibration: exit 1 with the reason."""
    delays = {("T1", 1): 60, ("T1", 3): 120, ("T1", 7): 30, ("T2", 1): 0, ("T2", 2): 15}
    write_labels(data_root, date(2026, 11, 12), delays)
    write_labels(data_root, date(2026, 11, 13), delays)
    assert run(data_root, "--split", "smoke") == 1
    assert "too few" in capsys.readouterr().err
