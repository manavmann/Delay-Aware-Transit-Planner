"""Tests for the empirical delay tails (src/transit/models/tails.py) and how the Monte Carlo
samples from them (quantile_delay in src/transit/decision/montecarlo.py)."""

import json

import numpy as np
import pytest

from transit.decision import montecarlo as mc
from transit.models import tails as tm

CURVE = np.array([-60.0, 0.0, 60.0, 120.0, 300.0])


def make_tails(upper, lower, n_rows=100):
    """TailExceedances from raw exceedances (None for a side with none)."""
    up = None if upper is None else tm.inverse_cdf(np.asarray(upper, float))
    lo = None if lower is None else tm.inverse_cdf(np.asarray(lower, float))
    return tm.TailExceedances(
        up, lo, n_rows, 0 if upper is None else len(upper), 0 if lower is None else len(lower)
    )


def test_exceedances_by_hand():
    """Only rows past q95 (or below q05) count, as positive distances; rows inside do not."""
    y = np.array([100.0, 400.0, -200.0, 0.0, 350.0])
    q05 = np.full(5, -100.0)
    q95 = np.array([300.0, 300.0, 300.0, 300.0, 350.0])
    upper, lower = tm.exceedances(y, q05, q95)
    assert upper.tolist() == [100.0]  # 350 equals its q95, so it is not past it
    assert lower.tolist() == [100.0]


def test_fit_tails_inverse_cdf_and_record_round_trip(tmp_path):
    """The grid runs from the smallest to the largest exceedance; a side with none is None;
    to_record/from_record and load_tails give back the same tails."""
    q = np.tile(CURVE, (6, 1))
    y = np.array([310.0, 400.0, 1300.0, 0.0, 50.0, 100.0])  # 3 rows past q95=300, none below
    t = tm.fit_tails(y, q)
    assert (t.n_rows, t.n_upper, t.n_lower) == (6, 3, 0)
    assert t.upper[0] == pytest.approx(10) and t.upper[-1] == pytest.approx(1000)
    assert t.upper_at(0.5) == pytest.approx(100)  # median of 10, 100, 1000
    assert t.lower is None
    back = tm.TailExceedances.from_record(json.loads(json.dumps(t.to_record())))
    assert np.allclose(back.upper, t.upper, atol=0.05) and back.lower is None
    model = tmp_path / "m.json"
    model.write_text(json.dumps({tm.RECORD_KEY: t.to_record()}))
    assert np.allclose(tm.load_tails(model).upper, t.upper, atol=0.05)
    with pytest.raises(ValueError):
        tm.TailExceedances.from_record({**t.to_record(), "points": 11})


def test_draws_in_the_tail_land_on_real_exceedances():
    """Above q95 the delay is q95 + an observed exceedance (inverse CDF at the tail position),
    below q05 it is q05 - one; inside [q05, q95] nothing changes."""
    t = make_tails(upper=[600.0] * 10, lower=[30.0] * 10)
    u = np.array([0.5, 0.95, 0.96, 0.999, 0.05, 0.04, 0.001])
    got = mc.quantile_delay(u, CURVE, t)
    assert got[:2] == pytest.approx([60, 300])
    assert got[2:4] == pytest.approx([900, 900])  # every exceedance was 600 s
    assert got[4] == pytest.approx(-60)
    assert got[5:] == pytest.approx([-90, -90])
    spread = make_tails(upper=np.arange(0.0, 1001.0), lower=None)
    assert mc.quantile_delay(np.array([0.975]), CURVE, spread)[0] == pytest.approx(300 + 500)


def test_tail_sampling_reaches_much_further_than_linear_extrapolation():
    """With heavy real tails the 99th percentile delay is far beyond the linear one, and the
    curve stays non-decreasing in u (so a late bus stays late at its next stops)."""
    t = make_tails(upper=np.linspace(0, 1800, 200), lower=np.linspace(0, 120, 200))
    u = np.linspace(0, 1, 2001)
    heavy, linear = mc.quantile_delay(u, CURVE, t), mc.quantile_delay(u, CURVE)
    assert (np.diff(heavy) >= 0).all()
    p99 = np.searchsorted(u, 0.99)
    assert heavy[p99] > linear[p99] + 600
    assert heavy[-1] == pytest.approx(300 + 1800)


def test_side_without_exceedances_falls_back_to_linear_and_clipping_still_applies():
    """No lower exceedances: below q05 is the old linear extension. Huge exceedances are
    clipped to the label range."""
    t = make_tails(upper=[10_000.0], lower=None)
    u = np.array([0.01, 0.999])
    got = mc.quantile_delay(u, CURVE, t)
    assert got[0] == pytest.approx(mc.quantile_delay(u[:1], CURVE)[0])
    assert got[1] == mc.MAX_DELAY_S
