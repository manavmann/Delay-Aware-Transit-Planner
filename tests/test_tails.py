"""Tests for the empirical delay tails (src/transit/models/tails.py) and how the Monte Carlo
samples from them (quantile_delay in src/transit/decision/montecarlo.py)."""

import json

import numpy as np
import pytest

from transit.decision import montecarlo as mc
from transit.models import tails as tm

CURVE = np.array([-60.0, 0.0, 60.0, 120.0, 300.0])


def make_tails(upper, lower, p_upper=0.05, p_lower=0.05):
    """TailExceedances from raw exceedances (None for a side with none) with given tail shares
    (default the nominal 5%, so the knots sit at 0.05 and 0.95)."""
    up = None if upper is None else tm.inverse_cdf(np.asarray(upper, float))
    lo = None if lower is None else tm.inverse_cdf(np.asarray(lower, float))
    n_up, n_lo = (0 if x is None else len(x) for x in (upper, lower))
    return tm.TailExceedances(up, lo, 1000, n_up, n_lo, p_upper, p_lower)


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


# --- tail probabilities from data ------------------------------------------------------------


def test_tail_shares_are_the_observed_shares_and_round_trip():
    """fit_tails stores the share of rows above q95 and below q05; they survive to_record /
    from_record; a record without them (older model) derives them from the counts."""
    q = np.tile(CURVE, (10, 1))
    y = np.array([400.0, 500.0, 900.0, -100.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    t = tm.fit_tails(y, q)
    assert (t.p_upper, t.p_lower) == (0.3, 0.1)
    record = json.loads(json.dumps(t.to_record()))
    assert (record["p_upper"], record["p_lower"]) == (0.3, 0.1)
    back = tm.TailExceedances.from_record(record)
    assert (back.p_upper, back.p_lower) == (0.3, 0.1)
    del record["p_upper"], record["p_lower"]
    older = tm.TailExceedances.from_record(record)
    assert (older.p_upper, older.p_lower) == (0.3, 0.1)
    assert t.summary()["upper"]["share"] == 0.3


def test_tail_levels_use_the_shares_capped_and_nominal_without_exceedances():
    """The Monte Carlo tail masses are the observed shares, capped at MAX_TAIL_SHARE; a side
    with no exceedances keeps the nominal 5%."""
    t = make_tails(upper=[60.0], lower=[30.0], p_upper=0.074, p_lower=0.033)
    assert (t.upper_level, t.lower_level) == (0.074, 0.033)
    capped = make_tails(upper=[60.0], lower=None, p_upper=0.6, p_lower=0.0)
    assert capped.upper_level == tm.MAX_TAIL_SHARE and capped.lower_level == tm.TAIL_LEVEL


def test_q95_and_q05_sit_at_the_observed_tail_shares():
    """With 7.4% of delays above q95 and 3.3% below q05, q95 is the 92.6th percentile and q05 the
    3.3rd: the curve reaches q95 at u = 0.926 and q05 at u = 0.033, and 7.4% of uniform draws
    land in the upper tail (3.3% in the lower one)."""
    t = make_tails(upper=[600.0], lower=[30.0], p_upper=0.074, p_lower=0.033)
    got = mc.quantile_delay(np.array([0.926, 0.033, 0.25, 0.75]), CURVE, t)
    assert got == pytest.approx([300, -60, 0, 120])
    between = mc.quantile_delay(np.array([(0.75 + 0.926) / 2]), CURVE, t)[0]
    assert between == pytest.approx(210)  # halfway from q75 to q95
    u = np.random.default_rng(1).random(200_000)
    d = mc.quantile_delay(u, CURVE, t)
    assert (d == 900).mean() == pytest.approx(0.074, abs=0.002)
    assert (d == -90).mean() == pytest.approx(0.033, abs=0.002)
    assert (np.diff(mc.quantile_delay(np.linspace(0, 1, 5001), CURVE, t)) >= 0).all()
