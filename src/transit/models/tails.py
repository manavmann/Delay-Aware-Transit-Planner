"""Empirical delay tails beyond the calibrated 90% interval [q05, q95].

The quantile models give five points of each row's delay distribution. Between q05 and q95 the
Monte Carlo interpolates; beyond them a straight line with the end segment's slope is far too
thin, because real delays go much further past q95 than the q75-q95 slope suggests.

Instead, on calibration rows (never test or held-out rows) we record how far each real delay went
past its row's calibrated q95 (y - q95 for y > q95) and below its q05 (q05 - y for y < q05). Each
set is stored as its inverse CDF on a fixed grid of TAIL_POINTS levels (0 = smallest exceedance,
1 = largest).

The probability of each tail is also taken from the data, not the nominal 5%: p_upper is the
share of calibration rows above their q95 and p_lower the share below their q05 (on the real
calibration window about 7.4% and 3.3%: the calibrated 90% interval is lopsided). The Monte Carlo
therefore treats q05 as the p_lower quantile and q95 as the (1 - p_upper) quantile. A draw u above
1 - p_upper maps to q95 + upper((u - (1 - p_upper)) / p_upper), one below p_lower to
q05 - lower((p_lower - u) / p_lower). This is inverse-CDF sampling of the observed exceedances: a
draw in the tail lands on a real exceedance, and delay stays a non-decreasing function of u, so a
trip late at one stop stays late at its next stops. Each share is capped at MAX_TAIL_SHARE so
the five knots stay in order (q25 sits at 0.25).

The tails are saved in the quantile model's JSON (key "tail_exceedances") by
scripts/train_quantile.py and loaded with the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TAIL_LEVEL = 0.05  # nominal mass in each tail; used for a side with no exceedances
MAX_TAIL_SHARE = 0.2  # keeps q05 and q95 inside (0.2, 0.8) of the knots q25..q75
TAIL_POINTS = 1001
GRID = np.linspace(0.0, 1.0, TAIL_POINTS)
RECORD_KEY = "tail_exceedances"


def exceedances(y, q05, q95) -> tuple[np.ndarray, np.ndarray]:
    """Return (upper, lower) exceedances in seconds, both positive: y - q95 for rows with
    y > q95, and q05 - y for rows with y < q05."""
    y, q05, q95 = (np.asarray(a, dtype=np.float64) for a in (y, q05, q95))
    above, below = y > q95, y < q05
    return y[above] - q95[above], q05[below] - y[below]


def inverse_cdf(values: np.ndarray) -> np.ndarray | None:
    """Return the empirical quantiles of values at GRID (None for no values)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    return np.quantile(values, GRID)


@dataclass
class TailExceedances:
    """Inverse CDFs (seconds at GRID) of the exceedances above q95 and below q05.

    A side is None when no calibration row went past that end; the Monte Carlo then falls back to
    linear extrapolation on that side, with the nominal TAIL_LEVEL. p_upper and p_lower are the
    observed shares of rows past each end (n_upper / n_rows and n_lower / n_rows when not given).
    """

    upper: np.ndarray | None
    lower: np.ndarray | None
    n_rows: int
    n_upper: int
    n_lower: int
    p_upper: float | None = field(default=None)
    p_lower: float | None = field(default=None)

    def __post_init__(self) -> None:
        """Derive the observed tail shares from the counts when they are not given."""
        if self.p_upper is None:
            self.p_upper = self.n_upper / self.n_rows if self.n_rows else 0.0
        if self.p_lower is None:
            self.p_lower = self.n_lower / self.n_rows if self.n_rows else 0.0

    @property
    def upper_level(self) -> float:
        """Probability mass the Monte Carlo puts above q95: the observed share (capped at
        MAX_TAIL_SHARE), or TAIL_LEVEL when there are no upper exceedances."""
        if self.upper is None or self.p_upper <= 0:
            return TAIL_LEVEL
        return min(float(self.p_upper), MAX_TAIL_SHARE)

    @property
    def lower_level(self) -> float:
        """Probability mass the Monte Carlo puts below q05 (as upper_level, for the low end)."""
        if self.lower is None or self.p_lower <= 0:
            return TAIL_LEVEL
        return min(float(self.p_lower), MAX_TAIL_SHARE)

    def upper_at(self, v) -> np.ndarray:
        """Return the upper exceedance at tail position v in [0, 1] (0 = just past q95)."""
        return np.interp(np.asarray(v, dtype=np.float64), GRID, self.upper)

    def lower_at(self, v) -> np.ndarray:
        """Return the lower exceedance at tail position v in [0, 1] (0 = just below q05)."""
        return np.interp(np.asarray(v, dtype=np.float64), GRID, self.lower)

    def summary(self) -> dict:
        """Return counts, shares and a few quantiles (s) of each side, for printing."""
        out = {"n_rows": self.n_rows}
        sides = (("upper", self.upper, self.n_upper), ("lower", self.lower, self.n_lower))
        for side, values, n in sides:
            share = self.p_upper if side == "upper" else self.p_lower
            out[side] = {"n": n, "share": share}
            if values is not None:
                for p in (0.5, 0.9, 0.99):
                    out[side][f"p{round(p * 100):02d}"] = float(np.interp(p, GRID, values))
        return out

    def to_record(self) -> dict:
        """Return a JSON-ready record (values rounded to 0.1 s)."""

        def side(values):
            return None if values is None else [round(float(v), 1) for v in values]

        return {
            "points": TAIL_POINTS,
            "n_rows": self.n_rows,
            "n_upper": self.n_upper,
            "n_lower": self.n_lower,
            "p_upper": self.p_upper,
            "p_lower": self.p_lower,
            "upper_s": side(self.upper),
            "lower_s": side(self.lower),
        }

    @classmethod
    def from_record(cls, record: dict) -> TailExceedances:
        """Rebuild from to_record() output; raises ValueError for another grid size."""
        if int(record["points"]) != TAIL_POINTS:
            raise ValueError(f"tail grid has {record['points']} points, expected {TAIL_POINTS}")

        def side(values):
            return None if values is None else np.asarray(values, dtype=np.float64)

        return cls(
            side(record["upper_s"]),
            side(record["lower_s"]),
            int(record["n_rows"]),
            int(record["n_upper"]),
            int(record["n_lower"]),
            record.get("p_upper"),
            record.get("p_lower"),
        )


def fit_tails(y, quantiles) -> TailExceedances:
    """Return the tails of real delays y past their rows' calibrated quantiles (n, 5)."""
    q = np.asarray(quantiles, dtype=np.float64)
    upper, lower = exceedances(y, q[:, 0], q[:, -1])
    return TailExceedances(inverse_cdf(upper), inverse_cdf(lower), len(q), len(upper), len(lower))


def load_tails(model_json: Path) -> TailExceedances | None:
    """Return the tails saved in a quantile model's JSON, or None if it has none (older model)."""
    record = json.loads(Path(model_json).read_text(encoding="utf-8"))
    tails = record.get(RECORD_KEY)
    return None if tails is None else TailExceedances.from_record(tails)
