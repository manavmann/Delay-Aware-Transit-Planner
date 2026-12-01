"""Metrics of the evaluation harness: planner comparison and calibration of p_on_time.

Input is the rows of replay.evaluate_request (one per request and planner). For each planner:

- n_requests; pct_unreplayable: share of requests with no replay (a needed label missing, or no
  itinerary found);
- on_time_rate: share of replayable requests arriving by the deadline (never arriving = late);
- missed_transfers_per_trip: missed connections (ride legs after the first whose planned vehicle
  had left) per replayable request; missed_first_rate: share missing the first vehicle;
- mean / median slack (deadline - actual arrival, minutes; negative = late) and median travel
  time (actual arrival - requested departure, minutes), over requests that arrived;
  n_never_arrived counts the rest.

compare() reports these on each planner's own replayable requests, and on the common subset
replayable by every planner (a fairer head-to-head: the planners are then judged on the same
trips).

calibration_bins() groups the risk-aware planner's predicted p_on_time into bins and compares the
mean prediction with the observed on-time rate in each.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CALIBRATION_EDGES = (0.0, 0.5, 0.7, 0.9, 0.97, 1.0)


def planner_metrics(rows: pd.DataFrame) -> dict:
    """Return the metrics of one planner's rows (see the module docstring)."""
    n = len(rows)
    ok = rows[rows["replayable"].astype(bool)]
    arrived = ok[np.isfinite(ok["arrival_s"].astype(float))]
    m = len(ok)

    def minutes(series: pd.Series, how: str) -> float:
        return float(getattr(series.astype(float), how)() / 60) if len(series) else float("nan")

    return {
        "n_requests": n,
        "n_replayable": m,
        "pct_unreplayable": 100.0 * (n - m) / n if n else float("nan"),
        "on_time_rate": float(ok["on_time"].astype(bool).mean()) if m else float("nan"),
        "missed_transfers_per_trip": (
            float(ok["missed_transfers"].astype(float).mean()) if m else float("nan")
        ),
        "missed_first_rate": float(ok["missed_first"].astype(bool).mean()) if m else float("nan"),
        "mean_slack_min": minutes(arrived["slack_s"], "mean"),
        "median_slack_min": minutes(arrived["slack_s"], "median"),
        "median_travel_min": minutes(arrived["travel_s"], "median"),
        "n_never_arrived": int(ok["never_arrived"].astype(bool).sum()),
    }


def common_requests(rows: pd.DataFrame) -> set:
    """Return the request ids replayable by every planner present in rows."""
    planners = rows["planner"].nunique()
    ok = rows[rows["replayable"].astype(bool)].groupby("request_id")["planner"].nunique()
    return set(ok[ok == planners].index)


def compare(rows: pd.DataFrame, planners: tuple[str, ...]) -> pd.DataFrame:
    """Return one row of metrics per planner and subset ("own replayable", "common subset")."""
    common = common_requests(rows)
    out = []
    for subset, part in (
        ("own replayable", rows),
        ("common subset", rows[rows["request_id"].isin(common)]),
    ):
        for planner in planners:
            out.append(
                {
                    "subset": subset,
                    "planner": planner,
                    **planner_metrics(part[part["planner"] == planner]),
                }
            )
    return pd.DataFrame(out)


def calibration_bins(p, on_time, edges=CALIBRATION_EDGES) -> pd.DataFrame:
    """Return per bin [lo, hi) (the last bin includes 1.0): n, mean predicted p_on_time, observed
    on-time rate and observed minus predicted. Empty bins have NaN rates."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(on_time, dtype=bool)
    edges = np.asarray(edges, dtype=np.float64)
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        inside = which == i
        n = int(inside.sum())
        predicted = float(p[inside].mean()) if n else float("nan")
        observed = float(y[inside].mean()) if n else float("nan")
        rows.append(
            {
                "bin": f"{edges[i]:.2f}-{edges[i + 1]:.2f}",
                "n": n,
                "mean_predicted": predicted,
                "observed_on_time": observed,
                "gap": observed - predicted if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def brier_score(p, on_time) -> float:
    """Return the mean squared error of predicted p_on_time against the 0/1 outcome."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(on_time, dtype=np.float64)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


# Reference palette (light report surface): one series, a gray reference line, text inks.
SERIES = "#257de0"
REFERENCE = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def plot_calibration(table: pd.DataFrame, path: Path, title: str) -> Path:
    """Save a reliability diagram: mean predicted p_on_time (x) against the observed on-time
    rate (y) per non-empty bin, with the bin's n beside each point and the diagonal of perfect
    calibration."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(6.0, 5.4), dpi=150)
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    # Above the diagonal at the low end, where the series (usually at or below it) is not drawn.
    ax.text(0.06, 0.13, "perfectly calibrated", color=TEXT_2, fontsize=9, rotation=40)
    shown = table[table["n"] > 0]
    ax.plot(
        shown["mean_predicted"],
        shown["observed_on_time"],
        color=SERIES,
        linewidth=2,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=2,
        zorder=3,
    )
    for _, r in shown.iterrows():
        ax.annotate(
            f"n={int(r['n'])}",
            (r["mean_predicted"], r["observed_on_time"]),
            textcoords="offset points",
            xytext=(8, 6) if r["observed_on_time"] < 0.1 else (8, -12),  # clear of the x axis
            fontsize=9,
            color=TEXT,
        )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("predicted P(on time), bin mean", color=TEXT)
    ax.set_ylabel("observed on-time rate", color=TEXT)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path
