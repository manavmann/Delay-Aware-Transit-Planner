"""Print label diagnostics for one service date (reads files only, writes nothing).

Run from the repo root:
    python scripts/diagnose_labels.py --date 2026-11-13 --data-root DIR

Reads DIR/labels/<date>.parquet, the trip_updates and vehicle_positions parts in DIR/parsed and
the static GTFS in effect that day (DIR/static). --data-root defaults to the repo's data/ folder.
Sections:
  1. delay_s exactly 0, and a 15 s histogram from -300 to +300 s
  2. where the zeros are (trip origin, timepoints, trips with no vehicle yet), label_age_s
  3. the vehicle-position feed: status mix, spacing of vehicle timestamps, staleness
  4. signed observed_arrival_utc - vp_arrival_utc, overall and by label_age_s bucket
  5. the vehicle-position bracket each arrival must fall in
  6. label_age_s and poll spacing
  7. three ways to set observed_arrival_utc (A current, B, C), compared on the bracket

The bracket: the bus has not reached a stop while it is in transit to (or stopped at) an earlier
stop, so the last such vehicle timestamp is a lower bound; vp_arrival_utc (first position at or
past the stop) is an upper bound. "Loose" lower bounds also count positions in transit to the
stop itself, which the bus may already be standing at when the feed never reports STOPPED_AT.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from transit.gtfs.static import latest_version
from transit.labels.reconstruct import load_polls
from transit.logger import poll

EPOCH = pd.Timestamp(0, tz="UTC")
AGE_BUCKETS = ([-np.inf, 0, 30, 60, 150, np.inf], ["<0", "0-30", "30-60", "60-150", "150+"])
FIRST_POLL_SLACK_MS = 30_000  # vehicle_positions parts are written a second or so after trips
VP_WINDOW_MS = 3_600_000  # same window reconstruct uses to keep other days' trip_ids out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --date (service date) and the optional --data-root."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="folder holding labels/, parsed/ and static/ (default: the repo's data/ folder)",
    )
    return parser.parse_args(argv)


def to_ms(values) -> np.ndarray:
    """Return timestamps as float UTC milliseconds (NaN where missing)."""
    stamps = pd.to_datetime(pd.Series(values), utc=True)
    return (stamps - EPOCH).dt.total_seconds().to_numpy("float64") * 1000


def describe(values) -> str:
    """Return 'n=..  median ..  p10 ..  p90 ..' for the non-missing values."""
    s = pd.Series(values, dtype="float64").dropna()
    if s.empty:
        return "n=0"
    return (
        f"n={len(s):,}  median {s.median():.0f}  p10 {s.quantile(0.1):.0f}  "
        f"p90 {s.quantile(0.9):.0f}"
    )


def pct(mask) -> str:
    """Return the share of True values as a percentage string ('n/a' when empty)."""
    mask = np.asarray(mask, dtype=bool)
    return f"{100 * mask.mean():.1f}%" if mask.size else "n/a"


def delay_histogram(delay, lo: int = -300, hi: int = 300, step: int = 15) -> pd.DataFrame:
    """Return rows and % of all rows per [lo, lo + step) bin from lo to hi."""
    delay = pd.Series(delay, dtype="float64")
    edges = np.arange(lo, hi + step, step)
    counts = pd.cut(delay, edges, right=False).value_counts().sort_index().to_numpy()
    return pd.DataFrame(
        {"lo": edges[:-1], "hi": edges[1:], "rows": counts, "pct": 100 * counts / len(delay)}
    )


def load_static(static_dir: Path, service_date: date) -> pd.DataFrame:
    """Return trip_id, stop_sequence, timepoint (NaN if absent) and is_origin from stop_times."""
    zip_path = latest_version(static_dir, service_date)
    if zip_path is None:
        raise FileNotFoundError(f"no static GTFS saved on or before {service_date} in {static_dir}")
    wanted = {"trip_id", "stop_sequence", "timepoint"}
    with zipfile.ZipFile(zip_path) as archive, archive.open("stop_times.txt") as f:
        st = pd.read_csv(f, dtype=str, usecols=lambda c: c.strip() in wanted)
    st.columns = [c.strip() for c in st.columns]
    st = st.dropna(subset=["trip_id", "stop_sequence"])
    st["stop_sequence"] = st["stop_sequence"].astype("int64")
    st["timepoint"] = pd.to_numeric(st.get("timepoint"), errors="coerce")
    st["is_origin"] = st["stop_sequence"] == st.groupby("trip_id")["stop_sequence"].transform("min")
    return st[["trip_id", "stop_sequence", "timepoint", "is_origin"]]


def load_feeds(
    parsed_dir: Path, service_date: date
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Return (trip_updates rows for the date, every trip_updates poll time, vehicle positions).

    Times are float UTC ms. Trip updates keep only rows with this start_date and a stop_sequence;
    vehicle positions get obs_ms (vehicle timestamp, else poll time).
    """
    tu = load_polls(parsed_dir, service_date, "trip_updates").to_pandas()
    vp = load_polls(parsed_dir, service_date, "vehicle_positions").to_pandas()
    for frame, cols in (
        (tu, ("poll_time_utc", "predicted_arrival_utc")),
        (vp, ("poll_time_utc", "timestamp_utc")),
    ):
        for col in cols:
            frame[col] = to_ms(frame[col]) if len(frame) else frame[col].astype("float64")
    poll_ms = np.unique(tu["poll_time_utc"].to_numpy("float64"))
    tu = tu[(tu["start_date"] == service_date.strftime("%Y%m%d")) & tu["stop_sequence"].notna()]
    tu = tu.assign(stop_sequence=tu["stop_sequence"].astype("int64"))
    vp = vp[vp["trip_id"].notna() & vp["current_stop_sequence"].notna()]
    vp = vp.assign(obs_ms=vp["timestamp_utc"].fillna(vp["poll_time_utc"]))
    return tu, poll_ms, vp


def load_labels(labels_dir: Path, service_date: date) -> pd.DataFrame:
    """Return the labels file with sched_ms, obs_ms and vp_ms (float UTC ms) added."""
    lab = pd.read_parquet(Path(labels_dir) / f"{service_date.isoformat()}.parquet")
    lab["sched_ms"] = to_ms(lab["scheduled_arrival_utc"])
    lab["obs_ms"] = to_ms(lab["observed_arrival_utc"])
    lab["vp_ms"] = to_ms(lab["vp_arrival_utc"])
    return lab.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)


def last_listings(tu: pd.DataFrame, poll_ms: np.ndarray) -> pd.DataFrame:
    """Return per (trip_id, stop_sequence) the last poll listing the stop and the one after.

    Columns: last_poll_ms, pred_ms (prediction at that poll), prev_pred_ms (prediction at the
    listing before it, NaN if none), next_poll_ms (first poll after it, NaN if none).
    """
    tu = tu.sort_values(["trip_id", "stop_sequence", "poll_time_utc"], kind="stable")
    tu = tu.assign(
        prev_pred_ms=tu.groupby(["trip_id", "stop_sequence"])["predicted_arrival_utc"].shift(1)
    )
    last = tu.groupby(["trip_id", "stop_sequence"], sort=False).tail(1)
    out = pd.DataFrame(
        {
            "trip_id": last["trip_id"].to_numpy(),
            "stop_sequence": last["stop_sequence"].to_numpy(),
            "last_poll_ms": last["poll_time_utc"].to_numpy("float64"),
            "pred_ms": last["predicted_arrival_utc"].to_numpy("float64"),
            "prev_pred_ms": last["prev_pred_ms"].to_numpy("float64"),
        }
    )
    idx = np.searchsorted(poll_ms, out["last_poll_ms"].to_numpy(), side="right")
    nxt = np.full(len(out), np.nan)
    ok = idx < len(poll_ms)
    nxt[ok] = poll_ms[idx[ok]]
    out["next_poll_ms"] = nxt
    return out


def estimators(lab: pd.DataFrame, listings: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return observed-arrival candidates (UTC ms) per label row.

    A: the current label (last listed prediction).
    B: max(A, poll time of the last listing).
    C: if A is before the last listing's poll, the midpoint of that poll and the next poll (the
       first one without the stop); otherwise A.
    Rows not labelled from a trip update, or with no next poll, keep A in B and C as noted.
    """
    m = lab[["trip_id", "stop_sequence"]].merge(
        listings, on=["trip_id", "stop_sequence"], how="left"
    )
    a = lab["obs_ms"].to_numpy("float64")
    last = m["last_poll_ms"].to_numpy("float64")
    nxt = m["next_poll_ms"].to_numpy("float64")
    usable = (lab["label_source"].to_numpy() == "trip_update") & ~np.isnan(last)
    b = np.where(usable, np.fmax(a, last), a)
    stale = usable & (a < last) & ~np.isnan(nxt)
    c = np.where(stale, (last + nxt) / 2, a)
    return {"A": a, "B": b, "C": c}


def vp_bounds(lab: pd.DataFrame, vp: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (strict, loose) lower bounds in UTC ms on each row's true arrival (NaN if none).

    strict: last vehicle timestamp while in transit to / stopped at an earlier stop.
    loose: last timestamp before vp_arrival_utc's rule says at-or-past, i.e. it also counts
    IN_TRANSIT_TO this stop. Positions are taken in poll order with the furthest stop so far.
    """
    strict = np.full(len(lab), np.nan)
    loose = np.full(len(lab), np.nan)
    if vp.empty or lab.empty:
        return strict, loose
    # trip_ids repeat every service day and the two UTC folders hold parts of two of them, so
    # only positions within VP_WINDOW_MS of the trip's scheduled times belong to this run.
    span = lab.groupby("trip_id")["sched_ms"].agg(["min", "max"])
    vp = vp.join(span, on="trip_id", how="inner")
    vp = vp[
        (vp["obs_ms"] >= vp["min"] - VP_WINDOW_MS) & (vp["obs_ms"] <= vp["max"] + VP_WINDOW_MS)
    ].drop(columns=["min", "max"])
    if vp.empty:
        return strict, loose
    vp = vp.sort_values(["trip_id", "poll_time_utc"])
    seq = vp["current_stop_sequence"].to_numpy("float64")
    at_stop = vp["current_status"].to_numpy() == "STOPPED_AT"
    vp = vp.assign(furthest=seq, reached=np.where(at_stop, seq, seq - 0.5))
    vp["furthest"] = vp.groupby("trip_id")["furthest"].cummax()
    vp["reached"] = vp.groupby("trip_id")["reached"].cummax()
    by_trip = {
        trip: (
            g["furthest"].to_numpy("float64"),
            g["reached"].to_numpy("float64"),
            g["obs_ms"].to_numpy("float64"),
        )
        for trip, g in vp.groupby("trip_id", sort=False)
    }
    label_seq = lab["stop_sequence"].to_numpy("float64")
    for trip, idx in lab.groupby("trip_id", sort=False).indices.items():
        if trip not in by_trip:
            continue
        furthest, reached, obs = by_trip[trip]
        for out, key in ((strict, furthest), (loose, reached)):
            pos = np.searchsorted(key, label_seq[idx], side="left") - 1
            ok = pos >= 0
            out[idx[ok]] = obs[pos[ok]]
    return strict, loose


def estimator_table(
    lab: pd.DataFrame, est: dict[str, np.ndarray], lower: np.ndarray, rows=None
) -> pd.DataFrame:
    """Return per estimator: median delay, % exactly 0, % > 3 min late, signed diff to
    vp_arrival_utc (median, p10, p90) and % outside the bracket [lower, vp_arrival_utc].

    rows optionally restricts to a boolean mask.
    """
    mask = np.ones(len(lab), dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    sched = lab["sched_ms"].to_numpy("float64")[mask]
    upper = lab["vp_ms"].to_numpy("float64")[mask]
    low = lower[mask]
    both = ~np.isnan(low) & ~np.isnan(upper)
    out = {}
    for name, values in est.items():
        v = values[mask]
        delay = np.round((v - sched) / 1000)
        diff = pd.Series((v - upper) / 1000).dropna()
        out[name] = {
            "rows": int(mask.sum()),
            "median_delay": float(np.median(delay)) if len(delay) else np.nan,
            "pct_zero": 100 * float(np.mean(delay == 0)) if len(delay) else np.nan,
            "pct_late3": 100 * float(np.mean(delay > 180)) if len(delay) else np.nan,
            "vp_diff_median": diff.median(),
            "vp_diff_p10": diff.quantile(0.1),
            "vp_diff_p90": diff.quantile(0.9),
            "pct_too_early": 100 * float(np.mean(v[both] <= low[both])) if both.any() else np.nan,
            "pct_too_late": 100 * float(np.mean(v[both] > upper[both])) if both.any() else np.nan,
        }
    table = pd.DataFrame(out).T
    table["rows"] = table["rows"].astype(int)
    return table


def no_vp_at_first_poll(tu: pd.DataFrame, vp: pd.DataFrame) -> set[str]:
    """Return trip_ids with no vehicle position at (or within an hour before) their first poll."""
    first = tu.groupby("trip_id")["poll_time_utc"].min().rename("first_ms")
    j = vp.merge(first, left_on="trip_id", right_index=True)
    seen = j[
        (j["poll_time_utc"] >= j["first_ms"] - VP_WINDOW_MS)
        & (j["poll_time_utc"] <= j["first_ms"] + FIRST_POLL_SLACK_MS)
    ]
    return set(first.index) - set(seen["trip_id"])


def report(lab: pd.DataFrame, tu: pd.DataFrame, poll_ms, vp: pd.DataFrame, st) -> list[str]:
    """Return every diagnostics section as printable lines."""
    out: list[str] = []
    d = lab["delay_s"]
    zero = (d == 0).to_numpy()
    out.append(f"labels {len(lab):,}   label_source {lab['label_source'].value_counts().to_dict()}")

    out.append("\n=== 1. delay_s exactly 0")
    out.append(
        f"  {int(zero.sum()):,} of {len(lab):,} = {pct(zero)}   exactly +1 s "
        f"{pct(d == 1)}   -1 s {pct(d == -1)}"
    )
    out.append(f"  below -300: {(d < -300).sum():,}   at/above +300: {(d >= 300).sum():,}")
    for _, r in delay_histogram(d).iterrows():
        bar = "#" * int(round(2 * r["pct"]))
        out.append(
            f"  [{int(r['lo']):>4},{int(r['hi']):>4}) {int(r['rows']):>7,} "
            f"{r['pct']:>5.1f}% {bar}"
        )

    out.append("\n=== 2. where the zeros are")
    lab = lab.merge(st, on=["trip_id", "stop_sequence"], how="left")
    no_vp = lab["trip_id"].isin(no_vp_at_first_poll(tu, vp)).to_numpy()
    origin = lab["is_origin"].fillna(False).to_numpy(bool)
    timepoint = (lab["timepoint"] == 1).to_numpy()
    for name, flag in (
        ("trip had no vehicle position at its first poll", no_vp),
        ("trip origin (should be 0 after trip_origin)", origin),
        ("timepoint stop (timepoint=1)", timepoint),
    ):
        out.append(
            f"  {name}: zero rows {pct(flag[zero])}  other rows {pct(flag[~zero])}  "
            f"P(0 | flag) {pct(zero[flag])}  P(0 | not) {pct(zero[~flag])}"
        )
    nxt = lab.groupby("trip_id")["delay_s"].shift(-1)
    prv = lab.groupby("trip_id")["delay_s"].shift(1)
    out.append("  zero rows: previous stop delay " + describe(prv[zero]))
    out.append("  zero rows: next stop delay     " + describe(nxt[zero]))
    out.append("  label_age_s zero rows  " + describe(lab.loc[zero, "label_age_s"]))
    out.append("  label_age_s other rows " + describe(lab.loc[~zero, "label_age_s"]))

    out.append("\n=== 3. vehicle-position feed")
    out.append(f"  current_status {vp['current_status'].value_counts(dropna=False).to_dict()}")
    stamped = vp.dropna(subset=["timestamp_utc"])
    distinct = stamped.drop_duplicates(["vehicle_id", "timestamp_utc"]).sort_values(
        ["vehicle_id", "timestamp_utc"]
    )
    spacing = distinct.groupby("vehicle_id")["timestamp_utc"].diff() / 1000
    out.append("  seconds between distinct vehicle timestamps " + describe(spacing))
    out.append(
        "  staleness poll - vehicle timestamp (s)      "
        + describe((stamped["poll_time_utc"] - stamped["timestamp_utc"]) / 1000)
    )

    out.append("\n=== 4. signed observed_arrival_utc - vp_arrival_utc (s)")
    diff = (lab["obs_ms"] - lab["vp_ms"]) / 1000
    has = diff.notna()
    out.append(
        "  all     " + describe(diff) + f"   |diff| median {diff.abs().median():.0f}"
        f"   observed before vp {pct((diff[has] < 0).to_numpy())}"
    )
    bucket = pd.cut(lab["label_age_s"], AGE_BUCKETS[0], right=False, labels=AGE_BUCKETS[1])
    for name in AGE_BUCKETS[1]:
        out.append(f"  age {name:<7}" + describe(diff[bucket == name]))

    out.append("\n=== 5. vehicle-position bracket (lower bound, vp_arrival_utc]")
    strict, loose = vp_bounds(lab, vp)
    for name, low in (("strict", strict), ("loose", loose)):
        both = ~np.isnan(low) & lab["vp_ms"].notna().to_numpy()
        obs, up = lab["obs_ms"].to_numpy()[both], lab["vp_ms"].to_numpy()[both]
        lo = low[both]
        out.append(f"  {name:<6} n={int(both.sum()):,}  width {describe((up - lo) / 1000)}")
        out.append(
            f"         label before bracket {pct(obs <= lo)}  inside "
            f"{pct((obs > lo) & (obs <= up))}  after {pct(obs > up)}"
        )

    out.append("\n=== 6. label_age_s and polling")
    age = lab["label_age_s"]
    out.append(
        "  label_age_s " + describe(age) + f"   <0 {pct(age < 0)}  0-150 "
        f"{pct(age.between(0, 150))}  >150 {pct(age > 150)}"
    )
    out.append("  trip_updates poll spacing (s) " + describe(np.diff(poll_ms) / 1000))

    out.append("\n=== 7. observed_arrival_utc estimators (bracket uses the strict lower bound)")
    listings = last_listings(tu, poll_ms)
    est = estimators(lab, listings)
    neg = (age < 0).to_numpy()
    with pd.option_context("display.width", 140, "display.float_format", "{:.1f}".format):
        for title, rows in (("all rows", None), ("rows with label_age_s < 0", neg)):
            out.append(f"  {title}:")
            table = estimator_table(lab, est, strict, rows)
            out.extend("    " + line for line in table.to_string().splitlines())
    m = lab[["trip_id", "stop_sequence"]].merge(
        listings, on=["trip_id", "stop_sequence"], how="left"
    )
    change = ((m["pred_ms"] - m["prev_pred_ms"]) / 1000)[neg]
    out.append(
        "  label_age_s < 0 rows: prediction change since the previous listing (s) "
        + describe(change)
        + f"   unchanged {pct((change == 0).to_numpy())}"
    )
    gone_after = ((m["next_poll_ms"] - m["last_poll_ms"]) / 1000)[neg]
    out.append(
        "  label_age_s < 0 rows: last listing -> first poll without the stop (s) "
        + describe(gone_after)
    )
    return out


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Print the diagnostics for --date; return 1 if an input is missing."""
    args = parse_args(argv)
    root = root or poll.find_repo_root()
    data_root = Path(args.data_root or root / "data")
    try:
        lab = load_labels(data_root / "labels", args.date)
        st = load_static(data_root / "static", args.date)
    except FileNotFoundError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    tu, poll_ms, vp = load_feeds(data_root / "parsed", args.date)
    print("\n".join(report(lab, tu, poll_ms, vp, st)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
