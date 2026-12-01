"""Check trip-update labels against vehicle positions for a few days; write label_validation.md.

Uses the strict vehicle-position bracket from scripts/diagnose_labels.py: a stop is not reached
while the bus is still heading to (or stopped at) an earlier stop, so the last such vehicle
timestamp is a lower bound on the true arrival, and vp_arrival_utc (the first position at or past
the stop) is an upper bound. Labels before the bracket are too early, after it too late. Run
through scripts/report/build_report.py.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


def _diagnose_module(root: Path):
    """Import scripts/diagnose_labels.py."""
    spec = importlib.util.spec_from_file_location(
        "diagnose_labels", root / "scripts" / "diagnose_labels.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bracket_stats(obs, vp, low) -> dict:
    """Return the bracket shares and the signed label - VP median for arrays in UTC ms.

    Only rows with both bounds count for the bracket; the signed median uses rows with a VP time.
    """
    obs, vp, low = (np.asarray(a, dtype=np.float64) for a in (obs, vp, low))
    both = ~np.isnan(low) & ~np.isnan(vp)
    o, lo, up = obs[both], low[both], vp[both]
    n = int(both.sum())
    has_vp = ~np.isnan(vp)
    return {
        "rows": len(obs),
        "rows_with_bracket": n,
        "inside_pct": 100 * float(((o > lo) & (o <= up)).mean()) if n else float("nan"),
        "too_early_pct": 100 * float((o <= lo).mean()) if n else float("nan"),
        "too_late_pct": 100 * float((o > up).mean()) if n else float("nan"),
        "signed_label_minus_vp_median_s": (
            float(np.median((obs[has_vp] - vp[has_vp]) / 1000)) if has_vp.any() else float("nan")
        ),
        "bracket_width_median_s": float(np.median((up - lo) / 1000)) if n else float("nan"),
    }


def day_stats(dl, data_root: Path, day: date) -> tuple[dict, tuple[np.ndarray, ...]]:
    """Return one day's stats and its (obs, vp, lower bound) arrays for pooling."""
    lab = dl.load_labels(data_root / "labels", day)
    lab = lab[lab["label_source"] == "trip_update"].reset_index(drop=True)
    _, _, vp = dl.load_feeds(data_root / "parsed", day)
    strict, _ = dl.vp_bounds(lab, vp)
    arrays = (lab["obs_ms"].to_numpy("float64"), lab["vp_ms"].to_numpy("float64"), strict)
    return {"day": f"{day} ({day:%a})", **bracket_stats(*arrays)}, arrays


def markdown(rows: list[dict]) -> str:
    """Return the validation table as a short markdown document."""
    head = (
        "| day | labels | with bracket | inside | too early | too late | "
        "label - VP median (s) | bracket width median (s) |"
    )
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['day']} | {r['rows']:,} | {r['rows_with_bracket']:,} | "
            f"{r['inside_pct']:.1f}% | {r['too_early_pct']:.1f}% | {r['too_late_pct']:.1f}% | "
            f"{r['signed_label_minus_vp_median_s']:+.0f} | {r['bracket_width_median_s']:.0f} |"
        )
    return (
        "# Label validation against vehicle positions\n\n"
        "Trip-update labels (the primary labels) on milestone1 train days. The strict bracket "
        "for each arrival runs from the last vehicle timestamp while the bus was still heading "
        "to or stopped at an earlier stop (lower bound) to vp_arrival_utc, the first position at "
        "or past the stop (upper bound). *Too early* = at or before the lower bound, *too late* "
        "= after the upper bound. vp_arrival_utc is an upper bound by construction (positions "
        "come every 150 s poll), so a negative label - VP median is expected; what matters is "
        "the share inside the bracket.\n\n" + "\n".join(lines) + "\n"
    )


def write(data_root: Path, days: list[date], out_dir: Path, root: Path) -> list[dict]:
    """Compute the stats for each day and pooled, write label_validation.md, return the rows."""
    dl = _diagnose_module(root)
    rows, pooled = [], []
    for day in days:
        stats, arrays = day_stats(dl, data_root, day)
        rows.append(stats)
        pooled.append(arrays)
    if pooled:
        joined = [np.concatenate([p[i] for p in pooled]) for i in range(3)]
        rows.append({"day": f"all {len(days)} days", **bracket_stats(*joined)})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "label_validation.md").write_text(markdown(rows), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out_dir / "label_validation.csv", index=False)
    return rows
