"""Plot Figure 1: median bus delay by route and local hour, weekdays only, holidays excluded.

Run from the repo root: python scripts/plot_delay_heatmap.py [--split smoke|milestone1|final]
    [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--all-days] [--data-root PATH]

By default it reads only the labels of the split's TRAIN window (default split: milestone1), so
no test, calibration or held_out_test day is ever opened, and the window is shown in the title.
--start/--end replace either end of that window. --all-days reads every labelled day instead, for
exploration only, and says so in the title.

Labels come from <data root>/labels/<date>.parquet; route_id is mapped to the public route
number with the static GTFS in effect on each service date (no network). Rows are the target
routes in a fixed order, columns are the scheduled arrival's America/Vancouver hour from 05:00 to
00:00, and each cell is the median delay in minutes of its labels. Cells with fewer than 30
labels are grey ("n<30"). Weekday and holiday come from the service date. Saves
<data root>/outputs/figure1_delay_heatmap.png and prints the cell counts.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from transit.eval.splits import SPLIT_NAMES, load_splits, resolve_split
from transit.features.build import HOLIDAYS, local_hour, service_day_of_week
from transit.gtfs.static import latest_version, load_static_index
from transit.logger.poll import find_repo_root

ROUTE_GROUPS = (
    ("SFU Burnaby", ("R5", "143", "144", "145")),
    ("Burnaby exchanges", ("110", "119", "130", "136", "180")),
    ("Surrey", ("R1", "320", "321", "335", "502", "503", "323", "324", "337", "373", "501")),
)
ROUTE_ORDER = tuple(r for _, routes in ROUTE_GROUPS for r in routes)
HOURS = tuple(range(5, 24)) + (0,)  # 05:00 ... 23:00, then 00:00
MIN_OBS = 30
# Display settings of the colour scale (minutes), not data.
NORM_MIN, NORM_CENTER, NORM_MAX = -1.0, 0.0, 3.0
FIGSIZE = (14, 6.5)
DPI = 150
FILENAME = "figure1_delay_heatmap.png"


@dataclass
class HeatmapData:
    """Per-cell median delay (min), label counts, and the service dates used."""

    median_min: pd.DataFrame  # ROUTE_ORDER x HOURS; NaN where no labels
    counts: pd.DataFrame  # ROUTE_ORDER x HOURS; 0 where no labels
    days: list[date]

    @property
    def shown(self) -> pd.DataFrame:
        """Medians with cells under MIN_OBS labels set to NaN (drawn grey)."""
        return self.median_min.where(self.counts >= MIN_OBS)


def plot_window(
    splits_path: Path,
    labels_dir: Path,
    split: str,
    all_days: bool,
    start: date | None,
    end: date | None,
) -> tuple[list[date] | None, str]:
    """Return (service dates to read, or None for every labelled day; window text for the title).

    Default: the split's train window only, so test, calibration and held_out_test days are never
    read. --start/--end replace either end of that window. --all-days reads every labelled day.
    """
    if all_days:
        return None, "all days, exploration only"
    train = resolve_split(load_splits(splits_path), split, labels_dir)["train"]
    first, last = start or train[0], end or train[-1]
    if last < first:
        raise ValueError(f"window ends ({last}) before it starts ({first})")
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    if start or end:
        return days, f"window {first} to {last} (--start/--end)"
    return days, f"{split} train window {first} to {last}"


def load_labels(labels_dir: Path, days: list[date] | None = None) -> pd.DataFrame:
    """Read labels_dir/<date>.parquet for the given days (None = all); raise if there are none.

    Only the files of the requested days are opened.
    """
    paths = []
    for path in sorted(Path(labels_dir).glob("????-??-??.parquet")):
        try:
            day = date.fromisoformat(path.stem)
        except ValueError:
            continue
        if days is None or day in days:
            paths.append(path)
    if not paths:
        wanted = "" if days is None else f" for {days[0]} to {days[-1]}"
        raise FileNotFoundError(f"no labels files in {labels_dir}{wanted}")
    labels = pd.concat([pq.read_table(p).to_pandas() for p in paths], ignore_index=True)
    if labels.empty:
        raise FileNotFoundError(f"labels files in {labels_dir} have no rows")
    return labels


def add_route_names(labels: pd.DataFrame, static_dir: Path) -> pd.DataFrame:
    """Return labels with route_short_name, from the static GTFS in effect on each service date."""
    names = pd.Series(pd.NA, index=labels.index, dtype="object")
    cache: dict[Path, dict[str, str]] = {}
    for day, rows in labels.groupby("service_date").groups.items():
        day = pd.Timestamp(day).date()
        zip_path = latest_version(static_dir, day)
        if zip_path is None:
            raise FileNotFoundError(f"no static GTFS saved on or before {day} in {static_dir}")
        if zip_path not in cache:
            index = load_static_index(zip_path)
            cache[zip_path] = {
                rid: name for name, ids in index.route_ids_by_short_name.items() for rid in ids
            }
        names[rows] = labels.loc[rows, "route_id"].map(cache[zip_path])
    return labels.assign(route_short_name=names)


def heatmap_cells(labels: pd.DataFrame) -> HeatmapData:
    """Compute median delay (min) and counts per (route, local hour) on weekday non-holidays.

    labels needs service_date, scheduled_arrival_utc, delay_s and route_short_name. Raises
    ValueError if no label is left after the filters.
    """
    service_days = [pd.Timestamp(d).date() for d in labels["service_date"]]
    keep = (service_day_of_week(service_days) < 5) & np.array(
        [d not in HOLIDAYS for d in service_days], dtype=bool
    )
    hours = local_hour(labels["scheduled_arrival_utc"])
    keep &= np.isin(hours, HOURS) & labels["route_short_name"].isin(ROUTE_ORDER).to_numpy()
    rows = pd.DataFrame(
        {
            "route": labels["route_short_name"].to_numpy()[keep],
            "hour": hours[keep].astype(int),
            "delay_min": labels["delay_s"].to_numpy(np.float64)[keep] / 60.0,
            "day": np.array(service_days, dtype=object)[keep],
        }
    )
    if rows.empty:
        raise ValueError("no weekday, non-holiday labels for the target routes between 05 and 01")
    grouped = rows.groupby(["route", "hour"])["delay_min"]
    median = grouped.median().unstack().reindex(index=list(ROUTE_ORDER), columns=list(HOURS))
    counts = (
        grouped.size()
        .unstack()
        .reindex(index=list(ROUTE_ORDER), columns=list(HOURS))
        .fillna(0)
        .astype(int)
    )
    return HeatmapData(median, counts, sorted(set(rows["day"])))


def text_color(rgba) -> str:
    """Return "white" on dark cell colours and "black" on light ones (relative luminance)."""
    r, g, b = rgba[:3]
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "black"


def title_for(days: list[date], window: str) -> str:
    """Return the figure title: the window used, then the range and number of days with data."""
    span = f"{days[0]}" if len(days) == 1 else f"{days[0]} to {days[-1]}"
    n = f"{len(days)} day" + ("" if len(days) == 1 else "s")
    if window.startswith("all days"):
        second = f"{span}, {n} ({window})"
    else:
        second = f"{window}; labels used: {span}, {n}"
    return f"Median bus delay by route and hour, weekdays excl. holidays\n{second}"


def plot(data: HeatmapData, path: Path, title: str) -> Path:
    """Draw the heatmap with the given title and save it as a PNG at path."""
    # The Figure class needs no GUI backend, so this never changes a notebook's plotting backend.
    from matplotlib import colormaps
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.figure import Figure
    from matplotlib.transforms import blended_transform_factory

    shown = data.shown.to_numpy(np.float64)
    cmap = colormaps["RdBu_r"].with_extremes(bad="#c8c8c8")
    norm = TwoSlopeNorm(vmin=NORM_MIN, vcenter=NORM_CENTER, vmax=NORM_MAX)

    fig = Figure(figsize=FIGSIZE)
    ax = fig.subplots()
    image = ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, norm=norm, aspect="auto")
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            value = shown[i, j]
            if np.isnan(value):
                ax.text(j, i, "n<30", ha="center", va="center", fontsize=7, color="#505050")
            else:
                color = text_color(cmap(norm(value)))
                ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=8, color=color)

    ax.set_xticks(range(len(HOURS)), [f"{h:02d}:00" for h in HOURS], fontsize=8)
    ax.set_yticks(range(len(ROUTE_ORDER)), ROUTE_ORDER, fontsize=9)
    ax.set_xlabel("Scheduled arrival hour (America/Vancouver)")
    ax.set_ylabel("Route")
    ax.set_title(title)

    right = blended_transform_factory(ax.transAxes, ax.transData)
    top = 0
    for name, routes in ROUTE_GROUPS:
        bottom = top + len(routes)
        if bottom < len(ROUTE_ORDER):
            ax.axhline(bottom - 0.5, color="black", linewidth=1.5)
        ax.text(1.01, (top + bottom - 1) / 2, name, transform=right, ha="left", va="center")
        top = bottom

    # Fixed layout: heatmap, group labels to its right, then the colour bar.
    fig.subplots_adjust(left=0.05, right=0.82, top=0.92, bottom=0.11)
    colorbar = fig.colorbar(image, cax=fig.add_axes((0.935, 0.11, 0.012, 0.81)))
    colorbar.set_label("Median delay (min)   blue = early, red = late")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    return path


def format_counts(counts: pd.DataFrame) -> str:
    """Return the cell counts as a text table (routes by hour)."""
    hours = "".join(f"{h:02d}:00".rjust(6) for h in counts.columns)
    header = f"{'route':<6}{hours}{'total':>8}"
    lines = [header]
    for route, row in counts.iterrows():
        lines.append(f"{route:<6}" + "".join(f"{n:>6d}" for n in row) + f"{row.sum():>8d}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse --split, --start, --end, --all-days and --data-root."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--split", choices=SPLIT_NAMES, default="milestone1", help="plot its train window"
    )
    parser.add_argument("--start", type=date.fromisoformat, default=None, help="YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, default=None, help="YYYY-MM-DD")
    parser.add_argument(
        "--all-days", action="store_true", help="every labelled day (exploration only)"
    )
    parser.add_argument("--data-root", type=Path, default=None, help="default: <repo>/data")
    args = parser.parse_args(argv)
    if args.all_days and (args.start or args.end):
        parser.error("--all-days cannot be combined with --start/--end")
    return args


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """Build the heatmap from the labels; return 1 with a clear message if there is no input."""
    args = parse_args(argv)
    root = root or find_repo_root()
    data_root = args.data_root or root / "data"
    labels_dir = data_root / "labels"
    try:
        days, window = plot_window(
            root / "configs" / "splits.yaml",
            labels_dir,
            args.split,
            args.all_days,
            args.start,
            args.end,
        )
        labels = add_route_names(load_labels(labels_dir, days), data_root / "static")
        data = heatmap_cells(labels)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    title = title_for(data.days, window)
    path = plot(data, data_root / "outputs" / FILENAME, title)
    print(title)
    print(f"cell counts (cells under {MIN_OBS} are grey):")
    print(format_counts(data.counts))
    print(f"\nsaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
