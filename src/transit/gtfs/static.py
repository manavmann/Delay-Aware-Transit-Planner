"""Download TransLink's static GTFS, versioned by UTC download date, and index its routes and trips.

Each version lives at data/static/YYYY-MM-DD/google_transit.zip. Files are read straight from the
zip and never extracted.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger("transit.gtfs.static")

STATIC_URL = "https://gtfs-static.translink.ca/gtfs/google_transit.zip"
ZIP_NAME = "google_transit.zip"


def version_path(static_dir: Path, day: date) -> Path:
    """Return the zip path for the version downloaded on the given UTC date."""
    return Path(static_dir) / day.isoformat() / ZIP_NAME


def latest_version(static_dir: Path, on_or_before: date) -> Path | None:
    """Return the newest downloaded zip dated on or before the given date, or None."""
    candidates = []
    for folder in Path(static_dir).glob("????-??-??"):
        try:
            day = date.fromisoformat(folder.name)
        except ValueError:
            continue
        if day <= on_or_before and (folder / ZIP_NAME).is_file():
            candidates.append(day)
    return version_path(static_dir, max(candidates)) if candidates else None


def download_static(
    static_dir: Path, url: str = STATIC_URL, now_utc: datetime | None = None, timeout_s: float = 60
) -> Path:
    """Download the static GTFS zip into static_dir/<UTC date>/, unless that version exists.

    The file is written to a .tmp name first, so a failed download never leaves a partial zip.
    """
    now_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    path = version_path(static_dir, now_utc.date())
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with requests.get(url, stream=True, timeout=timeout_s) as response:
        response.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in response.iter_content(chunk_size=1 << 20):
                out.write(chunk)
    if not zipfile.is_zipfile(tmp):
        tmp.unlink()
        raise ValueError(f"download from {url} is not a zip file")
    tmp.replace(path)
    log.info("downloaded static GTFS to %s", path)
    return path


@dataclass(frozen=True)
class StaticIndex:
    """Lookups from one static GTFS version: public route number to route_id, trip to route."""

    version: str
    route_ids_by_short_name: dict[str, frozenset[str]]
    route_by_trip: dict[str, str]

    def route_ids_for(self, short_names: list[str]) -> tuple[set[str], list[str]]:
        """Return the route_ids for the given public route numbers, and the numbers not found."""
        found: set[str] = set()
        missing = []
        for name in short_names:
            ids = self.route_ids_by_short_name.get(name)
            if ids:
                found |= ids
            else:
                missing.append(name)
        return found, missing


def load_static_index(zip_path: Path) -> StaticIndex:
    """Read routes.txt and trips.txt from a GTFS zip and build a StaticIndex."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("routes.txt") as f:
            routes = pd.read_csv(f, usecols=["route_id", "route_short_name"], dtype=str)
        with archive.open("trips.txt") as f:
            trips = pd.read_csv(f, usecols=["trip_id", "route_id"], dtype=str)
    routes = routes.dropna(subset=["route_id", "route_short_name"])
    routes["route_short_name"] = routes["route_short_name"].str.strip()
    by_name = {
        name: frozenset(group["route_id"]) for name, group in routes.groupby("route_short_name")
    }
    trips = trips.dropna()
    return StaticIndex(
        version=zip_path.parent.name,
        route_ids_by_short_name=by_name,
        route_by_trip=dict(zip(trips["trip_id"], trips["route_id"], strict=True)),
    )
