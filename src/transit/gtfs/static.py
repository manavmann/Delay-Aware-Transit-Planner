"""Download TransLink's static GTFS, versioned by UTC download date, and index its routes and trips.

Each version lives at data/static/YYYY-MM-DD/google_transit.zip. Files are read straight from the
zip and never extracted.
"""

from __future__ import annotations

import hashlib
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


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_static(
    static_dir: Path, url: str = STATIC_URL, now_utc: datetime | None = None, timeout_s: float = 60
) -> tuple[Path, bool]:
    """Download the static GTFS zip and save it as a new version only if its contents changed.

    The SHA-256 is compared with the newest saved version on or before today (UTC). Returns the
    path of the version to use and whether it is new. A new version goes to
    static_dir/<UTC date>/; if that folder already holds a different zip, the old one is kept as
    google_transit.replaced_HHMMSS.zip. The download goes to a temp file first, so a failure never
    leaves a partial zip.
    """
    now_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    static_dir = Path(static_dir)
    static_dir.mkdir(parents=True, exist_ok=True)
    tmp = static_dir / ".download.zip.tmp"
    try:
        with requests.get(url, stream=True, timeout=timeout_s) as response:
            response.raise_for_status()
            with tmp.open("wb") as out:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    out.write(chunk)
        if not zipfile.is_zipfile(tmp):
            raise ValueError(f"download from {url} is not a zip file")
        latest = latest_version(static_dir, now_utc.date())
        if latest is not None and sha256_file(latest) == sha256_file(tmp):
            return latest, False
        path = version_path(static_dir, now_utc.date())
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            kept = path.with_name(f"google_transit.replaced_{now_utc:%H%M%S}.zip")
            path.replace(kept)
            log.warning(
                "static GTFS changed twice on %s; kept the old zip as %s",
                path.parent.name,
                kept.name,
            )
        tmp.replace(path)
        log.info("saved new static GTFS version %s", path.parent.name)
        return path, True
    finally:
        tmp.unlink(missing_ok=True)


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
