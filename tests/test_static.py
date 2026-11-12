"""Tests for the static GTFS download and index. No network; files go to tmp_path."""

import io
import zipfile
from datetime import date, datetime, timedelta, timezone

import pytest

from transit.gtfs import static


def gtfs_zip_bytes():
    """Return a minimal GTFS zip: route 145 has two route_ids, R5 has one."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "routes.txt",
            "route_id,agency_id,route_short_name,route_long_name\n"
            "6641,1,145,SFU/Production Station\n6642,1,145,SFU/Production Station\n"
            "37807,1,R5,Hastings St\n",
        )
        archive.writestr("trips.txt", "route_id,service_id,trip_id\n6641,1,T1\n37807,1,T2\n")
    return buffer.getvalue()


class FakeStream:
    """Stand-in for a streamed requests.Response."""

    def __init__(self, body):
        """Store the body to stream."""
        self.body = body

    def __enter__(self):
        """Support `with requests.get(...)`."""
        return self

    def __exit__(self, *exc):
        """Nothing to close."""
        return False

    def raise_for_status(self):
        """Always a 200."""

    def iter_content(self, chunk_size):
        """Yield the body in chunks."""
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start : start + chunk_size]


def test_load_static_index_maps_short_names_and_trips(tmp_path):
    """Public route numbers map to every matching route_id, and trips map to route_id."""
    path = tmp_path / "2026-11-05" / "google_transit.zip"
    path.parent.mkdir()
    path.write_bytes(gtfs_zip_bytes())
    index = static.load_static_index(path)
    assert index.version == "2026-11-05"
    assert index.route_by_trip == {"T1": "6641", "T2": "37807"}
    found, missing = index.route_ids_for(["145", "R5", "999"])
    assert found == {"6641", "6642", "37807"}
    assert missing == ["999"]


def test_download_uses_utc_date_folder(tmp_path, monkeypatch):
    """The version folder is the UTC download date, and the zip is written whole."""
    monkeypatch.setattr(static.requests, "get", lambda *a, **k: FakeStream(gtfs_zip_bytes()))
    local = datetime(2026, 11, 5, 20, 0, tzinfo=timezone(timedelta(hours=-8)))  # Nov 6 UTC
    path = static.download_static(tmp_path, now_utc=local)
    assert path == tmp_path / "2026-11-06" / "google_transit.zip"
    assert zipfile.is_zipfile(path)


def test_download_reuses_existing_version(tmp_path, monkeypatch):
    """If today's version is already on disk, there is no network call."""
    existing = static.version_path(tmp_path, date(2026, 11, 6))
    existing.parent.mkdir()
    existing.write_bytes(gtfs_zip_bytes())
    monkeypatch.setattr(static.requests, "get", lambda *a, **k: pytest.fail("network used"))
    now = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
    assert static.download_static(tmp_path, now_utc=now) == existing


def test_download_rejects_non_zip(tmp_path, monkeypatch):
    """An HTML error page is not saved as a version."""
    monkeypatch.setattr(static.requests, "get", lambda *a, **k: FakeStream(b"<html>oops</html>"))
    with pytest.raises(ValueError):
        static.download_static(tmp_path, now_utc=datetime(2026, 11, 6, tzinfo=timezone.utc))
    assert not list(tmp_path.rglob("*.zip*"))


def test_latest_version_picks_newest_on_or_before(tmp_path):
    """Later versions and non-date folders are ignored."""
    for name in ["2026-11-01", "2026-11-04", "2026-11-09", "notes"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "google_transit.zip").write_bytes(b"x")
    assert static.latest_version(tmp_path, date(2026, 11, 5)).parent.name == "2026-11-04"
    assert static.latest_version(tmp_path, date(2026, 10, 1)) is None
