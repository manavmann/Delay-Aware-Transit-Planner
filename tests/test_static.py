"""Tests for the static GTFS download and index. No network; files go to tmp_path."""

import hashlib
import io
import zipfile
from datetime import date, datetime, timedelta, timezone

import pytest

from transit.gtfs import static

NOV_6 = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)


def gtfs_zip_bytes(extra=""):
    """Return a minimal GTFS zip: route 145 has two route_ids, R5 has one."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "routes.txt",
            "route_id,agency_id,route_short_name,route_long_name\n"
            "6641,1,145,SFU/Production Station\n6642,1,145,SFU/Production Station\n"
            "37807,1,R5,Hastings St\n" + extra,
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


def serve(monkeypatch, body):
    """Make requests.get in the static module return body."""
    monkeypatch.setattr(static.requests, "get", lambda *a, **k: FakeStream(body))


def save(static_dir, day, body):
    """Save body as the version for day and return its path."""
    path = static.version_path(static_dir, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def test_load_static_index_maps_short_names_and_trips(tmp_path):
    """Public route numbers map to every matching route_id, and trips map to route_id."""
    path = save(tmp_path, date(2026, 11, 5), gtfs_zip_bytes())
    index = static.load_static_index(path)
    assert index.version == "2026-11-05"
    assert index.route_by_trip == {"T1": "6641", "T2": "37807"}
    found, missing = index.route_ids_for(["145", "R5", "999"])
    assert found == {"6641", "6642", "37807"}
    assert missing == ["999"]


def test_sha256_file(tmp_path):
    """The file hash matches hashlib on the same bytes."""
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc" * 1000)
    assert static.sha256_file(path) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_first_download_uses_utc_date_folder(tmp_path, monkeypatch):
    """The version folder is the UTC download date, and no temp file is left behind."""
    serve(monkeypatch, gtfs_zip_bytes())
    local = datetime(2026, 11, 5, 20, 0, tzinfo=timezone(timedelta(hours=-8)))  # Nov 6 UTC
    path, is_new = static.download_static(tmp_path, now_utc=local)
    assert (path, is_new) == (tmp_path / "2026-11-06" / "google_transit.zip", True)
    assert zipfile.is_zipfile(path)
    assert not list(tmp_path.glob(".*"))


def test_same_hash_keeps_the_saved_version(tmp_path, monkeypatch):
    """Identical bytes return the existing version and save nothing new."""
    existing = save(tmp_path, date(2026, 11, 4), gtfs_zip_bytes())
    serve(monkeypatch, gtfs_zip_bytes())
    assert static.download_static(tmp_path, now_utc=NOV_6) == (existing, False)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2026-11-04"]


def test_changed_hash_saves_a_new_dated_version(tmp_path, monkeypatch):
    """Different bytes become today's version; the older version is untouched."""
    old = save(tmp_path, date(2026, 11, 4), gtfs_zip_bytes())
    serve(monkeypatch, gtfs_zip_bytes(extra="99,1,99,B-Line\n"))
    path, is_new = static.download_static(tmp_path, now_utc=NOV_6)
    assert (path.parent.name, is_new) == ("2026-11-06", True)
    assert old.read_bytes() == gtfs_zip_bytes()


def test_second_change_on_same_day_keeps_the_old_zip(tmp_path, monkeypatch):
    """If today's folder already has a different zip, it is renamed, not lost."""
    save(tmp_path, NOV_6.date(), gtfs_zip_bytes())
    serve(monkeypatch, gtfs_zip_bytes(extra="99,1,99,B-Line\n"))
    path, is_new = static.download_static(tmp_path, now_utc=NOV_6)
    assert is_new
    assert sorted(p.name for p in path.parent.iterdir()) == [
        "google_transit.replaced_120000.zip",
        "google_transit.zip",
    ]


def test_download_rejects_non_zip(tmp_path, monkeypatch):
    """An HTML error page is not saved as a version, and no temp file is left behind."""
    serve(monkeypatch, b"<html>oops</html>")
    with pytest.raises(ValueError):
        static.download_static(tmp_path, now_utc=NOV_6)
    assert not list(tmp_path.rglob("*"))


def test_latest_version_picks_newest_on_or_before(tmp_path):
    """Later versions and non-date folders are ignored."""
    for name in ["2026-11-01", "2026-11-04", "2026-11-09", "notes"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "google_transit.zip").write_bytes(b"x")
    assert static.latest_version(tmp_path, date(2026, 11, 5)).parent.name == "2026-11-04"
    assert static.latest_version(tmp_path, date(2026, 10, 1)) is None
