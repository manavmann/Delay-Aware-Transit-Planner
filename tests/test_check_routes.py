"""Tests for scripts/check_routes.py and the target route list. Fake zips only, no network."""

import importlib.util
import shutil
import zipfile
from pathlib import Path

from transit.logger import poll

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_routes", REPO / "scripts" / "check_routes.py")
check_routes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_routes)

CFG = poll.load_config(REPO)
TARGETS = [name for names in CFG["target_routes"].values() for name in names]


def make_root(tmp_path, short_names):
    """Copy the real config into tmp_path and save a fake GTFS with the given route numbers."""
    (tmp_path / "configs").mkdir()
    shutil.copy(REPO / "configs" / "routes.yaml", tmp_path / "configs" / "routes.yaml")
    zip_path = tmp_path / "data" / "static" / "2026-11-12" / "google_transit.zip"
    zip_path.parent.mkdir(parents=True)
    routes = "".join(f"id_{name},{name}\n" for name in short_names)
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("routes.txt", "route_id,route_short_name\n" + routes)
        archive.writestr("trips.txt", "route_id,trip_id\n")
    return tmp_path


def test_target_list_is_the_agreed_twenty():
    """The config lists 20 distinct routes in three groups, and R6 is gone."""
    assert list(CFG["target_routes"]) == ["sfu_burnaby", "burnaby_exchanges", "surrey"]
    assert len(TARGETS) == len(set(TARGETS)) == 20
    assert "R6" not in TARGETS


def test_all_routes_found(tmp_path, capsys):
    """When every target is in routes.txt the check prints the mapping and returns 0."""
    assert check_routes.main(make_root(tmp_path, TARGETS)) == 0
    out = capsys.readouterr().out
    assert "OK: all 20 target routes" in out
    assert "id_R5" in out


def test_missing_route_fails_loudly(tmp_path, capsys):
    """A target missing from routes.txt (e.g. written unpadded) returns 1 and names it."""
    assert check_routes.main(make_root(tmp_path, TARGETS[1:])) == 1
    captured = capsys.readouterr()
    assert "MISSING" in captured.out
    assert f"['{TARGETS[0]}']" in captured.err


def test_no_static_saved_fails(tmp_path, capsys):
    """Without any saved static GTFS the check fails instead of passing vacuously."""
    root = make_root(tmp_path, TARGETS)
    shutil.rmtree(root / "data")
    assert check_routes.main(root) == 1
    assert "no static GTFS" in capsys.readouterr().err
