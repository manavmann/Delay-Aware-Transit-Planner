"""Check that every target route in configs/routes.yaml maps to a route_id in the static GTFS.

Run from the repo root: python scripts/check_routes.py
Uses the newest saved version in data/static/ (no download). Exits 1 if any route is missing.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from transit.gtfs.static import StaticIndex, latest_version, load_static_index
from transit.logger import poll


def route_mapping(cfg: dict, static: StaticIndex) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Return (group, route number, route_ids) rows for every target route, and those missing."""
    rows, missing = [], []
    for group, names in cfg["target_routes"].items():
        for name in names:
            ids = static.route_ids_by_short_name.get(name)
            rows.append((group, name, ", ".join(sorted(ids)) if ids else "MISSING"))
            if not ids:
                missing.append(name)
    return rows, missing


def main(root: Path | None = None) -> int:
    """Print the mapping from the newest saved static GTFS; return 1 if any route is missing."""
    root = root or poll.find_repo_root()
    cfg = poll.load_config(root)
    zip_path = latest_version(root / cfg["paths"]["static_dir"], date.max)
    if zip_path is None:
        print(f"ERROR: no static GTFS saved under {cfg['paths']['static_dir']}/", file=sys.stderr)
        return 1
    rows, missing = route_mapping(cfg, load_static_index(zip_path))
    print(f"static GTFS version {zip_path.parent.name}, {len(rows)} target routes")
    print(f"{'group':<18} {'route':<6} route_id")
    for group, name, ids in rows:
        print(f"{group:<18} {name:<6} {ids}")
    if missing:
        print(f"\nERROR: {len(missing)} targets not in routes.txt: {missing}", file=sys.stderr)
        return 1
    print(f"\nOK: all {len(rows)} target routes map to a route_id")
    return 0


if __name__ == "__main__":
    sys.exit(main())
