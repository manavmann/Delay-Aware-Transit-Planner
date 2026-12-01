"""Tests for scripts/plan_trip.py (k itineraries) and scripts/check_diversity.py (tiny graph)."""

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest
from planner_feeds import FIVE_WAYS, METRO_STOPS, METRO_TRIPS, STOPS, build, hms, make_feed

REPO = Path(__file__).resolve().parents[1]


def load_script(name: str):
    """Import a script from scripts/ as a module."""
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


plan_trip = load_script("plan_trip")
check_diversity = load_script("check_diversity")


@pytest.fixture
def tiny_graph(monkeypatch):
    """Make both scripts load the hand-built five-way graph instead of real data."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    monkeypatch.setattr(plan_trip, "load_graph", lambda cfg, root, day: (g, True))
    monkeypatch.setattr(check_diversity, "load_graph", lambda cfg, root, day: (g, True))
    return g


def printed_json(out: str):
    """Return the JSON value at the start of the printed output."""
    value, _ = json.JSONDecoder().raw_decode(out)
    return value


ARGS = ["--from", "10000", "--to", "10003", "--date", "2026-11-13", "--time", "07:58"]


def test_plan_trip_prints_a_sorted_list_of_contract_itineraries(tiny_graph, capsys):
    """Default k=5: five itineraries, sorted by arrival, with null probabilities and expected_*."""
    assert plan_trip.main(ARGS + ["--exact-stop"]) == 0
    out = capsys.readouterr().out
    itineraries = printed_json(out)
    assert isinstance(itineraries, list) and len(itineraries) == 5
    arrivals = [it["legs"][-1]["scheduled_arrival"] for it in itineraries]
    assert arrivals == sorted(arrivals)
    for it in itineraries:
        assert it["p_on_time"] is None and it["arrival_quantiles"] is None
        assert all(leg["expected_arrival"] is None for leg in it["legs"])
    assert "#5 " in out and "method penalty" in out and "cost schedule" in out


def test_plan_trip_k_limits_the_list(tiny_graph, capsys):
    """--k 2 returns the two earliest-arriving distinct itineraries."""
    assert plan_trip.main(ARGS + ["--k", "2"]) == 0
    itineraries = printed_json(capsys.readouterr().out)
    assert [it["legs"][0]["route_short_name"] for it in itineraries] == ["1", "2"]


METRO_ARGS = ["--from", "10000", "--to", "10006", "--date", "2026-11-13", "--time", "08:00"]


@pytest.mark.parametrize(
    ("flags", "transfers"), [([], [1, 1, 0]), (["--keep-dominated"], [1, 2, 1])]
)
def test_plan_trip_drops_same_arrival_dominated_itineraries(monkeypatch, capsys, flags, transfers):
    """SFU -> Metrotown at 08:00: by default the 2-transfer itinerary that also arrives 8:58 is
    left out; --keep-dominated keeps it."""
    g = build(make_feed(METRO_STOPS, METRO_TRIPS))
    monkeypatch.setattr(plan_trip, "load_graph", lambda cfg, root, day: (g, True))
    assert plan_trip.main(METRO_ARGS + ["--exact-stop", "--k", "3"] + flags) == 0
    itineraries = printed_json(capsys.readouterr().out)
    assert [it["n_transfers"] for it in itineraries] == transfers
    assert itineraries[0]["legs"][-1]["scheduled_arrival"][11:16] == "08:58"


def test_plan_trip_data_root_reads_static_and_models_there(tmp_path, monkeypatch, capsys):
    """--data-root points the static GTFS lookup at DIR/static and the model search at
    DIR/models; without it the repo's data/ folder is used."""
    seen = []
    g = build(make_feed(STOPS, FIVE_WAYS))

    def fake_load(cfg, root, day):
        seen.append(Path(root) / cfg["paths"]["static_dir"])
        return g, True

    monkeypatch.setattr(plan_trip, "load_graph", fake_load)
    assert plan_trip.main(ARGS + ["--data-root", str(tmp_path)]) == 0
    assert plan_trip.main(ARGS) == 0
    assert seen == [tmp_path.resolve() / "static", REPO / "data" / "static"]
    capsys.readouterr()
    assert plan_trip.main(ARGS + ["--data-root", str(tmp_path), "--cost", "median"]) == 1
    err = " ".join(capsys.readouterr().err.split())
    assert "needs a trained quantile model" in err and str(tmp_path / "models") in err


def test_plan_trip_unknown_stop_exits_1(tiny_graph, capsys):
    """An unknown stop_code prints the error and exits 1."""
    assert plan_trip.main(["--from", "99999", "--to", "10003", "--date", "2026-11-13"]) == 1
    assert "99999" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [["--k", "0"], ["--penalty", "0.5"], ["--cost", "mean"]])
def test_plan_trip_rejects_bad_options(bad):
    """k below 1, a penalty below 1 and an unknown cost mode are usage errors."""
    with pytest.raises(SystemExit):
        plan_trip.parse_args(ARGS + bad)


def test_format_itinerary_shows_expected_arrival_when_present(tiny_graph, capsys):
    """The summary mentions expected times only when the legs carry them."""
    plan_trip.main(ARGS + ["--k", "1"])
    itinerary = printed_json(capsys.readouterr().out)[0]
    assert "expected" not in plan_trip.format_itinerary(itinerary)
    itinerary["legs"][-1]["expected_arrival"] = "2026-11-13T08:22:00-07:00"
    text = plan_trip.format_itinerary(itinerary)
    assert "(expected 08:22)" in text and "expected arrival 08:22" in text


def test_target_stops_and_sampling(tiny_graph):
    """Target stops are those a target route serves; sampled pairs are at different hubs."""
    g = tiny_graph
    stops = check_diversity.target_stops(g, {"2", "3"})
    assert sorted(g.stop_ids[s] for s in stops) == ["D", "O", "X"]
    first = check_diversity.sample_queries(g, stops, 10, random.Random(5))
    again = check_diversity.sample_queries(g, stops, 10, random.Random(5))
    assert first == again  # fixed seed, same queries
    for origin, destination, depart in first:
        assert origin != destination
        assert check_diversity.EARLIEST_S <= depart < check_diversity.LATEST_S


def test_summary_lines_counts():
    """Shares, averages, method counts and the median time are reported."""
    Outcome = check_diversity.Outcome
    outcomes = [
        Outcome(5, 6, "penalty", False, 0.2),
        Outcome(5, 4, "yen", True, 0.4),
        Outcome(2, 2, "penalty", True, 1.0),
        Outcome(0, 0, None, False, 0.0),
    ]
    lines = check_diversity.summary_lines(outcomes, 5)
    assert lines[0] == "queries 4, with an itinerary 3, no path 1"
    assert "2 of 4 queries = 50%" in lines[1]
    assert "average distinct routes per query: 4.00" in lines[3]
    assert "penalty 2, yen 1; Yen's tried in 2 queries" in lines[4]
    assert "median planning time: 0.40 s" in lines[5]


def test_check_diversity_main_runs(tiny_graph, monkeypatch, capsys):
    """End to end on the tiny graph, with departures before its 8:00 buses."""
    monkeypatch.setattr(check_diversity, "EARLIEST_S", hms("7:30"))
    monkeypatch.setattr(check_diversity, "LATEST_S", hms("7:59"))
    real = check_diversity.load_config

    def config(root):
        cfg = real(root)
        cfg["target_routes"] = {"test": ["1", "2", "3", "4", "5", "6"]}
        return cfg

    monkeypatch.setattr(check_diversity, "load_config", config)
    args = ["--date", "2026-11-13", "--n", "6", "--seed", "1", "--k", "3"]
    assert check_diversity.main(args) == 0
    out = capsys.readouterr().out
    assert "queries 6" in out and "median planning time" in out


def test_check_diversity_rejects_weekend():
    """The check is for weekday service."""
    with pytest.raises(SystemExit):
        check_diversity.parse_args(["--date", "2026-11-14"])


def test_plan_trip_deadline_prints_reliability_and_latest_safe_departure(
    tiny_graph, monkeypatch, capsys, tmp_path
):
    """--deadline: itineraries ranked by p_on_time with the Monte Carlo fields, the latest safe
    departure, and --json-out with the whole result. No delays here, so every on-time
    itinerary has p_on_time 1; the last on-time bus is route 4 at 8:05, so with the default
    2-minute origin buffer one must be at the stop by 8:03. The cache goes under the data root."""
    import numpy as np

    from transit.decision import montecarlo
    from transit.planner import delays

    feed = make_feed(STOPS, FIVE_WAYS)
    st = delays.planner_stop_times(
        feed, tiny_graph.service_date, set(feed.routes["route_id"]), set()
    )
    timetable = montecarlo.build_timetable(st, np.zeros((len(st), 5)))
    monkeypatch.setattr(delays, "find_model", lambda models_dir, path: Path("stub.json"))
    cache_dirs = []

    def fake_load(cfg, root, day, path, cache_dir=None):
        cache_dirs.append(cache_dir)
        return timetable

    monkeypatch.setattr(montecarlo, "load_timetable", fake_load)
    out_json = tmp_path / "mc.json"
    argv = ARGS + ["--exact-stop", "--deadline", "08:29", "--json-out", str(out_json)]
    argv += ["--data-root", str(tmp_path / "root")]
    assert plan_trip.main(argv) == 0
    out = capsys.readouterr().out
    itineraries = printed_json(out)
    assert [it["p_on_time"] for it in itineraries][:3] == [1.0, 1.0, 1.0]
    assert [it["legs"][0]["route_short_name"] for it in itineraries][:3] == ["1", "2", "4"]
    assert "P(arrive by 08:29) = 100.0%" in out and "transfer 2 -> 3 at Stop X missed 0.0%" in out
    assert "latest safe departure: be at Stop O by 08:03 for the 4 scheduled at 08:05" in out
    assert cache_dirs == [tmp_path / "root" / "cache"]
    record = json.loads(out_json.read_text())
    safe = record["latest_safe_departure"]
    assert safe["departure"] == safe["be_at_stop_by"] == "08:03"
    assert safe["first_vehicle"] == {
        "route": "4",
        "stop_name": "Stop O",
        "scheduled_departure": "08:05",
    }
    assert safe["origin_buffer_s"] == 120 and record["query"]["origin_buffer_s"] == 120
    assert record["query"]["deadline"] == "08:29" and set(record["runtime_s"]) == {
        "load_s",
        "plan_and_monte_carlo_s",
        "latest_safe_departure_s",
    }


@pytest.mark.parametrize(
    "bad",
    [["--deadline", "07:00"], ["--confidence", "0"], ["--confidence", "1.2"], ["--scenarios", "0"]],
)
def test_plan_trip_rejects_bad_monte_carlo_options(bad):
    """A deadline before the departure, a confidence outside (0, 1] or no scenarios is refused."""
    with pytest.raises(SystemExit):
        plan_trip.parse_args(ARGS + bad)
