"""Tests for Monte Carlo reliability, ranking and latest safe departure (src/transit/decision)."""

import json

import numpy as np
import pytest
from planner_feeds import FIVE_WAYS, FRI, STOPS, TZ, build, hms, make_feed

from transit.decision import montecarlo as mc
from transit.decision import reliable
from transit.decision.safe_departure import latest_safe_departure
from transit.models import tails as tm
from transit.planner import delays

SPREAD = [-60.0, 0.0, 60.0, 180.0, 600.0]


def timetable(feed, curve=None, rail=()):
    """Build a Timetable for FRI. curve(trip_id, stop_id) -> 5 quantiles (default all zero);
    routes in rail are SkyTrain (never delayed)."""
    routes = set(feed.routes["route_id"])
    rail_ids = {f"R{r}" for r in rail}
    st = delays.planner_stop_times(feed, FRI, routes - rail_ids, rail_ids)
    q = np.zeros((len(st), 5))
    if curve is not None:
        for i, (trip, stop) in enumerate(zip(st["trip_id"], st["stop_id"], strict=True)):
            q[i] = curve(trip, stop)
    return mc.build_timetable(st, q)


def ride(a, b, trip, dep):
    """A ride leg planned on trip from a to b, departing a at dep (H:MM)."""
    return mc.Leg("ride", a, b, trip, hms(dep))


# --- quantile curve -------------------------------------------------------------------------


def test_quantile_interpolation_between_points_and_linear_beyond():
    """Exact at the five levels, linear in between, the end slopes continue outside, clipped."""
    q = np.array([-60.0, 0.0, 60.0, 120.0, 300.0])
    u = np.array([0.05, 0.25, 0.5, 0.95, 0.15, 0.85, 0.01, 0.99])
    got = mc.quantile_delay(u, q)
    assert got[:4] == pytest.approx([-60, 0, 60, 300])
    assert got[4] == pytest.approx(-30)  # halfway between q05 and q25
    assert got[5] == pytest.approx(210)  # halfway between q75 and q95
    assert got[6] == pytest.approx(-60 - 0.04 * 60 / 0.2)  # slope of the q05-q25 segment
    assert got[7] == pytest.approx(300 + 0.04 * 180 / 0.2)  # slope of the q75-q95 segment
    huge = mc.quantile_delay(np.array([0.0, 1.0]), np.array([-900, -800, 0, 3000, 5000.0]))
    assert huge.tolist() == [mc.MIN_DELAY_S, mc.MAX_DELAY_S]


# --- simulation -----------------------------------------------------------------------------


def test_same_seed_gives_identical_results_and_another_seed_differs():
    """Draws are seeded per (seed, trip): reruns are identical."""
    tt = timetable(make_feed(STOPS, FIVE_WAYS), lambda t, s: SPREAD)
    legs = [ride("O", "X", "B", "8:02"), ride("X", "D", "C", "8:12")]
    a = mc.simulate(tt, legs, hms("7:58"), n=500, seed=7)
    b = mc.simulate(tt, legs, hms("7:58"), n=500, seed=7)
    c = mc.simulate(tt, legs, hms("7:58"), n=500, seed=8)
    assert np.array_equal(a.arrival_s, b.arrival_s)
    assert all(np.array_equal(x, y) for x, y in zip(a.missed, b.missed, strict=True))
    assert not np.array_equal(a.arrival_s, c.arrival_s)


def test_zero_delay_with_slack_is_always_on_time_and_impossible_deadline_never():
    """No delays: route 1 arrives 8:20 every time; deadline 8:30 -> 1, deadline 8:10 -> 0."""
    tt = timetable(make_feed(STOPS, FIVE_WAYS))
    sim = mc.simulate(tt, [ride("O", "D", "A1", "8:00")], hms("7:58"))
    assert (sim.arrival_s == hms("8:20")).all()
    on_time = mc.summarise(sim, hms("8:30"))
    assert on_time.p_on_time == 1.0 and on_time.p_miss_first_vehicle == 0.0
    assert on_time.arrival_p05 == on_time.arrival_p95 == hms("8:20")
    assert mc.summarise(sim, hms("8:10")).p_on_time == 0.0


# B reaches X at 8:10 (+5 min late at X, always). Route 3 leaves X at 8:13, 8:16 (short trip to
# Z, not D), 8:20 and 8:30.
FALLBACK_STOPS = {"O": 0.0, "X": 0.05, "Z": 0.07, "D": 0.1}
FALLBACK = [
    ("B", "2", [("O", "8:00"), ("X", "8:10")]),
    ("C1", "3", [("X", "8:13"), ("D", "8:25")]),
    ("CZ", "3", [("X", "8:16"), ("Z", "8:20")]),
    ("C2", "3", [("X", "8:20"), ("D", "8:32")]),
    ("C3", "3", [("X", "8:30"), ("D", "8:42")]),
]


def late_b(trip, stop):
    """B is always 300 s late at X; everything else on time."""
    return [300.0] * 5 if (trip, stop) == ("B", "X") else [0.0] * 5


def test_missed_transfer_falls_back_to_the_next_scheduled_trip_of_the_route():
    """B reaches X at 8:15; with the 120 s minimum the rider is ready at 8:17, misses C1 (8:13),
    skips CZ (does not go to D) and takes C2 (8:20), arriving 8:32."""
    tt = timetable(make_feed(FALLBACK_STOPS, FALLBACK), late_b)
    legs = [ride("O", "X", "B", "8:00"), ride("X", "D", "C1", "8:13")]
    assert [c[0] for c in mc.candidates(tt, legs[1])] == ["C1", "C2", "C3"]
    sim = mc.simulate(tt, legs, hms("7:58"))
    assert (sim.arrival_s == hms("8:32")).all()
    assert not sim.missed[0].any() and sim.missed[1].all()
    assert (sim.boarded_trip[1] == 1).all()  # the second candidate, C2
    rel = mc.summarise(sim, hms("8:30"))
    assert rel.p_miss_transfers == [1.0] and rel.p_on_time == 0.0


def test_transfer_is_made_when_the_bus_is_on_time():
    """Without the delay B reaches X at 8:10, ready 8:12: C1 at 8:13 is caught."""
    tt = timetable(make_feed(FALLBACK_STOPS, FALLBACK))
    sim = mc.simulate(tt, [ride("O", "X", "B", "8:00"), ride("X", "D", "C1", "8:13")], hms("7:58"))
    assert (sim.arrival_s == hms("8:25")).all() and not sim.missed[1].any()


def test_no_later_trip_means_never_arriving():
    """Missing C3, the last trip, leaves no fallback: arrival is inf, p_on_time 0."""
    tt = timetable(make_feed(FALLBACK_STOPS, FALLBACK), late_b)
    sim = mc.simulate(tt, [ride("O", "X", "B", "8:00"), ride("X", "D", "C3", "8:30")], hms("8:20"))
    # B leaves O at 8:00 but the rider only gets there at 8:20: the planned bus is gone.
    rel = mc.summarise(sim, hms("9:00"))
    assert rel.p_never_arrives == 1.0 and rel.p_on_time == 0.0
    assert np.isinf(rel.arrival_p50) and rel.p_miss_first_vehicle == 1.0


def test_late_bus_stays_late_at_all_its_stops():
    """One level per trip and scenario: with the curve at D ten times the curve at Y, the delay
    at D is exactly ten times the delay at Y in every scenario."""
    trips = [("T", "5", [("O", "8:00"), ("Y", "8:10"), ("D", "8:20")])]
    base = np.array([-30.0, 0.0, 30.0, 90.0, 240.0])
    curve = {"O": base * 0, "Y": base, "D": base * 10}
    tt = timetable(make_feed(STOPS, trips), lambda t, s: curve[s])
    to_y = mc.simulate(tt, [ride("O", "Y", "T", "8:00")], hms("7:58"), n=2000)
    to_d = mc.simulate(tt, [ride("O", "D", "T", "8:00")], hms("7:58"), n=2000)
    delay_y = to_y.arrival_s - hms("8:10")
    delay_d = to_d.arrival_s - hms("8:20")
    assert np.allclose(delay_d, np.clip(10 * delay_y, mc.MIN_DELAY_S, mc.MAX_DELAY_S))
    assert np.corrcoef(delay_y, delay_d)[0, 1] > 0.99
    assert delay_y.min() < 0 < delay_y.max()  # the draws cover early and late


def test_a_bus_never_leaves_its_first_stop_early():
    """Curves of -2 min everywhere: the bus still leaves O on time (the rider ready at 8:00
    catches it) but reaches D 2 min early."""
    tt = timetable(make_feed(STOPS, FIVE_WAYS), lambda t, s: [-120.0] * 5)
    sim = mc.simulate(tt, [ride("O", "D", "A1", "8:00")], hms("8:00"))
    assert not sim.missed[0].any() and (sim.arrival_s == hms("8:18")).all()


def test_skytrain_and_walks_stay_on_schedule():
    """A rail trip given a delay curve is still on time; walks take their walking time."""
    tt = timetable(make_feed(STOPS, FIVE_WAYS), lambda t, s: [600.0] * 5, rail=["1"])
    legs = [mc.Leg("walk", "O", "O", walk_s=60), ride("O", "D", "A1", "8:00")]
    sim = mc.simulate(tt, legs, hms("7:58"))
    assert (sim.arrival_s == hms("8:20")).all()


def test_rank_by_p_on_time_then_median_arrival():
    """Higher p_on_time first; ties go to the earlier median arrival."""
    r = [
        mc.Reliability(0.8, 0, 100, 0, None, [], 0),
        mc.Reliability(0.95, 0, 300, 0, None, [], 0),
        mc.Reliability(0.95, 0, 200, 0, None, [], 0),
    ]
    assert mc.rank(r) == [2, 1, 0]


# --- planner integration and latest safe departure -----------------------------------------


def test_plan_reliable_fills_contract_fields_and_ranks():
    """Route 1 is always 15 min late at D (8:35), so the 2+3 transfer (8:25) and route 4 (8:28)
    rank first for a 8:30 deadline; fields are filled for every itinerary."""
    feed = make_feed(STOPS, FIVE_WAYS)
    g = build(feed)
    tt = timetable(feed, lambda t, s: [900.0] * 5 if t.startswith("A") and s == "D" else [0.0] * 5)
    plan = reliable.plan_reliable(
        g, tt, "10000", "10003", hms("7:58"), hms("8:30"), tz=TZ, whole_station=False
    )
    firsts = [it["legs"][0]["route_short_name"] for it in plan.itineraries]
    assert firsts[:2] == ["2", "4"] and "1" in firsts[2:]
    top = plan.itineraries[0]
    assert top["p_on_time"] == 1.0 and top["deadline"] == "2026-11-13T08:30:00-07:00"
    assert top["arrival_quantiles"]["p50"] == "2026-11-13T08:25:00-07:00"
    assert top["transfer_risks"] == [
        {"at_stop_name": "Stop X", "from_route": "2", "to_route": "3", "p_miss": 0.0}
    ]
    route1 = plan.itineraries[firsts.index("1")]
    assert route1["p_on_time"] == 0.0
    assert route1["arrival_quantiles"]["p50"] == "2026-11-13T08:35:00-07:00"
    assert plan.best_p_on_time == 1.0


def test_latest_safe_departure_bisection_on_a_step_function():
    """p is 1 until 8:10, 0.6 until 8:20, then 0: confidence 0.9 -> 8:10, 0.5 -> 8:20, using
    about log2(window) evaluations."""
    calls = []

    def evaluate(t):
        calls.append(t)
        return 1.0 if t <= hms("8:10") else 0.6 if t <= hms("8:20") else 0.0

    strict = latest_safe_departure(evaluate, hms("8:00"), hms("9:00"), 0.9)
    assert strict.departure_s == hms("8:10") and strict.p_on_time == 1.0
    assert len(calls) <= 2 + int(np.ceil(np.log2(60)))
    loose = latest_safe_departure(evaluate, hms("8:00"), hms("9:00"), 0.5)
    assert loose.departure_s == hms("8:20")
    none = latest_safe_departure(lambda t: 0.3, hms("8:00"), hms("9:00"), 0.9)
    assert none.departure_s is None and none.p_on_time == 0.3
    with pytest.raises(ValueError):
        latest_safe_departure(evaluate, hms("8:00"), hms("9:00"), 1.5)


def test_latest_safe_departure_gets_earlier_as_confidence_rises():
    """Route 1 every 5 minutes, 20 min ride, uncertain delays, deadline 8:50: asking for more
    confidence means leaving earlier, and the answer really has that p_on_time."""
    trips = [
        (f"A{m}", "1", [("O", f"8:{m:02d}"), ("D", f"8:{m + 20:02d}")]) for m in range(0, 40, 5)
    ]
    feed = make_feed({"O": 0.0, "D": 0.1}, trips)
    g = build(feed)
    tt = timetable(feed, lambda t, s: [-30.0, 0.0, 60.0, 180.0, 420.0] if s == "D" else [0.0] * 5)
    kw = dict(tz=TZ, whole_station=False, k=2)
    found = {
        c: reliable.find_latest_safe_departure(
            g, tt, "10000", "10001", hms("7:50"), hms("8:50"), c, **kw
        )
        for c in (0.5, 0.9, 0.99)
    }
    times = [found[c].departure_s for c in (0.5, 0.9, 0.99)]
    assert None not in times and times[0] >= times[1] >= times[2] and times[0] > times[2]
    for c, res in found.items():
        assert res.p_on_time >= c
        later = res.departure_s + 60
        assert res.evaluations.get(later, 0.0) < c or later > hms("8:50")


# --- empirical tails in the simulation ------------------------------------------------------


def test_heavy_tail_makes_a_safe_looking_transfer_risky():
    """Bus B is always 2-5 min early at X by its five quantiles, so with linear extrapolation
    the 8:12 connection (rail, on time) is never missed. With real tails where every exceedance
    past q95 is 10 min, the 5% of draws past q95 miss it and have no later trip."""
    early = [-300.0, -240.0, -200.0, -150.0, -120.0]
    tt = timetable(
        make_feed(STOPS, FIVE_WAYS), lambda t, s: early if t == "B" else [0.0] * 5, rail=["3"]
    )
    legs = [ride("O", "X", "B", "8:02"), ride("X", "D", "C", "8:12")]
    thin = mc.summarise(mc.simulate(tt, legs, hms("7:58"), n=4000), hms("8:30"))
    assert thin.p_miss_transfers == [0.0] and thin.p_on_time == 1.0
    tt.tails = tm.TailExceedances(np.full(tm.TAIL_POINTS, 600.0), None, 100, 5, 0)
    heavy = mc.summarise(mc.simulate(tt, legs, hms("7:58"), n=4000), hms("8:30"))
    assert heavy.p_miss_transfers[0] == pytest.approx(0.05, abs=0.012)
    assert heavy.p_never_arrives == pytest.approx(heavy.p_miss_transfers[0])
    assert heavy.p_on_time == pytest.approx(1 - heavy.p_miss_transfers[0])


# --- per-date cache of stop times and quantiles ----------------------------------------------


@pytest.fixture
def cache_setup(tmp_path, monkeypatch):
    """A fake static zip, a model JSON with tails and one booster, and stubs for the parts of
    load_timetable that need real data. Counts the expensive steps."""
    zip_path = tmp_path / "static" / "2026-11-10" / "gtfs.zip"
    zip_path.parent.mkdir(parents=True)
    zip_path.write_bytes(b"zip")
    model = tmp_path / "models" / "quantile_x.json"
    model.parent.mkdir()
    (model.parent / "quantile_x_q05.txt").write_text("booster")
    t = tm.TailExceedances(np.linspace(0, 900, tm.TAIL_POINTS), None, 10, 1, 0)
    model.write_text(
        json.dumps({"model_files": {"q05": "quantile_x_q05.txt"}, tm.RECORD_KEY: t.to_record()})
    )
    feed = make_feed(STOPS, FIVE_WAYS)
    calls = {"feed": 0, "predict": 0}

    def load_feed(path):
        calls["feed"] += 1
        return feed

    def predict(st, day, m):
        calls["predict"] += 1
        return np.tile(SPREAD, (len(st), 1))

    class Model:
        tails = t

    monkeypatch.setattr(mc, "latest_version", lambda folder, day: zip_path)
    monkeypatch.setattr(mc, "load_feed", load_feed)
    monkeypatch.setattr(
        mc, "planner_route_ids", lambda f, targets, rail: (set(f.routes["route_id"]), set())
    )
    monkeypatch.setattr(mc.ConformalQuantiles, "load", classmethod(lambda cls, p: Model()))
    monkeypatch.setattr(mc, "stop_event_quantiles", predict)
    cfg = {
        "planner": {"rail_routes": []},
        "target_routes": {"bus": ["1"]},
        "paths": {"static_dir": "static"},
    }
    return cfg, model, calls


def test_quantile_cache_is_written_once_and_read_back(tmp_path, cache_setup):
    """The first load predicts and writes <cache>/delay_quantiles/<date>_<version>_<key>.parquet;
    the second reads it without parsing the GTFS or predicting, and builds the same timetable
    (tails from the model JSON)."""
    cfg, model, calls = cache_setup
    cache = tmp_path / "cache"
    first = mc.load_timetable(cfg, tmp_path, FRI, model, cache_dir=cache)
    files = list((cache / "delay_quantiles").glob("*.parquet"))
    assert len(files) == 1 and files[0].name.startswith("2026-11-13_2026-11-10_")
    second = mc.load_timetable(cfg, tmp_path, FRI, model, cache_dir=cache)
    assert calls == {"feed": 1, "predict": 1}
    assert first.trips.keys() == second.trips.keys()
    for trip_id, a in first.trips.items():
        b = second.trips[trip_id]
        assert np.array_equal(a.quantiles, b.quantiles) and a.route_id == b.route_id
        assert np.array_equal(a.departure_s, b.departure_s) and a.is_bus == b.is_bus
    assert first.departures == second.departures
    assert np.allclose(second.tails.upper, first.tails.upper, atol=0.05)
    mc.load_timetable(cfg, tmp_path, FRI, model)  # no cache_dir: always recomputed
    assert calls == {"feed": 2, "predict": 2}


def test_quantile_cache_key_changes_with_the_model_and_routes(tmp_path, cache_setup):
    """Retraining (new booster bytes) or other target routes give a new cache file."""
    cfg, model, _ = cache_setup
    zip_path = tmp_path / "static" / "2026-11-10" / "gtfs.zip"

    def path():
        return mc.quantile_cache_path(tmp_path, FRI, zip_path, model, cfg)

    base = path()
    assert path() == base
    (model.parent / "quantile_x_q05.txt").write_text("retrained booster")
    after_booster = path()
    cfg["target_routes"]["bus"].append("2")
    after_routes = path()
    assert len({base, after_booster, after_routes}) == 3


# --- clutter filter -------------------------------------------------------------------------


def test_drop_clutter_by_extra_transfers_and_lateness():
    """The best (position 0) is kept; more than 2 transfers above it or a median arrival over
    30 min after it is dropped; never arriving counts as late; None turns a rule off."""
    transfers = [1, 3, 4, 0, 1, 1]
    arrivals = [hms("8:30"), hms("8:40"), hms("8:35"), hms("9:00"), hms("9:01"), np.inf]
    assert reliable.drop_clutter(transfers, arrivals) == [0, 1, 3]
    assert reliable.drop_clutter(transfers, arrivals, max_extra_transfers=None) == [0, 1, 2, 3]
    assert reliable.drop_clutter(transfers, arrivals, max_later_s=None) == [0, 1, 3, 4, 5]
    assert reliable.drop_clutter(transfers, arrivals, None, None) == list(range(6))
    assert reliable.drop_clutter([5, 0], [np.inf, hms("9:00")]) == [0, 1]  # best never arrives
    assert reliable.drop_clutter([], []) == []


def test_plan_reliable_drops_clutter_and_counts_it():
    """No delays, deadline 8:30: route 1 (8:20, one seat) ranks first. Allowing 10 min later
    and no extra transfer drops the 2+3 transfer (8:25) and routes 5 (8:35) and 6 (8:40)."""
    feed = make_feed(STOPS, FIVE_WAYS)
    g = build(feed)
    tt = timetable(feed)
    kw = dict(tz=TZ, whole_station=False)
    every = reliable.plan_reliable(
        g,
        tt,
        "10000",
        "10003",
        hms("7:58"),
        hms("8:30"),
        max_extra_transfers=None,
        max_later_s=None,
        **kw,
    )
    assert len(every.itineraries) == 5 and every.dropped == 0
    lean = reliable.plan_reliable(
        g,
        tt,
        "10000",
        "10003",
        hms("7:58"),
        hms("8:30"),
        max_extra_transfers=0,
        max_later_s=600,
        **kw,
    )
    routes = [[leg["route_short_name"] for leg in it["legs"]] for it in lean.itineraries]
    assert routes == [["1"], ["4"]] and lean.dropped == 3
    assert len(lean.reliabilities) == 2


# --- origin buffer and the latest safe departure search -------------------------------------


def test_rider_waiting_from_ready_s_catches_an_early_bus():
    """Route 5 always leaves Y 90 s early (Y is not its first stop). A rider at Y from the
    scheduled time misses it; one there 2 minutes before catches it."""
    feed = make_feed(STOPS, FIVE_WAYS)
    g = build(feed)
    tt = timetable(feed, lambda t, s: [-90.0] * 5 if t == "F" else [0.0] * 5)
    kw = dict(tz=TZ, whole_station=False, k=1)
    late = reliable.plan_reliable(g, tt, "10001", "10003", hms("8:15"), hms("8:40"), **kw)
    assert late.reliabilities[0].p_miss_first_vehicle == 1.0
    early = reliable.plan_reliable(
        g, tt, "10001", "10003", hms("8:15"), hms("8:40"), ready_s=hms("8:13"), **kw
    )
    assert early.reliabilities[0].p_miss_first_vehicle == 0.0
    assert early.itineraries[0]["p_on_time"] == 1.0


def route_every_5_minutes():
    """Route 1 from O every 5 minutes 8:00-8:35, 20 min ride to D."""
    trips = [
        (f"A{m}", "1", [("O", f"8:{m:02d}"), ("D", f"8:{m + 20:02d}")]) for m in range(0, 40, 5)
    ]
    return make_feed({"O": 0.0, "D": 0.1}, trips)


def test_latest_safe_departure_is_when_to_be_at_the_stop_before_the_bus():
    """No delays, deadline 8:50: the 8:30 bus is the last on time. With a 2-minute buffer be at
    the stop by 8:28 for it; with no buffer, by 8:30. At 8:29 only the 8:35 bus is left."""
    feed = route_every_5_minutes()
    g, tt = build(feed), timetable(feed)
    kw = dict(tz=TZ, whole_station=False)
    found = reliable.find_latest_safe_departure(
        g, tt, "10000", "10001", hms("7:50"), hms("8:50"), 0.9, **kw
    )
    assert found.departure_s == hms("8:28") and found.origin_buffer_s == 120
    assert found.first_vehicle == reliable.FirstVehicle("1", "Stop O", "2026-11-13T08:30:00-07:00")
    assert found.evaluations[hms("8:29")] == 0.0
    assert found.first_vehicles[hms("8:29")].scheduled_departure.endswith("08:35:00-07:00")
    no_buffer = reliable.find_latest_safe_departure(
        g, tt, "10000", "10001", hms("7:50"), hms("8:50"), 0.9, origin_buffer_s=0, **kw
    )
    assert no_buffer.departure_s == hms("8:30")
    with pytest.raises(ValueError):
        reliable.find_latest_safe_departure(
            g, tt, "10000", "10001", hms("7:50"), hms("8:50"), 0.9, origin_buffer_s=-1, **kw
        )


def test_latest_safe_departure_search_uses_the_penalty_method_with_k_3(monkeypatch):
    """Every replan runs the penalty method only (never Yen's fallback) with 3 itineraries,
    whatever k the caller asked for."""
    feed = route_every_5_minutes()
    g, tt = build(feed), timetable(feed)
    ks = []
    real = reliable.k_paths_penalty

    def penalty_only(*args, **kwargs):
        ks.append(args[4])
        return real(*args, **kwargs)

    def no_yen(*args, **kwargs):
        raise AssertionError("the search must not run k_paths (with Yen's fallback)")

    monkeypatch.setattr(reliable, "k_paths_penalty", penalty_only)
    monkeypatch.setattr(reliable, "k_paths", no_yen)
    found = reliable.find_latest_safe_departure(
        g, tt, "10000", "10001", hms("7:50"), hms("8:50"), 0.9, tz=TZ, whole_station=False, k=5
    )
    assert found.departure_s == hms("8:28")
    assert ks and set(ks) == {reliable.SEARCH_K} and reliable.SEARCH_K == 3


def test_a_ride_over_only_a_dwell_edge_is_left_out_of_the_legs():
    """Boarding at a stop's arrival node and getting off at its departure node (a dwell edge)
    moves nowhere: legs_from_path drops it, so the next ride starts from that stop."""
    g = build(make_feed(STOPS, FIVE_WAYS))
    o, x, d = (g.stop_ids.index(s) for s in ("O", "X", "D"))
    b, c = g.trip_ids.index("B"), g.trip_ids.index("C")

    class FakePath:
        steps = [
            ("ride", b, o, hms("8:02"), x, hms("8:10")),
            ("ride", c, x, hms("8:11"), x, hms("8:12")),  # dwell only
            ("ride", c, x, hms("8:12"), d, hms("8:25")),
        ]

    # Steps 2 and 3 are the same trip, so they merge into one leg X->D (kept).
    legs = mc.legs_from_path(g, FakePath())
    assert [(leg.trip_id, leg.from_stop, leg.to_stop) for leg in legs] == [
        ("B", "O", "X"),
        ("C", "X", "D"),
    ]
    FakePath.steps = FakePath.steps[:2] + [("walk", None, x, hms("8:12"), d, hms("8:40"))]
    legs = mc.legs_from_path(g, FakePath())
    assert [leg.kind for leg in legs] == ["ride", "walk"]
