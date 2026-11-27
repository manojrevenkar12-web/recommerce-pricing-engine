"""Electronics: simulator, forecasts, price response, engine, plan, brief. Fast (no pipeline mark)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from rpe.config import load
from rpe.devices import brief as B
from rpe.devices import elasticity as E
from rpe.devices import forecast as F
from rpe.devices import plan as P
from rpe.devices.data import from_view
from rpe.devices.policy import Engine, expected_sales, fit
from rpe.devices.rules import price_test, rule_decisions
from rpe.sim.devices import DeviceMarket, _woy

SRC = Path(__file__).resolve().parents[1] / "src" / "rpe"


def small_cfg(history: int = 90, forward: int = 6) -> dict:
    cfg = copy.deepcopy(load("devices_world"))
    cfg["weeks_history"] = history
    cfg["weeks_forward"] = forward
    cfg["wind_down_weeks"] = 2
    cfg["lines"] = [ln for ln in cfg["lines"] if ln["category"] in ("smartphones", "tablets")][:5]
    return cfg


@pytest.fixture(scope="module")
def small():
    mk = DeviceMarket(5, small_cfg())
    for _ in range(mk.H):
        mk.step(rule_decisions(mk.view(), with_tests=True))
    woy = np.array([_woy(d) for d in mk.dates])
    return mk, from_view(mk.view(), woy), woy


def test_device_code_never_reads_the_truth():
    offenders = []
    for p in (SRC / "devices").rglob("*.py"):
        if re.search(r"\bTRUTH\b|data/truth|devices_world|world\.yaml|rpe\.sim|from rpe\.evaluation|\.truth\b|\.market\b", p.read_text()):
            offenders.append(p.name)
    assert offenders == []


def test_simulator_is_deterministic_and_launches_drop_prices():
    a, b = DeviceMarket(3, small_cfg()), DeviceMarket(3, small_cfg())
    assert np.allclose(np.nan_to_num(a.market), np.nan_to_num(b.market))
    cfg = a.cfg
    drops = []
    for m in range(a.M):
        s = int(a.cat.successor_launch_week.iat[m])
        if 4 < s < a.T - 4 and np.isfinite(a.market[m, s - 5]):
            drops.append(a.market[m, s + 3] / a.market[m, s - 5] - 1)
    assert drops and np.median(drops) < -0.06  # the successor jump (8-12%) plus anticipation
    assert cfg["categories"]["smartphones"]["jump"] > 0


def test_forked_markets_meet_the_same_buyers():
    mk = DeviceMarket(4, small_cfg())
    for _ in range(30):
        mk.step(rule_decisions(mk.view()))
    a, b = mk.fork(), mk.fork()
    d = rule_decisions(a.view())
    ua = a.step(d)["units"]
    ub = b.step(rule_decisions(b.view()))["units"]
    assert (ua == ub).all()


def test_successor_is_hidden_until_announced(small):
    _, hist, _ = small
    cat = hist.cat
    s = cat.successor_launch_week
    m = int(np.argmin(np.where(s < 5000, s, 10**9)))
    assert np.isnan(cat.successor_known(int(s[m]) - 5)[m])
    assert cat.successor_known(int(s[m]) - 3)[m] == s[m]


def test_demand_features_do_not_look_ahead(small):
    _, hist, _ = small
    o = 70
    rows = F.demand_rows(hist, np.array([o]))
    h2 = copy.deepcopy(hist)
    h2.units[:, :, o:] = 999
    h2.stock[:, :, o + 1 :] = 999
    rows2 = F.demand_rows(h2, np.array([o]))
    cols = [c for c in F.DEMAND_FEATURES if c != "rel"]
    pd.testing.assert_frame_equal(rows[cols], rows2[cols])


def test_classical_baselines():
    Y = np.tile(np.array([3.0] * 40), (2, 1))
    assert np.allclose(F.ets_damped(Y, 40, np.array([1, 4])), 3.0, atol=0.05)
    Yi = np.zeros((1, 52))
    Yi[0, ::4] = 4.0
    assert abs(F.tsb(Yi, 52)[0] - 1.0) < 0.35  # one sale of 4 every four weeks


def test_censored_poisson_recovers_a_slope_through_sold_out_weeks():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.choice(np.log([0.9, 0.95, 1.0, 1.05, 1.1]), n)
    base = rng.normal(1.5, 0.3, n)
    lam = np.exp(base - 4.0 * x)
    demand = rng.poisson(lam)
    stock = rng.integers(2, 8, n)
    sold = np.minimum(demand, stock)
    X = sparse.csr_matrix(np.column_stack([x, base, np.ones(n)]))
    b, _ = E._censored_poisson(X, sold.astype(float), stock.astype(float))
    assert abs(-b[0] - 4.0) < 0.4
    # ignoring the cap would understate the response
    keep = sold < stock
    naive = np.polyfit(x[keep], np.log(sold[keep] + 0.5) - base[keep], 1)[0]
    assert -naive < -b[0]


def test_pooling_shrinks_towards_the_mean():
    est = {"a": 2.0, "b": 6.0, "c": 4.0}
    se = {"a": 1.0, "b": 1.0, "c": 0.1}
    p = E.pool(est, se)
    assert 2.0 < p["a"] < 4.0 and 4.0 < p["b"] < 6.0 and abs(p["c"] - 4.0) < 0.1


def test_test_cells_are_reproducible_and_a_quarter_of_devices():
    ids = np.arange(4000)
    i1, m1 = price_test(ids, 12)
    i2, m2 = price_test(ids, 13)  # same four-week cell
    assert (i1 == i2).all() and (m1 == m2).all()
    assert 0.22 < i1.mean() < 0.28


def test_expected_sales_matches_simulation():
    rng = np.random.default_rng(1)
    for r, n in [(3.0, 2), (3.0, 10), (0.4, 1)]:
        sim = np.minimum(rng.poisson(r, 200_000), n).mean()
        assert abs(expected_sales(np.array([r]), np.array([float(n)]))[0] - sim) < 0.02


def test_engine_runs_inside_its_guardrails(small):
    mk, hist, woy = small
    el = {"smartphones": 4.5, "tablets": 4.0}
    art = fit(hist, el, E.acceptance(hist), woy)
    eng = Engine(art)
    g = load("devices_pricing")["guardrails"]
    m = mk.fork()
    for _ in range(4):
        v = m.view()
        d = eng(v)
        ok = np.isfinite(v.comp_low) & (d.sell_price > 0)
        r = d.sell_price[ok] / v.comp_low[ok]
        assert (r >= g["sell_vs_competitor"][0] - 1e-9).all() and (r <= g["sell_vs_competitor"][1] + 1e-9).all()
        b = d.buy & np.isfinite(v.quote)
        k = d.offer[b] / v.quote[b]
        assert (k >= g["offer_vs_quote"][0] - 1e-9).all() and (k <= g["offer_vs_quote"][1] + 1e-9).all()
        m.step(d)
    assert len(eng.log) == 4 and {"resale", "resale_p10", "weeks_to_successor"} <= set(eng.log[0].columns)


def test_plan_respects_capacity_and_dependencies():
    cfg = load("team")
    p = P.plan({"devices.engine_vs_rules": 40000, "devices.engine_vs_no_forecast": 20000, "devices.engine_vs_naive_elasticity": 15000}, cfg)
    chosen = {c["id"] for c in p["chosen"]}
    assert p["used_weeks"] <= p["capacity_weeks"]
    for c in p["chosen"]:
        assert set(c.get("depends_on", [])) <= chosen
    assert all(d["why"] for d in p["deferred"])
    assert p["one_more_data_scientist"]["extra_expected_value"] >= 0
    assert "Not this quarter" in P.markdown(p)


def test_brief_rejects_numbers_that_are_not_in_the_facts():
    f = {
        "week": 3,
        "date": "2026-09-07",
        "buying_devices": 40,
        "live_devices": 90,
        "devices": [
            {
                "device": "Aurel Phone 7",
                "category": "smartphones",
                "offer_eur": 355,
                "offer_prev_eur": 412,
                "buying": True,
                "was_buying": True,
                "sell_vs_lowest_competitor_pct": -3,
                "weeks_to_successor_launch": 2,
                "expected_resale_change_pct": -11,
                "pessimistic_resale_change_pct": -15,
                "weeks_until_sold": 4,
                "stock_cover_weeks": 5,
            }
        ],
    }
    t = B.template(f)
    assert "412 -> 355 EUR" in t and B.grounded(t, f)[0]
    ok, bad = B.grounded(t + " Margins will rise by 27%.", f)
    assert not ok and "27" in bad


def test_committed_results_pass_their_gate_and_lock():
    from rpe.evaluation import devices as D

    p = D.OUT / "dev.json"
    if not p.exists():
        pytest.skip("run `rpe devices dev` first")
    ok, lines = D.gate(json.loads(p.read_text())["summary"])
    assert ok, [ln for ln in lines if ln["blocking"] and not ln["passed"]]
    if (D.OUT / "heldout.json").exists():
        assert D.check_heldout()[0]
