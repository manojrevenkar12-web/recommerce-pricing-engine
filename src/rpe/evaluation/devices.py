"""`rpe devices`: the electronics evaluation, scored against the simulator's truth.

Per world seed:
1. simulate 182 weeks under today's rules with the randomised test programme (the export);
2. forecasting backtest (rolling origin over the last year: demand and resale price);
3. price response three ways (randomised, naive, double ML) against the true elasticity;
4. the A/B design question: randomise by grade (SKU) or by device, against the true global effect;
5. policies forward 26 weeks from the same market state (same buyers, sellers and prices):
   rules, the engine, and two ablations (no price forecast; naive elasticity).

Dev seeds can be rerun at will. Held-out seeds are run once: `rpe devices heldout` refuses to
overwrite reports/devices/heldout.json unless forced with a written reason, and `rpe devices check`
verifies the stored result against its lock."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from rpe.config import REPORTS, load
from rpe.devices import elasticity as E
from rpe.devices import forecast as F
from rpe.devices.data import from_view
from rpe.devices.policy import Engine, Rules, fit
from rpe.devices.rules import rule_decisions
from rpe.hashing import hash_uniform
from rpe.sim.devices import DeviceMarket, _woy

OUT = REPORTS / "devices"


def _history(seed: int) -> tuple[DeviceMarket, Any, np.ndarray]:
    mk = DeviceMarket(seed)
    for _ in range(mk.H):
        mk.step(rule_decisions(mk.view(), with_tests=True))
    woy = np.array([_woy(d) for d in mk.dates])
    return mk, from_view(mk.view(), woy), woy


def _rel_err(est: dict[str, float], truth: dict[str, float]) -> float:
    return float(np.mean([abs(est[c] / truth[c] - 1) for c in truth if c in est]))


# ---------------------------------------------------------------------------------------------
def forecasting(mk: DeviceMarket, hist: Any) -> dict[str, Any]:
    origins = np.arange(mk.H - 52, mk.H - 7, 4)
    df = F.backtest_demand(hist, origins)
    out: dict[str, Any] = {"origins": len(origins), "demand": F.demand_metrics(df)}
    out["demand_champion_vs_snaive"] = {w: F.paired_bootstrap(df[df.window == w], "lgbm", "snaive") for w in ("normal", "launch")}
    out["demand_champion_vs_ets"] = {w: F.paired_bootstrap(df[df.window == w], "lgbm", "ets") for w in ("normal", "launch")}
    pr = F.backtest_price(hist, np.arange(mk.H - 52, mk.H - 7, 2))
    lm = np.log(mk.truth.market)
    pr["true"] = lm[pr.m, pr.w] - lm[pr.m, pr.o - 1]
    price: dict[str, Any] = {}
    for key, sub in (("launch_inside", pr[pr.launch_inside]), ("no_launch", pr[~pr.launch_inside])):
        price[key] = {
            "rows": len(sub),
            **{c: round(float((sub[c] - sub["true"]).abs().mean()), 4) for c in ("flat", "decay", "lgbm")},
            "coverage_80": round(float(((sub["true"] >= sub.lgbm_q10) & (sub["true"] <= sub.lgbm_q90)).mean()), 4),
        }
    out["price"] = price
    return out


def price_example(mk: DeviceMarket, hist: Any) -> dict[str, Any] | None:
    """One device's true price around its successor launch, with the forecasts made four weeks
    before (for the dashboard)."""
    s1 = mk.cat.successor_launch_week.to_numpy()
    jump = np.array([mk.cfg["categories"][c]["jump"] for c in mk.cat.category])
    cand = np.nonzero((s1 >= mk.H - 40) & (s1 <= mk.H - 13) & np.isfinite(mk.market[:, mk.H - 1]))[0]
    if len(cand) == 0:
        return None
    m = int(cand[np.argmax(jump[cand] * mk.cat.new_price.to_numpy()[cand])])
    o = int(s1[m] - 4)
    model = F.train_price(hist, o)
    rows = F.price_rows(hist, np.array([o]), np.arange(1, 13))
    rows = rows[rows.m == m]
    pred = model.predict(rows)
    base = float(hist.ref[m, o - 1])
    weeks = list(range(o - 8, o + 12))
    truth_scale = base / float(mk.market[m, o - 1])  # show the truth on the observed reference's scale
    fc = {
        int(w): (float(base * np.exp(a)), float(base * np.exp(b)), float(base * np.exp(c)))
        for w, a, b, c in zip(rows.w, pred.lgbm, pred.lgbm_q10, pred.lgbm_q90, strict=True)
    }
    return {
        "device": str(mk.cat.name.iat[m]),
        "origin": o,
        "launch_week": int(s1[m]),
        "weeks": weeks,
        "true": [float(mk.market[m, w] * truth_scale) for w in weeks],
        "flat": [base if w >= o else None for w in weeks],
        "p50": [fc[w][0] if w in fc else None for w in weeks],
        "q10": [fc[w][1] if w in fc else None for w in weeks],
        "q90": [fc[w][2] if w in fc else None for w in weeks],
    }


def price_response(mk: DeviceMarket, hist: Any) -> tuple[dict[str, Any], E.Estimate, E.Estimate]:
    dw = E.device_weeks(hist)
    r = E.randomised(hist)
    n = E.naive(dw)
    d = E.dml(dw)
    truth = mk.truth.elasticity
    res = {
        "truth": truth,
        "randomised": {**r.as_dict(), "first_stage": {k: round(v, 3) for k, v in r.first_stage.items()}},  # type: ignore[attr-defined]
        "naive": n.as_dict(),
        "dml": d.as_dict(),
        "mean_abs_rel_error": {
            "randomised_pooled": round(_rel_err(r.pooled or {}, truth), 4),
            "randomised_raw": round(_rel_err(r.by_category, truth), 4),
            "naive": round(_rel_err(n.by_category, truth), 4),
            "dml": round(_rel_err(d.by_category, truth), 4),
        },
    }
    return res, r, n


# ---------------------------------------------------------------------------------------------
def _run_forward(mk: DeviceMarket, weeks: int, price_mult: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = mk.fork()
    units = np.zeros((m.M, m.G))
    for _ in range(weeks):
        units += m.step(rule_decisions(m.view(), price_mult=price_mult))["units"]
    return units, m.stock


def ab_design(mk: DeviceMarket, weeks: int = 6, cut: float = 0.95, reps: int = 16, seed_salt: int = 0) -> dict[str, Any]:
    """A 5% price cut, tested two ways, against the true effect of cutting every price."""
    M, G = mk.M, mk.G
    live = np.isfinite(mk.market[:, mk.H]) & ((mk.H - mk.cat.launch_week.to_numpy()) >= 8)
    base, _ = _run_forward(mk, weeks, np.ones((M, G)))
    allc, _ = _run_forward(mk, weeks, np.full((M, G), cut))
    true_lift = float(allc[live].sum() / base[live].sum() - 1)
    pre = np.stack(mk.history["units"][-weeks:], 2).sum(2)
    res: dict[str, Any] = {"true_lift": round(true_lift, 4), "weeks": weeks, "cut": cut, "designs": {}}
    for design in ("by_grade", "by_device"):
        lifts, covered, lifts_cuped = [], [], []
        for r in range(reps):
            salt = 9100 + 37 * r + seed_salt
            if design == "by_grade":
                arm = hash_uniform(np.arange(M)[:, None], np.arange(G)[None, :], salt) < 0.5
            else:
                arm = np.broadcast_to((hash_uniform(np.arange(M), salt) < 0.5)[:, None], (M, G))
            u, _ = _run_forward(mk, weeks, np.where(arm, cut, 1.0))
            if design == "by_grade":
                y, x, t = u[live].ravel(), pre[live].ravel(), arm[live].ravel()
            else:
                y, x, t = u[live].sum(1), pre[live].sum(1), arm[live][:, 0]
            yt, yc = y[t], y[~t]
            lift = yt.mean() / yc.mean() - 1
            se = np.sqrt(yt.var(ddof=1) / len(yt) / yc.mean() ** 2 + yt.mean() ** 2 * yc.var(ddof=1) / len(yc) / yc.mean() ** 4)
            theta = np.cov(y, x)[0, 1] / x.var(ddof=1) if x.var() > 0 else 0.0
            ya = y - theta * (x - x.mean())
            lift_c = ya[t].mean() / ya[~t].mean() - 1
            lifts.append(lift)
            lifts_cuped.append(lift_c)
            covered.append(abs(lift - true_lift) <= 1.96 * se)
        res["designs"][design] = {
            "mean_lift": round(float(np.mean(lifts)), 4),
            "bias": round(float(np.mean(lifts) - true_lift), 4),
            "bias_rel": round(float(np.mean(lifts) / true_lift - 1), 4) if true_lift else None,
            "ci_coverage": round(float(np.mean(covered)), 4),
            "sd_lift": round(float(np.std(lifts)), 4),
            "sd_lift_cuped": round(float(np.std(lifts_cuped)), 4),
        }
    return res


# ---------------------------------------------------------------------------------------------
def guarded(policy: Any, counter: dict[str, int]) -> Any:
    """Checks every decision against the guardrails, independently of the engine's own clipping."""
    g = load("devices_pricing")["guardrails"]
    lo, hi = g["sell_vs_competitor"]
    olo, ohi = g["offer_vs_quote"]

    def wrapped(v: Any) -> Any:
        d = policy(v)
        ok = np.isfinite(v.comp_low) & (d.sell_price > 0)
        r = np.where(ok, d.sell_price / np.where(ok, v.comp_low, 1.0), 1.0)
        counter["prices_checked"] += int(ok.sum())
        counter["price_outside"] += int(((r < lo - 1e-9) | (r > hi + 1e-9)).sum())
        q = v.quote
        b = np.asarray(d.buy, bool) & np.isfinite(q) & np.isfinite(d.offer)
        k = np.where(b, d.offer / np.where(b, q, 1.0), 1.0)
        counter["offers_checked"] += int(b.sum())
        counter["offer_outside"] += int(((k < olo - 1e-9) | (k > ohi + 1e-9)).sum())
        return d

    return wrapped


def run_policy(mk: DeviceMarket, policy: Any, check: bool = False) -> dict[str, Any]:
    """26 weeks of the policy, then a common wind-down: no buying, rule prices, same buyers; stock
    left after it is sold in bulk. Value = cash over both periods + bulk value - the opening stock
    valued the same way (so both policies start from zero)."""
    from rpe.devices.rules import rule_decisions as rules_now

    m = mk.fork()
    m.ledger = type(m.ledger)()
    received_before = len(m.received)
    fee = float(load("devices_pricing")["costs"]["payment_fee"])
    handling = float(load("devices_pricing")["costs"]["handling_per_sale"])
    counter = {"prices_checked": 0, "price_outside": 0, "offers_checked": 0, "offer_outside": 0}
    pol = guarded(policy, counter) if check else policy
    for _ in range(m.F):
        m.step(pol(m.view()))
    L = m.ledger
    cash_period = L.cash
    stock_at_end = int((m.stock + m.in_transit).sum())
    market_value_at_end = m.end_stock_value(fee, handling)
    s1 = m.cat.successor_launch_week.to_numpy()
    pre_launch = 0
    for k, got in enumerate(m.received[received_before:]):
        wk = m.H + k
        pre_launch += int(got[(s1 - 4 <= wk) & (wk < s1)].sum())
    snap = {
        "sold": L.sold,
        "bought": L.bought,
        "underwater": L.underwater,
        "revenue": L.revenue,
        "stock_weeks": L.stock_weeks,
        "after": L.sold_after_launch_bought_before,
    }
    while m.t < m.T:
        d = rules_now(m.view())
        d.buy = np.zeros_like(d.buy)
        m.step(d)
    value = L.cash + m.bulk_value()
    return {
        "value": round(value, 0),
        "cash_26w": round(cash_period, 0),
        "wind_down_cash": round(L.cash - cash_period, 0),
        "bulk_value": round(m.bulk_value(), 0),
        "stock_at_26w": stock_at_end,
        "stock_at_26w_market_value": round(market_value_at_end, 0),
        "revenue_26w": round(snap["revenue"], 0),
        "sold_26w": snap["sold"],
        "bought_26w": snap["bought"],
        "underwater_share": round(L.underwater / max(L.sold, 1), 4),
        "bought_in_4_weeks_before_launch": pre_launch,
        "sold_after_launch_bought_before": snap["after"],
        "avg_stock_26w": round(snap["stock_weeks"] / m.F, 1),
        "margin_per_device_26w": round(cash_period / max(snap["sold"], 1), 2),
        **({"guardrails": counter} if check else {}),
    }


def policies(mk: DeviceMarket, hist: Any, woy: np.ndarray, r: E.Estimate, n: E.Estimate) -> tuple[dict[str, Any], Engine]:
    acc = E.acceptance(hist)
    art = fit(hist, r.pooled or r.by_category, acc, woy)
    runs: dict[str, Any] = {"rules": run_policy(mk, Rules())}
    engine = Engine(art)
    runs["engine"] = run_policy(mk, engine, check=True)
    runs["engine_without_price_forecast"] = run_policy(mk, Engine(replace(art, flat_path=True, name="no_forecast")))
    runs["engine_with_naive_elasticity"] = run_policy(mk, Engine(replace(art, elasticity=n.by_category, name="naive_elasticity")))
    base = runs["rules"]["value"]
    for v in runs.values():
        v["vs_rules_pct"] = round(100 * (v["value"] / base - 1), 2) if base else None
    return {"runs": runs, "acceptance": {k: v for k, v in acc.items()}}, engine


def run_seed(seed: int) -> dict[str, Any]:
    mk, hist, woy = _history(seed)
    fc = forecasting(mk, hist)
    pr, r, n = price_response(mk, hist)
    ab = ab_design(mk)
    pol, engine = policies(mk, hist, woy, r, n)
    log = engine.log
    brief_rows = None
    if log:
        import pandas as pd

        lg = pd.concat(log, ignore_index=True)
        lg["date"] = [mk.dates[w].isoformat() for w in lg.week]
        brief_rows = lg.to_dict(orient="list")
    return {
        "seed": seed,
        "devices": int(mk.M),
        "forecasting": fc,
        "price_example": price_example(mk, hist),
        "price_response": pr,
        "ab_design": ab,
        "policies": pol,
        "_engine_log": brief_rows,
    }


# ---------------------------------------------------------------------------------------------
def summarise(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(path: list[str]) -> float:
        vals = []
        for s in per_seed:
            x: Any = s
            for p in path:
                x = x[p]
            vals.append(float(x))
        return round(float(np.mean(vals)), 4)

    def interval(vals: list[float]) -> list[float]:
        v = np.array(vals)
        if len(v) < 2:
            return [round(float(v.mean()), 2)] * 2
        se = v.std(ddof=1) / np.sqrt(len(v))
        return [round(float(v.mean() - 2.0 * se), 2), round(float(v.mean() + 2.0 * se), 2)]

    guard = {
        k: int(sum(s["policies"]["runs"]["engine"]["guardrails"][k] for s in per_seed))
        for k in per_seed[0]["policies"]["runs"]["engine"]["guardrails"]
    }
    pols = per_seed[0]["policies"]["runs"].keys()
    pol_summary: dict[str, dict[str, Any]] = {}
    for p in pols:
        rows = [s["policies"]["runs"][p] for s in per_seed]
        pol_summary[p] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0] if isinstance(rows[0][k], (int, float))}
        pol_summary[p]["vs_rules_pct_interval"] = interval([r["vs_rules_pct"] for r in rows])
        pol_summary[p]["value_per_seed"] = [r["value"] for r in rows]

    def pooled(key: str, w: str) -> dict[str, float]:
        """Mean of the per-world improvements and a pooled lower bound (per-world standard errors
        read off their bootstrap intervals): launch weeks are few in any one world."""
        b = [s["forecasting"][key][w] for s in per_seed]
        m = float(np.mean([x["improvement"] for x in b]))
        se = float(np.sqrt(sum(((x["hi"] - x["lo"]) / 3.92) ** 2 for x in b)) / len(b))
        return {"mean": round(m, 4), "pooled_lo": round(m - 1.96 * se, 4), "min_lo": round(min(x["lo"] for x in b), 4)}

    fcm: dict[str, dict[str, Any]] = {}
    for win in ("normal", "launch"):
        fcm[win] = {m: {k: mean(["forecasting", "demand", win, m, k]) for k in ("wape", "bias", "coverage_80")} for m in F.MODELS}
        fcm[win]["rows"] = int(sum(s["forecasting"]["demand"][win]["rows"] for s in per_seed))
    return {
        "seeds": [s["seed"] for s in per_seed],
        "forecast_demand": fcm,
        "forecast_demand_improvement_vs_snaive": {w: pooled("demand_champion_vs_snaive", w) for w in ("normal", "launch")},
        "forecast_demand_improvement_vs_ets": {w: pooled("demand_champion_vs_ets", w) for w in ("normal", "launch")},
        "forecast_price": {
            k: {m: mean(["forecasting", "price", k, m]) for m in ("flat", "decay", "lgbm", "coverage_80")}
            for k in ("launch_inside", "no_launch")
        },
        "price_response_error": {
            k: mean(["price_response", "mean_abs_rel_error", k]) for k in ("randomised_pooled", "randomised_raw", "naive", "dml")
        },
        "ab_design": {
            "true_lift": mean(["ab_design", "true_lift"]),
            **{
                d: {k: mean(["ab_design", "designs", d, k]) for k in ("mean_lift", "bias_rel", "ci_coverage", "sd_lift", "sd_lift_cuped")}
                for d in ("by_grade", "by_device")
            },
        },
        "policies": pol_summary,
        "guardrails": guard,
        "measured_eur_26w": {
            "devices.engine_vs_rules": round(
                float(np.mean([s["policies"]["runs"]["engine"]["value"] - s["policies"]["runs"]["rules"]["value"] for s in per_seed])), 0
            ),
            "devices.engine_vs_no_forecast": round(
                float(
                    np.mean(
                        [
                            s["policies"]["runs"]["engine"]["value"] - s["policies"]["runs"]["engine_without_price_forecast"]["value"]
                            for s in per_seed
                        ]
                    )
                ),
                0,
            ),
            "devices.engine_vs_naive_elasticity": round(
                float(
                    np.mean(
                        [
                            s["policies"]["runs"]["engine"]["value"] - s["policies"]["runs"]["engine_with_naive_elasticity"]["value"]
                            for s in per_seed
                        ]
                    )
                ),
                0,
            ),
        },
    }


def evaluate(seeds: list[int], workers: int = 1) -> dict[str, Any]:
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            per_seed = list(ex.map(run_seed, seeds))
    else:
        per_seed = [run_seed(s) for s in seeds]
    logs = {s["seed"]: s.pop("_engine_log") for s in per_seed}
    return {"summary": summarise(per_seed), "per_seed": per_seed, "_logs": logs}


def measures(sm: dict[str, Any]) -> dict[str, float]:
    pol = sm["policies"]
    eng, rules = pol["engine"], pol["rules"]
    vs = lambda p: round(100 * (np.mean(pol["engine"]["value_per_seed"]) / np.mean(pol[p]["value_per_seed"]) - 1), 2)  # noqa: E731
    return {
        "demand_launch_gain_vs_seasonal_naive_lo": sm["forecast_demand_improvement_vs_snaive"]["launch"]["pooled_lo"],
        "demand_normal_gain_vs_ets_lo": sm["forecast_demand_improvement_vs_ets"]["normal"]["pooled_lo"],
        "demand_launch_gain_vs_ets_lo": sm["forecast_demand_improvement_vs_ets"]["launch"]["pooled_lo"],
        "demand_interval_coverage": sm["forecast_demand"]["normal"]["lgbm"]["coverage_80"],
        "price_launch_error_vs_flat": round(
            sm["forecast_price"]["launch_inside"]["lgbm"] / sm["forecast_price"]["launch_inside"]["flat"], 4
        ),
        "elasticity_error": sm["price_response_error"]["randomised_pooled"],
        "ab_by_device_coverage": sm["ab_design"]["by_device"]["ci_coverage"],
        "engine_value_vs_rules_pct_lo": eng["vs_rules_pct_interval"][0],
        "engine_underwater_vs_rules": round(eng["underwater_share"] / max(rules["underwater_share"], 1e-9), 4),
        "guardrail_violations": sm["guardrails"]["price_outside"] + sm["guardrails"]["offer_outside"],
        "elasticity_error_naive": sm["price_response_error"]["naive"],
        "elasticity_error_dml": sm["price_response_error"]["dml"],
        "ab_by_grade_bias_rel": sm["ab_design"]["by_grade"]["bias_rel"],
        "ab_by_device_bias_rel": sm["ab_design"]["by_device"]["bias_rel"],
        "value_of_price_forecast_pct": vs("engine_without_price_forecast"),
        "value_of_randomised_elasticity_pct": vs("engine_with_naive_elasticity"),
        "price_forecast_coverage_launch": sm["forecast_price"]["launch_inside"]["coverage_80"],
    }


def gate(sm: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    cfg = load("devices_release")
    ms = measures(sm)
    ok, lines = True, []
    for name, rule in cfg["blocking"].items():
        v = ms[name]
        passed = v is not None and ("min" not in rule or v >= rule["min"]) and ("max" not in rule or v <= rule["max"])
        ok &= passed
        lines.append({"check": name, "value": v, "passed": bool(passed), "blocking": True, "why": rule["why"]})
    for name in cfg["tracked"]:
        lines.append({"check": name, "value": ms[name], "passed": None, "blocking": False, "why": "tracked"})
    return ok, lines


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def write(kind: str, res: dict[str, Any]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    logs = res.pop("_logs", {})
    res["generated"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    p = OUT / f"{kind}.json"
    p.write_text(json.dumps(res, indent=1, default=float))
    if kind == "dev" and logs:
        first = sorted(logs)[0]
        (OUT / "engine_log_dev.json").write_text(json.dumps({"seed": first, "rows": logs[first]}, default=float))
    if kind == "heldout":
        lock = {"sha256": _digest(res["summary"]), "seeds": res["summary"]["seeds"], "generated": res["generated"]}
        (OUT / "heldout.lock").write_text(json.dumps(lock, indent=1) + "\n")
    return p


def check_heldout() -> tuple[bool, str]:
    p, lock = OUT / "heldout.json", OUT / "heldout.lock"
    if not p.exists() or not lock.exists():
        return False, "held-out result or lock missing"
    res = json.loads(p.read_text())
    lk = json.loads(lock.read_text())
    ok = _digest(res["summary"]) == lk["sha256"]
    return ok, "held-out result matches its lock" if ok else "held-out result was changed after it was locked"
