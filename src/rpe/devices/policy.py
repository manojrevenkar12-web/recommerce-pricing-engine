"""The device pricing engine: buy offers tied to where the resale price will be when the device
is sold, and sell prices that weigh a sale now against holding a device that loses value.

Every week, per device (all grades move together, so grades do not undercut each other):
1. Market reference now, and the forecast price path 1-12 weeks out (median and P10).
2. Expected sales at each candidate price, from the demand forecast and the randomised elasticity.
3. Sell price: the grid point that maximises (net price now - value of keeping the device) x sales,
   where keeping it is worth the forecast resale at the time it would sell, minus capital.
4. Buy offer: the grid point (x market buy-back quote) that maximises P(seller accepts) x
   (forecast resale when the bought device would sell - offer - refurb); no buying when the P10
   resale does not cover the offer, or when cover exceeds the limit.

Guardrails from config/devices_pricing.yaml bound every price and offer. Each decision is logged
with its reasons (the Commercial brief reads them)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from rpe.devices import forecast as F
from rpe.devices.data import History, from_view
from rpe.devices.view import Decisions, View, pricing

VERY_GOOD = 1


@dataclass
class Artefacts:
    """Everything the engine learned from the exported history (never from the truth)."""

    price: F.PriceModel
    demand: F.DemandModel
    elasticity: dict[str, float]
    accept: dict[str, Any]
    arrival: np.ndarray  # [G] condition mix of devices sellers send
    woy: np.ndarray  # week-of-year for every week index (calendar, observable)
    name: str = "engine"
    flat_path: bool = False  # ablation: ignore the price forecast (no launch awareness)
    notes: dict[str, Any] = field(default_factory=dict)


def arrival_mix(hist: History) -> np.ndarray:
    """Condition mix of received devices: stock change + sales = receipts."""
    rec = np.maximum(np.diff(hist.stock, axis=2) + hist.units[:, :, :-1], 0)
    tot = rec.sum((0, 2))
    return tot / max(tot.sum(), 1)


def fit(hist: History, elasticity: dict[str, float], accept: dict[str, Any], woy: np.ndarray, **kw: Any) -> Artefacts:
    before = hist.T
    return Artefacts(
        price=F.train_price(hist, before),
        demand=F.train_demand(hist, before),
        elasticity=elasticity,
        accept=accept,
        arrival=arrival_mix(hist),
        woy=woy,
        **kw,
    )


def expected_sales(rate: np.ndarray, stock: np.ndarray) -> np.ndarray:
    """E[min(D, n)] for Poisson demand D with mean `rate` and n units on the shelf: a lean shelf
    loses the weeks in which demand runs above its mean."""
    from scipy import stats

    n = np.floor(np.maximum(stock, 0))
    r = np.maximum(rate, 1e-9)
    over = (r - n) * stats.poisson.sf(n, r) + r * stats.poisson.pmf(n, r)  # E[(D - n)+]
    return np.clip(r - over, 0, np.maximum(stock, 0))


class Engine:
    def __init__(self, art: Artefacts):
        self.a = art
        self.cfg = pricing()
        self.last_price: np.ndarray | None = None
        self.log: list[pd.DataFrame] = []

    def __call__(self, v: View) -> Decisions:
        a, cfg = self.a, self.cfg
        cst, gr, eng = cfg["costs"], cfg["guardrails"], cfg["engine"]
        fee, handling = float(cst["payment_fee"]), float(cst["handling_per_sale"])
        hist = from_view(v, a.woy)
        cat = v.catalogue
        M, G = v.stock.shape
        t = v.week
        ratio = hist.grade_ratio
        with np.errstate(invalid="ignore", divide="ignore"):
            ref0 = np.nanmedian(v.comp_low / ratio[None, :], axis=1)
        live = np.isfinite(ref0) & np.isfinite(v.comp_low).all(1)

        # 1. price path, 1..12 weeks: log ratio to today's reference
        H = 12
        path50 = np.zeros((M, H))
        path10 = np.zeros((M, H))
        if not a.flat_path and t >= 15:
            pr = F.price_rows(hist, np.array([t]), np.arange(1, H + 1))
            # the row's base is last week's reference; re-anchor to this week's
            pred = a.price.predict(pr)
            base_shift = np.log(ref0[pr.m.to_numpy()]) - np.log(hist.ref[pr.m.to_numpy(), t - 1])
            p50 = pred.lgbm.to_numpy() - np.nan_to_num(base_shift)
            p10 = pred.lgbm_q10.to_numpy() - np.nan_to_num(base_shift)
            path50[pr.m.to_numpy(), pr.h.to_numpy() - 1] = np.minimum(p50, 0.05)
            path10[pr.m.to_numpy(), pr.h.to_numpy() - 1] = np.minimum(p10, 0.0)
            # flat if the device had no row (too new)
        f50, f10 = np.exp(path50), np.exp(path10)

        # 2. expected weekly sales per device at today's competitor-relative price
        rel_now = np.full((M, G), 0.99)
        dr = F.demand_rows(hist, np.array([t]), np.arange(1, 5), rel_future=rel_now)
        dr = dr.join(a.demand.predict(dr))
        rate_sku = np.zeros(M * G)
        np.add.at(rate_sku, dr.s.to_numpy(), dr.lgbm.to_numpy() / 4)
        rate = rate_sku.reshape(M, G).sum(1)
        rate = np.maximum(rate, 0.05)
        eps = np.array([a.elasticity.get(c, 4.0) for c in cat.category])

        n_on_hand = (v.stock + v.in_transit).sum(1).astype(float)
        mixval_stock = np.where(
            n_on_hand > 0, ((v.stock + v.in_transit) * ratio[None, :]).sum(1) / np.maximum(n_on_hand, 1), (a.arrival * ratio).sum()
        )
        cap = float(cst["capital_per_week"])

        def resale(weeks: np.ndarray, path: np.ndarray) -> np.ndarray:
            k = np.clip(np.round(weeks).astype(int), 1, H) - 1
            return ref0 * path[np.arange(M), k]

        # 3 + 4. plan the next 12 weeks per device: one sell multiplier x (vs the lowest competitor)
        # and one offer multiplier k (vs the buy-back quote, 0 = do not buy), stock carried week
        # to week along the forecast price path; apply this week's part, re-plan next week.
        acc = a.accept
        intercept = np.array([acc["intercept"].get(c, 0.35) for c in cat.category])
        slope = float(acc["slope"])
        q = np.where(np.isfinite(v.quote), v.quote, ref0 * np.array([acc["quote_to_ref"].get(c, 0.6) for c in cat.category]))
        mixval_in = float((a.arrival * ratio).sum())
        shown = v.shown[:, -8:] if v.shown.shape[1] else np.zeros((M, 0))
        seen = (shown > 0).sum(1)
        sellers = np.where(seen > 0, shown.sum(1) / np.maximum(seen, 1), a.notes.get("sellers_per_demand", 1.5) * rate)
        stock_now = v.stock.sum(1).astype(float)
        transit = v.in_transit.sum(1).astype(float)
        p_comp = ref0 * mixval_stock  # competitor price level of our grade mix
        cat_codes = pd.Categorical(cat.category, categories=sorted(set(cat.category))).codes
        decay_w = np.array([min(a.price.decay.get(int(c), -0.004), 0.0) for c in cat_codes])
        xs = np.array(eng["price_grid"], float)
        ks = np.concatenate([[0.0], np.array(eng["offer_grid"], float)])
        best = np.full(M, -np.inf)
        best_x = np.ones(M)
        best_k = np.zeros(M)
        W = H
        for x in xs:
            r = rate * (x / 0.99) ** (-eps)
            for k in ks:
                pk = 0.0 if k == 0 else 1 / (1 + np.exp(-(intercept + slope * np.log(k))))
                arrive = sellers * pk
                unit_cost = k * q * mixval_in + cat.refurb if k > 0 else np.zeros(M)
                n = stock_now.copy()
                val = np.zeros(M)
                for w in range(W):
                    n = n + (transit if w == 0 else arrive)
                    sold = expected_sales(r, n)
                    val += sold * (x * p_comp * f50[:, w] * (1 - fee) - handling)
                    n = n - sold
                    val -= n * cap * ref0 * mixval_stock * f50[:, w]
                    if w < W - 1:
                        val -= arrive * unit_cost
                # stock left at the end sells over its remaining cover at the end of the path, decaying
                # at the category rate and paying capital while it waits
                extra = n / np.maximum(r, 1e-6) / 2
                end_px = ref0 * f50[:, W - 1] * np.exp(decay_w * extra) * mixval_stock
                val += n * np.maximum(end_px * (1 - fee) - handling - cap * end_px * extra, 0)
                better = val > best
                best = np.where(better, val, best)
                best_x = np.where(better, x, best_x)
                best_k = np.where(better, k, best_k)
        lo_g, hi_g = gr["sell_vs_competitor"]
        price = v.comp_low * np.clip(best_x, lo_g, hi_g)[:, None]
        if self.last_price is not None:
            ch = float(gr["max_weekly_change"])
            prev = self.last_price
            price = np.where(prev > 0, np.clip(price, prev * (1 - ch), prev * (1 + ch)), price)
            price = np.clip(price, v.comp_low * lo_g, v.comp_low * hi_g)
        price = np.where(np.isfinite(price), price, 0.0)
        self.last_price = price

        # buy guard: the pessimistic (P10) resale when a device bought now would sell must still
        # cover the offer and refurb; and never beyond the cover limit
        r_star = rate * (best_x / 0.99) ** (-eps)
        sell_weeks = np.minimum(eng["refurb_lag_weeks"] + (stock_now + transit) / np.maximum(r_star, 1e-6) + 0.5, H)
        V = resale(sell_weeks, f50) * mixval_in * (1 - fee) - handling - cat.refurb - cap * ref0 * mixval_in * sell_weeks
        V10 = resale(sell_weeks, f10) * mixval_in * (1 - fee) - handling - cat.refurb - cap * ref0 * mixval_in * sell_weeks
        offer = np.where(live & (best_k > 0), best_k * q, np.nan)
        cover_now = (stock_now + transit) / np.maximum(r_star, 1e-6)
        margin10 = V10 - np.nan_to_num(offer) * mixval_in
        buy = live & (best_k > 0) & (margin10 >= float(gr["min_margin_p10"])) & (cover_now <= float(gr["max_cover_weeks"]))

        succ = cat.successor_known(t)
        self.log.append(
            pd.DataFrame(
                {
                    "week": t,
                    "m": cat.model_id,
                    "name": cat.name,
                    "category": cat.category,
                    "ref": ref0,
                    "x": best_x,
                    "rate": rate,
                    "cover": cover_now,
                    "sell_weeks": sell_weeks,
                    "path_at_sale": resale(sell_weeks, f50) / ref0,
                    "path10_at_sale": resale(sell_weeks, f10) / ref0,
                    "resale": V,
                    "resale_p10": V10,
                    "offer": offer,
                    "quote": q,
                    "buy": buy,
                    "weeks_to_successor": succ - t,
                    "elasticity": eps,
                }
            )
        )
        return Decisions(sell_price=price, offer=offer, buy=buy, fee=fee, handling=handling, log=None)


class Rules:
    """Today's rules, as a policy."""

    name = "rules"

    def __call__(self, v: View) -> Decisions:
        from rpe.devices.rules import rule_decisions

        return rule_decisions(v)
