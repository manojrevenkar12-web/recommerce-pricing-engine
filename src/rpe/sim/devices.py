"""The simulated electronics market: devices in product lines, four condition grades, successor
launches that knock down resale prices and release a wave of trade-ins, buyers who switch between
grades of the same device, and unobserved demand shocks.

`DeviceMarket` holds the hidden truth and steps one week at a time. A policy only ever sees a `View`
(what the company can observe at that week) and returns prices and buy offers. All random draws are
made up front from the seed, so two policies stepped from the same state meet the same buyers and
sellers (common random numbers).

Only the simulator and the evaluation read this module or config/devices_world.yaml.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from rpe.config import load
from rpe.devices.view import Catalogue, Decisions, View


def world_config() -> dict[str, Any]:
    return load("devices_world")


def _woy(d: date) -> int:
    return min(52, d.isocalendar()[1])


def _ramp(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


@dataclass
class Truth:
    """What the simulator knows and the models never see."""

    market: np.ndarray  # [M, T] market price of a very-good device
    demand_base: np.ndarray  # [M, T] demand at market price, before grade split, incl. shocks
    supply: np.ndarray  # [M, T] sellers asking for a quote per week
    quote: np.ndarray  # [M, T] market buy-back quote sellers compare against
    elasticity: dict[str, float]  # per category, all grades of a device together
    substitution: float  # between grades of the same device
    grade_value: np.ndarray  # [G]
    grade_demand: np.ndarray  # [G]
    accept: tuple[float, float]


@dataclass
class Ledger:
    """Per policy run: money and devices, in EUR."""

    revenue: float = 0.0
    fees: float = 0.0
    handling: float = 0.0
    paid: float = 0.0
    refurb: float = 0.0
    sold: int = 0
    bought: int = 0
    underwater: int = 0  # devices sold for less (net) than they cost
    sold_after_launch_bought_before: int = 0
    stock_weeks: float = 0.0
    weekly: list[dict[str, float]] = field(default_factory=list)

    @property
    def cash(self) -> float:
        return self.revenue - self.fees - self.handling - self.paid - self.refurb


class DeviceMarket:
    def __init__(self, seed: int, cfg: dict[str, Any] | None = None):
        self.cfg = cfg = cfg or world_config()
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.start = date.fromisoformat(str(cfg["start"]))
        self.H = int(cfg["weeks_history"])
        self.F = int(cfg["weeks_forward"])
        self.T = self.H + self.F + int(cfg.get("wind_down_weeks", 0))
        T = self.T
        g = cfg["grades"]
        self.grades = list(g["names"])
        self.G = len(self.grades)
        gv, gd = np.array(g["value"], float), np.array(g["demand"], float)
        self.grade_arrival = np.array(g["arrival"], float)
        self.dates = [self.start + timedelta(weeks=t) for t in range(T)]
        woy = np.array([_woy(d) for d in self.dates])
        mk, dm, sp = cfg["market"], cfg["demand"], cfg["supply"]

        # -- catalogue: every generation of every line that is on the market during the window
        rows = []
        for li, line in enumerate(cfg["lines"]):
            first = self.dates[0]
            # week index of the line's launch in the first year
            l0 = (date.fromisocalendar(first.year, int(line["launch_woy"]), 1) - first).days // 7
            cyc = int(line["cycle"])
            j = -int(line["back"])
            while l0 + j * cyc < T:
                launch = l0 + j * cyc
                if launch > -300:
                    rows.append({"line": line["name"], "line_id": li, "category": line["category"], "launch_week": launch})
                j += 1
        cat = pd.DataFrame(rows)
        cat["gen"] = cat.groupby("line_id").cumcount() + 1
        cat["successor_launch_week"] = cat.groupby("line_id")["launch_week"].shift(-1).fillna(10_000).astype(int)
        cat["second_successor_week"] = cat.groupby("line_id")["launch_week"].shift(-2).fillna(10_000).astype(int)
        lines = {ln["name"]: ln for ln in cfg["lines"]}
        drift = rng.normal(0, 0.04, len(cat))
        cat["new_price"] = [
            round(lines[n]["new_price"] * (1 + 0.03 * (gen - 1)) * np.exp(d), -1)
            for n, gen, d in zip(cat.line, cat.gen, drift, strict=True)
        ]
        cat["model_id"] = np.arange(len(cat))
        cat["name"] = [f"{n} {gen}" for n, gen in zip(cat.line, cat.gen, strict=True)]
        self.cat = cat
        M = self.M = len(cat)
        cats = cfg["categories"]
        catname = cat.category.to_numpy()
        c_decay = np.array([cats[c]["decay"] for c in catname])
        c_jump = np.array([cats[c]["jump"] for c in catname])
        c_dem = np.array([cats[c]["demand"] for c in catname])
        c_sup = np.array([cats[c]["supply"] for c in catname])
        c_qs = np.array([cats[c]["quote_share"] for c in catname])
        self.refurb = np.array([cats[c]["refurb"] for c in catname], float)
        self.elasticity_m = np.array([cats[c]["elasticity"] for c in catname], float)

        t = np.arange(T)[None, :]
        L = cat.launch_week.to_numpy()[:, None]
        S1 = cat.successor_launch_week.to_numpy()[:, None]
        S2 = cat.second_successor_week.to_numpy()[:, None]
        age_w = (t - L).astype(float)
        launched = age_w >= 0

        # -- market price of a very-good device
        jw = float(mk["jump_weeks"])
        f1 = 1 - c_jump[:, None] * _ramp((t - S1 + 1) / jw) - mk["anticipation"] * _ramp((t - (S1 - 4)) / 4.0) * (t < S1)
        f2 = 1 - mk["second_gen_jump"] * c_jump[:, None] * _ramp((t - S2 + 1) / jw)
        season_p = np.ones(T)
        season_p[np.isin(woy, mk["black_friday"]["weeks"])] += mk["black_friday"]["price"]
        season_p[np.isin(woy, mk["christmas"]["weeks"])] += mk["christmas"]["price"]
        walk = np.cumsum(rng.normal(0, mk["walk_sigma"], (M, T)), axis=1)
        cat_codes = pd.factorize(cat.category)[0]
        cwalk = np.cumsum(rng.normal(0, mk["category_walk_sigma"], (cat_codes.max() + 1, T)), axis=1)[cat_codes]
        base = cat.new_price.to_numpy()[:, None] * mk["used_share_at_launch"] * np.exp(-c_decay[:, None] * np.maximum(age_w, 0) / 52)
        market = base * f1 * f2 * season_p[None, :] * np.exp(walk + cwalk)
        self.market = np.where(launched, market, np.nan)

        # -- demand at market price (device level), with an unobserved AR(1) shock
        life = (1 - np.exp(-np.maximum(age_w, 0) / dm["ramp_weeks"])) * np.exp(
            -np.maximum(age_w - dm["fade_after_weeks"], 0) / dm["fade_weeks"]
        )
        season_d = np.ones(T)
        season_d[np.isin(woy, mk["black_friday"]["weeks"])] += mk["black_friday"]["demand"]
        season_d[np.isin(woy, mk["christmas"]["weeks"])] += mk["christmas"]["demand"]
        season_d[np.isin(woy, mk["summer"]["weeks"])] += mk["summer"]["demand"]
        level = c_dem * np.exp(rng.normal(0, dm["device_sigma"], M)) * (cat.new_price.to_numpy() / 600.0) ** -0.6
        shock = np.zeros((M, T))
        eps = rng.normal(0, dm["shock_sigma"], (M, T))
        for k in range(1, T):
            shock[:, k] = dm["shock_rho"] * shock[:, k - 1] + eps[:, k]
        boost = 1 + dm["successor_boost"] * (t >= S1)
        mean_demand = level[:, None] * life * season_d[None, :] * boost
        self.demand_base = np.where(launched, mean_demand * np.exp(shock), 0.0)

        # -- sellers asking for a quote
        surge = (
            1
            + (sp["surge"] - 1) * ((t >= S1) & (t < S1 + sp["surge_weeks"]))
            + (sp["second_gen_surge"] - 1) * ((t >= S2) & (t < S2 + sp["surge_weeks"]))
        )
        jan = 1 + mk["january_supply"]["supply"] * np.isin(woy, mk["january_supply"]["weeks"])[None, :]
        self.supply = np.where(age_w >= sp["start_delay_weeks"], sp["base_ratio"] * c_sup[:, None] * mean_demand * surge * jan, 0.0)
        prev = np.concatenate([self.market[:, :1], self.market[:, :-1]], axis=1)
        self.quote = c_qs[:, None] * prev

        # -- what the company observes of the market
        spread = 1 - mk["competitor_spread"] * rng.uniform(0, 1, (M, self.G, T))
        dump = np.where(rng.uniform(0, 1, (M, self.G, T)) < mk["dumping_share"], 0.85, 1.0)
        self.comp_low = self.market[:, None, :] * gv[None, :, None] * spread * dump
        self.quote_covered = rng.uniform(0, 1, M) < mk["quote_coverage"]

        # -- common random numbers for every week
        self.u_demand = rng.uniform(0, 1, (M, self.G, T))
        self.u_sellers = rng.uniform(0, 1, (M, T))
        self.u_accept = rng.uniform(0, 1, (M, T))
        self.u_grade = rng.uniform(0, 1, (M, self.G, T))

        self.truth = Truth(
            market=self.market,
            demand_base=self.demand_base,
            supply=self.supply,
            quote=self.quote,
            elasticity={c: float(v["elasticity"]) for c, v in cats.items()},
            substitution=float(cfg["grade_substitution"]),
            grade_value=gv,
            grade_demand=gd,
            accept=(float(sp["accept_intercept"]), float(sp["accept_slope"])),
        )

        # -- state
        self.t = 0
        mean_at_start = np.nan_to_num(self.demand_base[:, 0])[:, None] * gd[None, :]
        self.stock = np.round(4 * mean_at_start).astype(int)
        self.in_transit = np.zeros((M, self.G), int)
        self.transit_cost = np.zeros((M, self.G))
        start_cost = np.nan_to_num(self.market[:, 0])[:, None] * gv[None, :] * 0.62 + self.refurb[:, None]
        self.cohorts: dict[tuple[int, int], list[list[float]]] = {
            (m, k): [[-1.0, float(start_cost[m, k]), int(self.stock[m, k])]]
            for m in range(M)
            for k in range(self.G)
            if self.stock[m, k] > 0
        }
        self.price = self.comp_low[:, :, 0] * 0.99
        self.history: dict[str, list[np.ndarray]] = {
            "price": [],
            "units": [],
            "stock": [],
            "offer": [],
            "shown": [],
            "accepted": [],
            "comp": [],
            "quote": [],
        }
        self.received: list[np.ndarray] = []
        self.ledger = Ledger()

    # ------------------------------------------------------------------------------------------
    def catalogue(self) -> Catalogue:
        c = self.cat
        return Catalogue(
            model_id=c.model_id.to_numpy(),
            name=c.name.to_numpy(),
            line=c.line.to_numpy(),
            category=c.category.to_numpy(),
            gen=c.gen.to_numpy(),
            new_price=c.new_price.to_numpy(float),
            launch_week=c.launch_week.to_numpy(),
            successor_launch_week=c.successor_launch_week.to_numpy(),
            refurb=self.refurb,
            grades=self.grades,
        )

    def view(self) -> View:
        """What the company knows at the start of week t: the catalogue, competitor prices and
        quotes this week, its own stock and parcels, and its own history up to last week."""
        t = self.t
        h = self.history
        quote_obs = np.where(self.quote_covered, self.quote[:, t] * (1 + 0.01 * (self.u_sellers[:, t] - 0.5)), np.nan)
        empty = np.zeros((self.M, self.G, 0))
        return View(
            week=t,
            date=self.dates[t],
            woy=_woy(self.dates[t]),
            catalogue=self.catalogue(),
            comp_low=self.comp_low[:, :, t].copy(),
            quote=quote_obs,
            stock=self.stock.copy(),
            in_transit=self.in_transit.copy(),
            prices=np.stack(h["price"], axis=2) if h["price"] else empty,
            units=np.stack(h["units"], axis=2) if h["units"] else empty,
            stock_hist=np.stack(h["stock"], axis=2) if h["stock"] else empty,
            comp_hist=np.stack(h["comp"], axis=2) if h["comp"] else empty,
            offers=np.stack(h["offer"], axis=1) if h["offer"] else np.zeros((self.M, 0)),
            shown=np.stack(h["shown"], axis=1) if h["shown"] else np.zeros((self.M, 0)),
            accepted=np.stack(h["accepted"], axis=1) if h["accepted"] else np.zeros((self.M, 0)),
            quote_hist=np.stack(h["quote"], axis=1) if h["quote"] else np.zeros((self.M, 0)),
        )

    def step(self, d: Decisions) -> dict[str, Any]:
        """One week: parcels from last week become stock, buyers buy, sellers sell."""
        t, M, G, tr = self.t, self.M, self.G, self.truth
        led = self.ledger
        # last week's purchases are graded and sellable
        for m, k in zip(*np.nonzero(self.in_transit), strict=True):
            n = int(self.in_transit[m, k])
            self.cohorts.setdefault((int(m), int(k)), []).append([float(t), float(self.transit_cost[m, k]), n])
        self.stock += self.in_transit
        self.in_transit[:] = 0
        self.transit_cost[:] = 0.0
        stock0 = self.stock.copy()

        price = np.asarray(d.sell_price, float)
        mg = self.market[:, t][:, None] * tr.grade_value[None, :]
        rel = np.where(np.isfinite(mg) & (mg > 0), price / np.where(mg > 0, mg, 1.0), 1.0)
        listed = stock0 > 0
        w = tr.grade_demand[None, :] * listed * rel ** (-tr.substitution)
        share = np.divide(w, w.sum(1, keepdims=True), out=np.zeros_like(w), where=w.sum(1, keepdims=True) > 0)
        index = np.exp((share * np.log(np.maximum(rel, 1e-6))).sum(1))
        avail = np.sqrt((tr.grade_demand[None, :] * listed).sum(1))
        dev = np.nan_to_num(self.demand_base[:, t]) * index ** (-self.elasticity_m) * avail
        lam = dev[:, None] * share
        demand = stats.poisson.ppf(self.u_demand[:, :, t], np.maximum(lam, 1e-12)).astype(int)
        units = np.minimum(demand, stock0)
        self.stock = stock0 - units

        fee, handling = d.fee, d.handling
        net = price * (1 - fee) - handling
        for m, k in zip(*np.nonzero(units), strict=True):
            n = int(units[m, k])
            cohort = self.cohorts.get((int(m), int(k)), [])
            while n > 0 and cohort:
                c = cohort[0]
                take = min(n, int(c[2]))
                if net[m, k] < c[1]:
                    led.underwater += take
                s1 = self.cat.successor_launch_week.iat[m]
                if c[0] < s1 <= t:
                    led.sold_after_launch_bought_before += take
                c[2] -= take
                n -= take
                if c[2] <= 0:
                    cohort.pop(0)
        sold = int(units.sum())
        led.sold += sold
        led.revenue += float((units * price).sum())
        led.fees += float((units * price * fee).sum())
        led.handling += float(units.sum() * handling)

        # sellers
        offer = np.asarray(d.offer, float)
        buy = np.asarray(d.buy, bool) & np.isfinite(offer) & (offer > 0) & np.isfinite(self.quote[:, t]) & (self.supply[:, t] > 0)
        sellers = stats.poisson.ppf(self.u_sellers[:, t], np.maximum(self.supply[:, t], 1e-12)).astype(int)
        shown = np.where(buy, sellers, 0)
        a, b = tr.accept
        q = np.where(buy, self.quote[:, t], 1.0)
        p_acc = np.nan_to_num(1 / (1 + np.exp(-(a + b * np.log(np.where(buy, offer, 1.0) / np.maximum(q, 1e-6))))))
        acc = np.nan_to_num(np.where(buy, stats.binom.ppf(self.u_accept[:, t], shown, np.clip(p_acc, 0, 1)), 0)).astype(int)
        # split by condition with common uniforms
        rest = acc.copy()
        left = 1.0
        got = np.zeros((M, G), int)
        for gk in range(G - 1):
            pk = self.grade_arrival[gk] / left
            got[:, gk] = np.nan_to_num(stats.binom.ppf(self.u_grade[:, gk, t], rest, min(1.0, pk))).astype(int)
            rest -= got[:, gk]
            left -= self.grade_arrival[gk]
        got[:, G - 1] = rest
        unit_paid = np.where(buy, offer, 0)[:, None] * tr.grade_value[None, :]
        self.in_transit += got
        self.transit_cost = unit_paid + self.refurb[:, None]
        led.paid += float((got * unit_paid).sum())
        led.refurb += float((got * self.refurb[:, None]).sum())
        led.bought += int(got.sum())
        led.stock_weeks += float(self.stock.sum())

        h = self.history
        h["price"].append(price.copy())
        h["units"].append(units.copy())
        h["stock"].append(stock0.copy())
        h["comp"].append(self.comp_low[:, :, t].copy())
        h["offer"].append(np.where(buy, offer, np.nan))
        h["shown"].append(shown.astype(float))
        h["accepted"].append(acc.astype(float))
        h["quote"].append(np.where(self.quote_covered, self.quote[:, t], np.nan))
        self.received.append(got.copy())
        led.weekly.append({"week": t, "units": sold, "bought": int(got.sum()), "cash": led.cash})
        self.t += 1
        return {"units": units, "lam": lam, "demand": demand}

    # ------------------------------------------------------------------------------------------
    def end_stock_value(self, fee: float, handling: float) -> float:
        """Stock and parcels valued at their true market price at the end, the same way for every
        policy (net of the selling fee and handling)."""
        t = min(self.t, self.T - 1)
        mg = np.nan_to_num(self.market[:, t])[:, None] * self.truth.grade_value[None, :]
        per = np.maximum(mg * (1 - fee) - handling, 0)
        return float(((self.stock + self.in_transit) * per).sum())

    def bulk_value(self) -> float:
        """Stock and parcels sold in bulk at the configured share of the true market price."""
        t = min(self.t, self.T - 1)
        mg = np.nan_to_num(self.market[:, t])[:, None] * self.truth.grade_value[None, :]
        return float(((self.stock + self.in_transit) * mg * float(self.cfg.get("bulk_share", 0.6))).sum())

    def fork(self) -> DeviceMarket:
        """An independent copy of the market in its current state (same future draws)."""
        return copy.deepcopy(self)
