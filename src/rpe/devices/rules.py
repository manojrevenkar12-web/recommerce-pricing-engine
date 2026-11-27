"""Today's rule-based pricing for devices and the randomised test programme.

Rules: sell one percent under the lowest competitor, +-6% on stock cover, buy at a fixed share of our
own very-good sell price. The test programme randomises a device's prices (all grades together) in
four-week cells and a share of buy offers; assignment is a hash of the device and the cell, so it can
be recomputed from the ids alone (ADR 0003, ADR 0006)."""

from __future__ import annotations

import numpy as np

from rpe.devices.view import Decisions, View, pricing
from rpe.hashing import hash_uniform

VERY_GOOD = 1


def price_test(model_id: np.ndarray, week: int | np.ndarray, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(in a price-test cell, multiplier) for each device in `week`."""
    t = (cfg or pricing())["tests"]
    cell = np.asarray(week) // int(t["price_cell_weeks"])
    inside = hash_uniform(model_id, cell, 7001) < t["price_share"]
    mults = np.array(t["price_multipliers"], float)
    mult = mults[np.minimum((hash_uniform(model_id, cell, 7002) * len(mults)).astype(int), len(mults) - 1)]
    return inside, np.where(inside, mult, 1.0)


def offer_test(model_id: np.ndarray, week: int | np.ndarray, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    t = (cfg or pricing())["tests"]
    cell = np.asarray(week) // int(t["price_cell_weeks"])
    inside = hash_uniform(model_id, cell, 7003) < t["offer_share"]
    mults = np.array(t["offer_multipliers"], float)
    mult = mults[np.minimum((hash_uniform(model_id, cell, 7004) * len(mults)).astype(int), len(mults) - 1)]
    return inside, np.where(inside, mult, 1.0)


def cover_weeks(v: View, window: int = 4) -> np.ndarray:
    """Weeks of stock at the recent sales rate, per device and grade."""
    if v.units.shape[2] == 0:
        return np.full(v.stock.shape, 4.0)
    rate = v.units[:, :, -window:].mean(axis=2)
    return np.where(rate > 0, v.stock / np.maximum(rate, 1e-9), np.where(v.stock > 0, 99.0, 0.0))


def rule_decisions(v: View, with_tests: bool = False, price_mult: np.ndarray | None = None) -> Decisions:
    cfg = pricing()
    r, c = cfg["rules"], cfg["costs"]
    cat = v.catalogue
    cover = cover_weeks(v)
    adj = np.where(cover > r["high_cover_weeks"], 1 - r["cover_step"], np.where(cover < r["low_cover_weeks"], 1 + r["cover_step"], 1.0))
    price = v.comp_low * (1 - r["sell_under_competitor"]) * adj
    share = np.array([r["offer_share"][k] for k in cat.category])
    offer = share * price[:, VERY_GOOD]
    if with_tests:
        _, pm = price_test(cat.model_id, v.week, cfg)
        _, om = offer_test(cat.model_id, v.week, cfg)
        price = price * pm[:, None]
        offer = offer * om
    if price_mult is not None:
        price = price * price_mult
    launched = np.isfinite(v.comp_low).all(axis=1)
    price = np.where(np.isfinite(price), price, 0.0)
    offer = np.where(launched, offer, np.nan)
    return Decisions(sell_price=price, offer=offer, buy=launched, fee=c["payment_fee"], handling=c["handling_per_sale"])
