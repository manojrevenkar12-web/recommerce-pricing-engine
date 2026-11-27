"""What the company can observe at the start of a week, and what a policy decides."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from rpe.config import load


def pricing() -> dict:
    return load("devices_pricing")


@dataclass
class Catalogue:
    model_id: np.ndarray
    name: np.ndarray
    line: np.ndarray
    category: np.ndarray
    gen: np.ndarray
    new_price: np.ndarray
    launch_week: np.ndarray
    successor_launch_week: np.ndarray  # public once announced, three weeks ahead
    refurb: np.ndarray
    grades: list[str]

    ANNOUNCE_WEEKS = 3

    def successor_known(self, week: int) -> np.ndarray:
        """Successor launch week where it has been announced by `week`, else NaN."""
        s = self.successor_launch_week.astype(float)
        return np.where(s - self.ANNOUNCE_WEEKS <= week, s, np.nan)


@dataclass
class View:
    week: int
    date: date
    woy: int
    catalogue: Catalogue
    comp_low: np.ndarray  # [M, G] lowest competitor offer this week (NaN before launch)
    quote: np.ndarray  # [M] scraped competitor buy-back quote, very good (NaN where not covered)
    stock: np.ndarray  # [M, G]
    in_transit: np.ndarray  # [M, G] bought last week, sellable next week
    prices: np.ndarray  # [M, G, week] our past prices
    units: np.ndarray  # [M, G, week] our past sales
    stock_hist: np.ndarray  # [M, G, week] stock at the start of each past week
    comp_hist: np.ndarray  # [M, G, week]
    offers: np.ndarray  # [M, week] buy offer, very good (NaN when not buying)
    shown: np.ndarray  # [M, week] sellers shown an offer
    accepted: np.ndarray  # [M, week]
    quote_hist: np.ndarray  # [M, week]


@dataclass
class Decisions:
    sell_price: np.ndarray  # [M, G]
    offer: np.ndarray  # [M] buy offer for a very-good device; other grades by grade ratio
    buy: np.ndarray  # [M] bool
    fee: float
    handling: float
    log: dict | None = None  # why, per device (engine only)
