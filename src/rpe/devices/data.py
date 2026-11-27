"""Observed history as arrays: sales, stock, prices, competitor prices, offers, per device and
grade. Built from a `View`, so the same code runs on the exported history and inside a policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rpe.devices.view import Catalogue, View

VERY_GOOD = 1


@dataclass
class History:
    cat: Catalogue
    units: np.ndarray  # [M, G, T]
    stock: np.ndarray
    prices: np.ndarray
    comp: np.ndarray
    offers: np.ndarray  # [M, T]
    shown: np.ndarray
    accepted: np.ndarray
    quote: np.ndarray
    grade_ratio: np.ndarray  # [G] competitor price of a grade / very good, estimated
    ref: np.ndarray  # [M, T] observed market reference price, very-good equivalent
    woy: np.ndarray  # [T]

    @property
    def T(self) -> int:
        return self.units.shape[2]

    @property
    def M(self) -> int:
        return self.units.shape[0]

    def censored(self) -> np.ndarray:
        """Weeks where sales could not show demand: sold out, or nothing on the shelf."""
        return (self.stock == 0) | (self.units >= self.stock)


def from_view(v: View, woy_of_week: np.ndarray) -> History:
    comp = v.comp_hist
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.nanmedian(comp / comp[:, VERY_GOOD : VERY_GOOD + 1, :], axis=(0, 2))
        ref = np.nanmedian(comp / ratio[None, :, None], axis=1)
    return History(
        cat=v.catalogue,
        units=v.units.astype(float),
        stock=v.stock_hist.astype(float),
        prices=v.prices,
        comp=comp,
        offers=v.offers,
        shown=v.shown,
        accepted=v.accepted,
        quote=v.quote_hist,
        grade_ratio=ratio,
        ref=ref,
        woy=np.asarray(woy_of_week[: comp.shape[2]]),
    )


def cumsum0(x: np.ndarray) -> np.ndarray:
    """Cumulative sums along the last axis with a leading zero, NaN as zero."""
    return np.concatenate([np.zeros((*x.shape[:-1], 1)), np.cumsum(np.nan_to_num(x), axis=-1)], axis=-1)


def window_mean(c: np.ndarray, rows: np.ndarray, end: np.ndarray, n: int) -> np.ndarray:
    """Mean of x[rows, end-n:end] given c = cumsum0(x) of a 2-D x; windows clipped to the data."""
    T = c.shape[1] - 1
    hi = np.clip(end, 0, T)
    lo = np.clip(end - n, 0, T)
    return (c[rows, hi] - c[rows, lo]) / np.maximum(hi - lo, 1)
