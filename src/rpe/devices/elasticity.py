"""How demand for a device responds to our price, three ways.

- `randomised`: Poisson regression of sales per device and grade on the randomised test multiplier,
  with device, week and grade effects, on test-cell weeks only; a sold-out week counts as "demand
  was at least the stock" (censored likelihood), because dropping it would hide the weeks in which
  a price cut worked. This is what the engine uses (ADR 0003): the multiplier is
  assigned by a hash, so nothing that drives demand can be correlated with it.
- `naive`: log sales on log(our price / competitor), device effects, all other weeks. Today's prices
  react to stock cover, and cover reacts to demand shocks, so this is confounded.
- `dml`: double machine learning (partially linear, cross-fitted by device): residualise sales and
  price on lags, stock, lifecycle and season with LightGBM, regress residual on residual. Better
  than naive when the confounders are observed, biased when they are not.

Category estimates are pooled towards each other by empirical Bayes (partial pooling): a category
with few test weeks borrows strength from the others."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

from rpe.devices.data import History, cumsum0, window_mean
from rpe.devices.rules import price_test


def device_weeks(hist: History) -> pd.DataFrame:
    """One row per device-week with stock on the shelf; flags sold-out grades."""
    M, _, T = hist.units.shape
    cat = hist.cat
    weeks = np.arange(T)
    inside, mult = price_test(cat.model_id[:, None], weeks[None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.log(hist.prices / hist.comp)
    on = hist.stock > 0
    wts = np.where(on, hist.stock, 0.0)
    log_rel = np.where(wts.sum(1) > 0, (np.nan_to_num(lr) * wts).sum(1) / np.maximum(wts.sum(1), 1e-9), np.nan)
    sold_out = ((hist.units >= hist.stock) & on).any(1)
    units = hist.units.sum(1)
    stock = hist.stock.sum(1)
    cu = cumsum0(units)
    mg, tg = np.meshgrid(np.arange(M), weeks, indexing="ij")
    mm, tt = mg.ravel(), tg.ravel()
    df = pd.DataFrame(
        {
            "m": mm,
            "t": tt,
            "cat": cat.category[mm],
            "units": units.ravel(),
            "stock": stock.ravel(),
            "grades_on": on.sum(1).ravel(),
            "log_rel": log_rel.ravel(),
            "sold_out": sold_out.ravel(),
            "test": inside.ravel(),
            "log_mult": np.log(mult).ravel(),
            "age": tt - cat.launch_week[mm],
            "woy": hist.woy[tt],
            "d_succ": tt - cat.successor_launch_week[mm].astype(float),
            "log_new_price": np.log(cat.new_price[mm]),
            "gen": cat.gen[mm],
            "lag1": window_mean(cu, mm, tt, 1),
            "m4": window_mean(cu, mm, tt, 4),
            "m13": window_mean(cu, mm, tt, 13),
        }
    )
    df["d_succ"] = df["d_succ"].clip(-30, 60)
    return df[(df.stock > 0) & (df.age >= 8) & (df.t >= 14) & np.isfinite(df.log_rel)].reset_index(drop=True)


@dataclass
class Estimate:
    by_category: dict[str, float]  # elasticity, positive number: % sales lost per % price
    se: dict[str, float]
    pooled: dict[str, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        r = {"raw": {k: round(v, 3) for k, v in self.by_category.items()}, "se": {k: round(v, 3) for k, v in self.se.items()}}
        if self.pooled:
            r["pooled"] = {k: round(v, 3) for k, v in self.pooled.items()}
        return r


def pool(est: dict[str, float], se: dict[str, float]) -> dict[str, float]:
    """Empirical-Bayes shrinkage towards the precision-weighted mean (method-of-moments tau^2)."""
    k = list(est)
    x = np.array([est[c] for c in k])
    s2 = np.array([se[c] ** 2 for c in k])
    w = 1 / s2
    mu = float((w * x).sum() / w.sum())
    tau2 = max(0.0, float(np.var(x, ddof=1) - s2.mean())) if len(x) > 1 else 0.0
    if tau2 == 0:
        return {c: mu for c in k}
    shrunk = (x / s2 + mu / tau2) / (1 / s2 + 1 / tau2)
    return {c: float(v) for c, v in zip(k, shrunk, strict=True)}


def sku_weeks(hist: History) -> pd.DataFrame:
    """Device x grade x week rows in a randomised price cell, with stock on the shelf."""
    M, G, T = hist.units.shape
    cat = hist.cat
    weeks = np.arange(T)
    inside, mult = price_test(cat.model_id[:, None], weeks[None, :])
    mm, gg, tt = np.meshgrid(np.arange(M), np.arange(G), weeks, indexing="ij")
    keep = (hist.stock > 0) & inside[:, None, :] & ((tt - cat.launch_week[mm]) >= 8) & (tt >= 14)
    return pd.DataFrame(
        {
            "m": mm[keep],
            "g": gg[keep],
            "t": tt[keep],
            "cat": cat.category[mm[keep]],
            "units": hist.units[keep],
            "stock": hist.stock[keep],
            "log_mult": np.log(np.broadcast_to(mult[:, None, :], hist.units.shape)[keep]),
            "log_rel": np.log(hist.prices[keep] / hist.comp[keep]),
        }
    )


def _censored_poisson(X: sparse.csr_matrix, y: np.ndarray, cap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MLE of log E[demand] = X b when sales are capped by stock: a sold-out week says only that
    demand was at least the stock. Returns (b, per-row score matrix for a sandwich)."""
    from scipy import optimize, stats

    cens = y >= cap

    def parts(b):
        mu = np.exp(np.clip(X @ b, -30, 30))
        ll = np.where(cens, 0.0, y * np.log(mu) - mu)
        sf = stats.poisson.sf(cap - 1, mu)  # P(demand >= stock)
        ll = np.where(cens, np.log(np.maximum(sf, 1e-300)), ll)
        # d ll / d eta
        pmf = stats.poisson.pmf(cap - 1, mu)
        g = np.where(cens, mu * pmf / np.maximum(sf, 1e-300), y - mu)
        return ll, g

    def f(b):
        ll, g = parts(b)
        return -ll.sum(), -(X.T @ g)

    b0 = np.zeros(X.shape[1])
    res = optimize.minimize(f, b0, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    _, g = parts(res.x)
    return res.x, g


def randomised(hist: History) -> Estimate:
    d = sku_weeks(hist)
    cats = sorted(d.cat.unique())
    n = len(d)
    rows = np.arange(n)

    def onehot(codes, k, drop=False):
        m = sparse.csr_matrix((np.ones(n), (rows, codes)), shape=(n, k))
        return m[:, 1:] if drop else m

    mc, mu_ = pd.factorize(d.m)
    tc, tu = pd.factorize(d.t)
    gc, gu = pd.factorize(d.g)
    slopes = sparse.csr_matrix(np.stack([(d.cat == c).to_numpy() * d.log_mult.to_numpy() for c in cats], 1))
    X = sparse.hstack([slopes, onehot(mc, len(mu_)), onehot(tc, len(tu), True), onehot(gc, len(gu), True)]).tocsr()
    b, g = _censored_poisson(X, d.units.to_numpy(float), d.stock.to_numpy(float))
    # cluster-robust (by device) sandwich on the slopes; bread from the score outer products
    score = X.multiply(g[:, None]).tocsr()
    clusters = sparse.csr_matrix((np.ones(n), (mc, rows)), shape=(len(mu_), n)) @ score
    meat = (clusters.T @ clusters).toarray()
    bread = (score.T @ score).toarray() + 1e-8 * np.eye(X.shape[1])
    inv = np.linalg.pinv(bread)
    cov = inv @ meat @ inv
    # first stage: how much of the multiplier reached the shelf price. Today's cover rule reacts to
    # the extra sales a cut brings and partly undoes it, so the reduced form understates the
    # response; dividing by the first stage gives the response to the price actually charged (IV).
    from scipy.sparse.linalg import lsqr

    fs = lsqr(X, d.log_rel.to_numpy() - d.log_rel.mean(), atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    first = {c: float(fs[i]) for i, c in enumerate(cats)}
    est = {c: float(-b[i] / first[c]) for i, c in enumerate(cats)}
    se = {c: float(np.sqrt(max(cov[i, i], 1e-12)) / abs(first[c])) for i, c in enumerate(cats)}
    out = Estimate(est, se, pool(est, se))
    out.first_stage = first  # type: ignore[attr-defined]
    return out


def naive(dw: pd.DataFrame) -> Estimate:
    d = dw[~dw.test & ~dw.sold_out].copy()
    d["y"] = np.log(d.units + 0.5)
    est, se = {}, {}
    for c, sub in d.groupby("cat"):
        y = sub.y - sub.groupby("m").y.transform("mean")
        x = sub.log_rel - sub.groupby("m").log_rel.transform("mean")
        b = float((x * y).sum() / (x * x).sum())
        r = y - b * x
        est[c] = -b
        se[c] = float(np.sqrt((r * r).sum() / max(len(sub) - 2, 1) / (x * x).sum()))
    return Estimate(est, se)


DML_X = ["lag1", "m4", "m13", "stock", "grades_on", "age", "woy", "d_succ", "log_new_price", "gen", "cat_code"]


def dml(dw: pd.DataFrame, folds: int = 5, seed: int = 5) -> Estimate:
    d = dw[~dw.test & ~dw.sold_out].copy().reset_index(drop=True)
    d["y"] = np.log(d.units + 0.5)
    d["cat_code"] = pd.factorize(d.cat)[0]
    rng = np.random.default_rng(seed)
    fold_of_m = {m: rng.integers(folds) for m in d.m.unique()}
    f = d.m.map(fold_of_m).to_numpy()
    ry, rd = np.zeros(len(d)), np.zeros(len(d))
    for k in range(folds):
        tr, te = f != k, f == k
        for target, out in (("y", ry), ("log_rel", rd)):
            mdl = lgb.LGBMRegressor(
                n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=40, verbose=-1, n_jobs=2, random_state=7
            )
            mdl.fit(d.loc[tr, DML_X], d.loc[tr, target])
            out[te] = d.loc[te, target].to_numpy() - mdl.predict(d.loc[te, DML_X])
    est, se = {}, {}
    for c in sorted(d.cat.unique()):
        i = (d.cat == c).to_numpy()
        b = float((ry[i] * rd[i]).sum() / (rd[i] ** 2).sum())
        psi = (ry[i] - b * rd[i]) * rd[i]
        est[c] = -b
        se[c] = float(np.sqrt((psi**2).mean() / ((rd[i] ** 2).mean() ** 2) / i.sum()))
    return Estimate(est, se)


def acceptance(hist: History) -> dict[str, Any]:
    """P(seller accepts) = sigmoid(a_category + b log(offer / buy-back quote)), from the
    randomised offer-test weeks of devices with a scraped quote."""
    from rpe.devices.rules import offer_test

    cat = hist.cat
    T = hist.offers.shape[1]
    inside, _ = offer_test(cat.model_id[:, None], np.arange(T)[None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.log(hist.offers / hist.quote)
    ok = inside & np.isfinite(x) & (hist.shown > 0)
    mm, tt = np.nonzero(ok)
    cats = sorted(set(cat.category))
    cc = np.array([cats.index(c) for c in cat.category[mm]])
    X = np.column_stack([np.eye(len(cats))[cc], x[mm, tt]])
    k = hist.accepted[mm, tt]
    n = hist.shown[mm, tt]
    beta = np.zeros(X.shape[1])
    for _ in range(50):  # binomial IRLS
        eta = X @ beta
        p = 1 / (1 + np.exp(-eta))
        W = n * p * (1 - p) + 1e-9
        z = eta + (k - n * p) / W
        beta = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1]), X.T @ (W * z))
    # quote ratio to the observed reference, to fill devices without a scraped quote
    with np.errstate(invalid="ignore", divide="ignore"):
        qr = np.nanmedian(hist.quote / hist.ref, axis=1)
    by_cat = {c: float(np.nanmedian(qr[cat.category == c])) for c in cats}
    return {"intercept": {c: float(beta[i]) for i, c in enumerate(cats)}, "slope": float(beta[-1]), "quote_to_ref": by_cat, "rows": len(mm)}
