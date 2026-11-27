"""Weekly forecasts for devices: units sold per device and grade, and the resale price path.

Demand: four classical baselines (last-month mean, seasonal naive, damped-trend exponential
smoothing, TSB for intermittent series) and one global LightGBM model with lifecycle and launch
features and quantile heads. Price: flat, category decay, and LightGBM on the log price ratio with
the announced successor launch as a feature.

`backtest_demand` and `backtest_price` run a rolling-origin backtest on observed data only: each
origin trains on what was known before it and forecasts 1-8 weeks ahead. Sold-out weeks are not
scored (sales there do not show demand)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

from rpe.devices.data import History, cumsum0, window_mean

HORIZONS = np.arange(1, 9)
LAUNCH_WINDOW = (-2, 8)  # weeks around a successor launch, scored separately


def _lgb(objective: str, alpha: float | None = None, n: int = 250) -> lgb.LGBMRegressor:
    kw: dict[str, Any] = dict(
        n_estimators=n,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.9,
        verbose=-1,
        n_jobs=2,
        random_state=7,
    )
    if alpha is not None:
        kw["alpha"] = alpha
    return lgb.LGBMRegressor(objective=objective, **kw)


# ---------------------------------------------------------------------------------------------
# demand features
DEMAND_FEATURES = [
    "h",
    "grade",
    "cat",
    "log_new_price",
    "age",
    "woy",
    "d_succ",
    "succ_known",
    "rel",
    "lag1",
    "m4",
    "m8",
    "m13",
    "m26",
    "dev_m4",
    "ly",
    "ly_ratio",
    "stockout8",
    "log_stock",
]


def demand_rows(hist: History, origins: np.ndarray, horizons: np.ndarray = HORIZONS, rel_future: np.ndarray | None = None) -> pd.DataFrame:
    """One row per device x grade x origin x horizon. Origin o: weeks < o are known. Target week
    w = o + h - 1. `rel_future` [M, G] replaces the price/competitor ratio when w is beyond the data
    (the price the policy plans to charge)."""
    M, G, T = hist.units.shape
    S = M * G
    U = hist.units.reshape(S, T)
    ST = hist.stock.reshape(S, T)
    with np.errstate(invalid="ignore", divide="ignore"):
        REL = (hist.prices / hist.comp).reshape(S, T)
    cu, cso = cumsum0(U), cumsum0((ST == 0).astype(float))
    dev = hist.units.sum(1)
    cdev = cumsum0(dev)
    cat = hist.cat
    cat_code = pd.Categorical(cat.category, categories=sorted(set(cat.category))).codes
    s_idx = np.arange(S)
    m_idx, g_idx = s_idx // G, s_idx % G
    parts = []
    for o in origins:
        succ = cat.successor_known(int(o) - 1)[m_idx]
        for h in horizons:
            w = int(o + h - 1)
            age = w - cat.launch_week[m_idx]
            keep = age >= 0
            if not keep.any():
                continue
            s = s_idx[keep]
            m = m_idx[keep]
            ly_w = w - 52
            ly = U[s, ly_w] if 0 <= ly_w < o else np.full(len(s), np.nan)
            ly8 = window_mean(cu, s, np.full(len(s), o - 52), 8) if o - 52 >= 8 else np.full(len(s), np.nan)
            m8 = window_mean(cu, s, np.full(len(s), o), 8)
            with np.errstate(invalid="ignore", divide="ignore"):
                ly_ratio = np.where(ly8 > 0, m8 / ly8, np.nan)
            if w < T:
                rel = REL[s, w]
                y = U[s, w]
                cens = (ST[s, w] == 0) | (U[s, w] >= ST[s, w])
            else:
                rel = rel_future.reshape(S)[s] if rel_future is not None else np.full(len(s), 1.0)
                y = np.full(len(s), np.nan)
                cens = np.zeros(len(s), bool)
            stock_o = ST[s, min(o, T - 1)] if o < T else hist.stock.reshape(S, T)[s, -1]
            parts.append(
                pd.DataFrame(
                    {
                        "s": s,
                        "m": m,
                        "o": o,
                        "h": h,
                        "w": w,
                        "grade": g_idx[keep],
                        "cat": cat_code[m],
                        "log_new_price": np.log(cat.new_price[m]),
                        "age": age[keep],
                        "woy": hist.woy[w] if w < len(hist.woy) else (hist.woy[-1] + (w - T + 1) - 1) % 52 + 1,
                        "d_succ": w - succ[keep],
                        "succ_known": np.isfinite(succ[keep]).astype(int),
                        "rel": rel,
                        "lag1": U[s, o - 1] if o >= 1 else np.nan,
                        "m4": window_mean(cu, s, np.full(len(s), o), 4),
                        "m8": m8,
                        "m13": window_mean(cu, s, np.full(len(s), o), 13),
                        "m26": window_mean(cu, s, np.full(len(s), o), 26),
                        "dev_m4": window_mean(cdev, m, np.full(len(s), o), 4),
                        "ly": ly,
                        "ly_ratio": ly_ratio,
                        "stockout8": window_mean(cso, s, np.full(len(s), o), 8),
                        "log_stock": np.log1p(stock_o),
                        "y": y,
                        "cens": cens,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# classical baselines, vectorised over series
def ets_damped(Y: np.ndarray, o: int, horizons: np.ndarray, fit_weeks: int = 52) -> np.ndarray:
    """Damped-trend exponential smoothing per series, parameters chosen per series by one-step
    squared error over the last half of the fit window. Returns [S, len(horizons)]."""
    Yw = Y[:, max(0, o - fit_weeks) : o]
    S, n = Yw.shape
    best_err = np.full(S, np.inf)
    best = np.zeros((S, len(horizons)))
    for a in (0.1, 0.2, 0.4):
        for b in (0.02, 0.1):
            phi = 0.9
            lvl = Yw[:, :4].mean(1) if n else np.zeros(S)
            tr = np.zeros(S)
            err = np.zeros(S)
            for k in range(n):
                f = lvl + phi * tr
                e = Yw[:, k] - f
                if k >= n // 2:
                    err += e * e
                lvl = f + a * e  # error-correction form of damped Holt
                tr = phi * tr + a * b * e
            fc = np.stack([lvl + sum(phi**i for i in range(1, h + 1)) * tr for h in horizons], 1)
            better = err < best_err
            best[better] = fc[better]
            best_err = np.where(better, err, best_err)
    return np.maximum(best, 0)


def tsb(Y: np.ndarray, o: int, fit_weeks: int = 52, a_size: float = 0.2, a_prob: float = 0.1) -> np.ndarray:
    """Teunter-Syntetos-Babai for intermittent demand: probability of a sale x size of a sale."""
    Yw = Y[:, max(0, o - fit_weeks) : o]
    p = (Yw > 0).mean(1)
    z = np.where((Yw > 0).any(1), Yw.sum(1) / np.maximum((Yw > 0).sum(1), 1), 0.0)
    for k in range(Yw.shape[1]):
        nz = Yw[:, k] > 0
        p = p + a_prob * (nz - p)
        z = np.where(nz, z + a_size * (Yw[:, k] - z), z)
    return p * z


def classical(hist: History, rows: pd.DataFrame) -> pd.DataFrame:
    """Adds naive, seasonal naive, ETS and TSB forecasts to demand rows."""
    M, G, T = hist.units.shape
    U = hist.units.reshape(M * G, T)
    out = rows.copy()
    out["naive"] = out["m4"]
    ratio = out["ly_ratio"].clip(0.25, 4.0)
    out["snaive"] = np.where(out["ly"].notna() & ratio.notna(), out["ly"] * ratio, out["m4"])
    out["ets"] = np.nan
    out["tsb"] = np.nan
    for o, idx in out.groupby("o").groups.items():
        sub = out.loc[idx]
        e = ets_damped(U, int(o), HORIZONS)
        tb = tsb(U, int(o))
        out.loc[idx, "ets"] = e[sub.s.to_numpy(), sub.h.to_numpy() - 1]
        out.loc[idx, "tsb"] = tb[sub.s.to_numpy()]
    return out


# ---------------------------------------------------------------------------------------------
@dataclass
class DemandModel:
    mean: lgb.LGBMRegressor
    q10: lgb.LGBMRegressor
    q90: lgb.LGBMRegressor

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[DEMAND_FEATURES]
        p50 = np.maximum(self.mean.predict(X), 0)
        lo = np.minimum(np.maximum(self.q10.predict(X), 0), p50)
        hi = np.maximum(self.q90.predict(X), p50)
        return pd.DataFrame({"lgbm": p50, "lgbm_q10": lo, "lgbm_q90": hi}, index=rows.index)


def train_demand(hist: History, before: int, weeks: int = 104, step: int = 2) -> DemandModel:
    """Global model on origins in [before - weeks, before) whose targets are known before `before`."""
    origins = np.arange(max(14, before - weeks), before, step)
    rows = demand_rows(hist, origins)
    rows = rows[(rows.w < before) & ~rows.cens & rows.y.notna()]
    X, y = rows[DEMAND_FEATURES], rows["y"]
    return DemandModel(_lgb("poisson").fit(X, y), _lgb("quantile", 0.1, 150).fit(X, y), _lgb("quantile", 0.9, 150).fit(X, y))


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def wape(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.abs(y - f).sum() / max(y.sum(), 1e-9))


def backtest_demand(hist: History, origins: np.ndarray) -> pd.DataFrame:
    """Rolling origin: train on what was known before each origin, forecast 1-8 weeks ahead."""
    out = []
    for o in origins:
        model = train_demand(hist, int(o))
        rows = demand_rows(hist, np.array([o]))
        rows = rows[(rows.w < hist.T) & ~rows.cens]
        rows = classical(hist, rows)
        rows = rows.join(model.predict(rows))
        out.append(rows)
    df = pd.concat(out, ignore_index=True)
    # scored by the real launch date (known afterwards), whether or not it was announced at the origin
    lo, hi = LAUNCH_WINDOW
    d_real = df.w - hist.cat.successor_launch_week[df.m.to_numpy()]
    df["window"] = np.where((d_real >= lo) & (d_real <= hi), "launch", "normal")
    # model-free interval for the classical forecasts: Poisson around the mean
    for c in ("naive", "snaive", "ets", "tsb"):
        df[f"{c}_q10"] = stats.poisson.ppf(0.1, np.maximum(df[c], 1e-9))
        df[f"{c}_q90"] = stats.poisson.ppf(0.9, np.maximum(df[c], 1e-9))
    return df


MODELS = ["naive", "snaive", "ets", "tsb", "lgbm"]


def demand_metrics(df: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for win, sub in [("all", df), ("normal", df[df.window == "normal"]), ("launch", df[df.window == "launch"])]:
        y = sub.y.to_numpy()
        res[win] = {
            "rows": len(sub),
            **{
                m: {
                    "wape": round(wape(y, sub[m].to_numpy()), 4),
                    "bias": round(float((sub[m].sum() - y.sum()) / max(y.sum(), 1e-9)), 4),
                    "coverage_80": round(float(((y >= sub[f"{m}_q10"]) & (y <= sub[f"{m}_q90"])).mean()), 4),
                    "pinball_q90": round(pinball(y, sub[f"{m}_q90"].to_numpy(), 0.9), 4),
                }
                for m in MODELS
            },
        }
    return res


def paired_bootstrap(df: pd.DataFrame, a: str, b: str, n: int = 400, seed: int = 3) -> dict[str, float]:
    """Relative WAPE improvement of `a` over `b`, bootstrapped by device (rows of a device move
    together). Positive: a is better."""
    rng = np.random.default_rng(seed)
    g = df.assign(ea=(df.y - df[a]).abs(), eb=(df.y - df[b]).abs()).groupby("m")[["ea", "eb", "y"]].sum()
    ea, eb = g.ea.to_numpy(), g.eb.to_numpy()
    point = 1 - ea.sum() / eb.sum()
    idx = rng.integers(0, len(g), (n, len(g)))
    boots = 1 - ea[idx].sum(1) / eb[idx].sum(1)
    return {
        "improvement": round(float(point), 4),
        "lo": round(float(np.quantile(boots, 0.025)), 4),
        "hi": round(float(np.quantile(boots, 0.975)), 4),
    }


# ---------------------------------------------------------------------------------------------
# resale price path
PRICE_FEATURES = ["h", "cat", "age", "woy", "d_succ", "succ_in_window", "gen2_in_window", "chg4", "chg13", "log_new_price"]


def _line_launches(hist: History) -> dict[str, np.ndarray]:
    cat = hist.cat
    return {ln: np.sort(cat.launch_week[cat.line == ln]) for ln in set(cat.line)}


def price_rows(hist: History, origins: np.ndarray, horizons: np.ndarray = np.arange(1, 13)) -> pd.DataFrame:
    """One row per device x origin x horizon; target log(ref[w] / ref[o-1])."""
    cat = hist.cat
    ref = hist.ref
    T = ref.shape[1]
    launches = _line_launches(hist)
    cat_code = pd.Categorical(cat.category, categories=sorted(set(cat.category))).codes
    gens = cat.gen
    parts = []
    lr = np.log(ref)
    for o in origins:
        o = int(o)
        base = lr[:, o - 1]
        ok = np.isfinite(base)
        succ = cat.successor_known(o - 1)
        # the generation after the successor (two back), if announced
        succ2 = np.array(
            [
                next((float(x) for x in launches[ln] if x > s and x - 3 <= o - 1), np.nan) if np.isfinite(s) else np.nan
                for ln, s in zip(cat.line, cat.successor_launch_week, strict=True)
            ]
        )
        chg4 = base - lr[:, max(0, o - 5)]
        chg13 = base - lr[:, max(0, o - 14)]
        for h in horizons:
            w = o + h - 1
            keep = ok & (cat.launch_week <= o - 1)
            m = np.nonzero(keep)[0]
            y = lr[m, w] - base[m] if w < T else np.full(len(m), np.nan)
            parts.append(
                pd.DataFrame(
                    {
                        "m": m,
                        "o": o,
                        "h": h,
                        "w": w,
                        "cat": cat_code[m],
                        "age": o - 1 - cat.launch_week[m],
                        "woy": hist.woy[w] if w < len(hist.woy) else (hist.woy[-1] + (w - T + 1) - 1) % 52 + 1,
                        "d_succ": w - succ[m],
                        "succ_in_window": ((succ[m] > o - 1) & (succ[m] <= w)).astype(int),
                        "gen2_in_window": ((succ2[m] > o - 1) & (succ2[m] <= w)).astype(int),
                        "chg4": chg4[m],
                        "chg13": chg13[m],
                        "log_new_price": np.log(cat.new_price[m]),
                        "gen": gens[m],
                        "y": y,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


@dataclass
class PriceModel:
    mean: lgb.LGBMRegressor
    q10: lgb.LGBMRegressor
    q90: lgb.LGBMRegressor
    decay: dict[int, float]  # weekly log change by category code (the "category decay" baseline)

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        X = rows[PRICE_FEATURES]
        p = self.mean.predict(X)
        return pd.DataFrame(
            {
                "lgbm": p,
                "lgbm_q10": np.minimum(self.q10.predict(X), p),
                "lgbm_q90": np.maximum(self.q90.predict(X), p),
                "decay": rows["cat"].map(self.decay).to_numpy() * rows["h"].to_numpy(),
                "flat": 0.0,
            },
            index=rows.index,
        )


def train_price(hist: History, before: int, weeks: int = 104) -> PriceModel:
    rows = price_rows(hist, np.arange(max(15, before - weeks), before))
    rows = rows[(rows.w < before) & rows.y.notna()]
    X, y = rows[PRICE_FEATURES], rows.y
    one = rows[rows.h == 1]
    decay = one.groupby("cat").y.mean().to_dict()
    return PriceModel(_lgb("regression").fit(X, y), _lgb("quantile", 0.1, 150).fit(X, y), _lgb("quantile", 0.9, 150).fit(X, y), decay)


def backtest_price(hist: History, origins: np.ndarray, horizons: np.ndarray = np.array([2, 4, 6, 8])) -> pd.DataFrame:
    out = []
    for o in origins:
        model = train_price(hist, int(o))
        rows = price_rows(hist, np.array([o]), horizons)
        rows = rows[(rows.w < hist.T) & rows.y.notna()]
        out.append(rows.join(model.predict(rows)))
    df = pd.concat(out, ignore_index=True)
    s1 = hist.cat.successor_launch_week[df.m.to_numpy()]
    df["launch_inside"] = (s1 > df.o - 1) & (s1 <= df.w)  # scored by the real date
    return df
