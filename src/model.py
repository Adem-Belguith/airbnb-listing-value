"""Fit, test and explain the listing-value model.

The model predicts log nightly price; errors are reported back in euros.
Testing is out-of-sample by *area*: Paris is cut into ~1 km squares and whole
squares are held out, because neighbouring listings (often the same host's
near-identical flats) would otherwise appear on both sides of the split.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from .features import REFERENCE_QUOTE, add_neighbour_price

PARAMS = dict(objective="regression", learning_rate=0.03, n_estimators=1500, num_leaves=63, min_child_samples=30,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=-1)


def spatial_blocks(d: pd.DataFrame, size_km: float = 1.0) -> np.ndarray:
    lat0 = d.latitude.mean()
    y = np.floor(d.latitude * 111.0 / size_km)
    x = np.floor(d.longitude * 111.0 * np.cos(np.radians(lat0)) / size_km)
    return (y.astype(int).astype(str) + "_" + x.astype(int).astype(str)).to_numpy()


def folds(d: pd.DataFrame, how: str, k: int = 5, seed: int = 0):
    if how == "random":
        return list(KFold(k, shuffle=True, random_state=seed).split(d))
    groups = {"area": spatial_blocks(d), "host": d.host_id.to_numpy()}[how]
    return list(GroupKFold(k).split(d, groups=groups))


def metrics(y_log, p_log) -> dict:
    y, p = np.exp(y_log), np.exp(p_log)
    ss = ((y_log - y_log.mean()) ** 2).sum()
    return {"R2 (log price)": 1 - ((y_log - p_log) ** 2).sum() / ss,
            "median error (EUR)": float(np.median(np.abs(y - p))),
            "median error (%)": float(np.median(np.abs(y - p) / y) * 100)}


def cross_validate(d, X, cols, how="area", k=5, seed=0, return_models=False):
    """Out-of-fold predictions (log price) using only `cols`."""
    y = d.log_price
    oof = pd.Series(np.nan, index=d.index)
    models = []
    for tr, te in folds(d, how, k, seed):
        Xf = X[[c for c in cols if c in X]].copy()
        if "nb_price" in cols:
            Xf["nb_price"] = add_neighbour_price(X, y, d.index[tr])
        m = lgb.LGBMRegressor(**PARAMS, random_state=seed)
        m.fit(Xf.iloc[tr], y.iloc[tr])
        oof.iloc[te] = m.predict(Xf.iloc[te])
        models.append(m)
    return (oof, models) if return_models else oof


def ablation(d, X, groups, how="area"):
    """What each group adds: start from quote + place, add one group at a time,
    then also drop one group at a time from the full model."""
    rows = []
    base = groups["quote"] + groups["place"]
    full = [c for g in groups.values() for c in g]
    rows.append({"model": "quote + place", **metrics(d.log_price, cross_validate(d, X, base, how))})
    for g in [g for g in groups if g not in ("quote", "place")]:
        rows.append({"model": f"+ {g} only", **metrics(d.log_price, cross_validate(d, X, base + groups[g], how))})
    oof_full = cross_validate(d, X, full, how)
    rows.append({"model": "all groups", **metrics(d.log_price, oof_full)})
    for g in [g for g in groups if g not in ("quote",)]:
        cols = [c for c in full if c not in groups[g]]
        rows.append({"model": f"all but {g}", **metrics(d.log_price, cross_validate(d, X, cols, how))})
    return pd.DataFrame(rows), oof_full


def conformal_coverage(d, oof, how="area", level=0.8):
    """Interval = prediction x/÷ the level-quantile of |log error| learned on the *other* folds."""
    err = (d.log_price - oof).abs()
    rows = []
    for i, (tr, te) in enumerate(folds(d, how)):
        q = np.quantile(err.iloc[tr], level)
        rows.append({"fold": i + 1, "half-width (x/÷)": float(np.exp(q)),
                     "coverage": float((err.iloc[te] <= q).mean())})
    return pd.DataFrame(rows), float(np.exp(np.quantile(err, level)))


def fit_full(d, X, cols, seed=0):
    Xf = X[[c for c in cols if c in X]].copy()
    if "nb_price" in cols:
        Xf["nb_price"] = add_neighbour_price(X, d.log_price, d.index)
    m = lgb.LGBMRegressor(**PARAMS, random_state=seed).fit(Xf, d.log_price)
    return m, Xf


def at_reference_quote(Xf: pd.DataFrame) -> pd.DataFrame:
    """Same listings, all priced for the same standard stay (2 nights, 4 weeks ahead)."""
    R = Xf.copy()
    for c, v in REFERENCE_QUOTE.items():
        if c in R:
            R[c] = v
    return R
