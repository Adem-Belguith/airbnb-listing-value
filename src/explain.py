"""Checks and explanations around the value model."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import add_neighbour_price
from .model import PARAMS, folds, metrics


def careless_split(d, X, cols, seed=0):
    """The common mistake: nearby price computed once on *all* listings (each listing's own
    price included in its neighbours'), then a random split. Returns out-of-fold predictions."""
    Xf = X[[c for c in cols if c in X]].copy()
    nb_all = pd.Series(np.nan, index=d.index)
    # include self: the k nearest of everyone, the listing itself first
    from sklearn.neighbors import BallTree
    for priv in (0, 1):
        rows = X.index[X.private_room == priv]
        tree = BallTree(np.radians(X.loc[rows, ["lat", "lon"]].to_numpy()), metric="haversine")
        _, ind = tree.query(np.radians(X.loc[rows, ["lat", "lon"]].to_numpy()), k=5)
        lp = d.log_price.loc[rows].to_numpy()
        nb_all.loc[rows] = np.median(lp[ind], axis=1)
    Xf["nb_price"] = nb_all
    oof = pd.Series(np.nan, index=d.index)
    for tr, te in folds(d, "random", seed=seed):
        m = lgb.LGBMRegressor(**PARAMS, random_state=seed).fit(Xf.iloc[tr], d.log_price.iloc[tr])
        oof.iloc[te] = m.predict(Xf.iloc[te])
    return oof


def demand_check(d, oof, bins=5):
    """Do listings priced above their predicted value get booked less?
    Gap = asking price / predicted value at the same quote. Bookings: reviews in the last
    12 months and Inside Airbnb's occupancy estimate (itself built from reviews). The value
    model uses no booking signals, so the two sides of this comparison are independent."""
    gap = np.exp(d.log_price - oof)
    q = pd.qcut(gap, bins, labels=[f"Q{i + 1}" for i in range(bins)])
    t = pd.DataFrame({"gap": gap, "group": q, "reviews_12m": d.number_of_reviews_ltm,
                      "occupancy_nights": d.estimated_occupancy_l365d, "rating": d.review_scores_rating})
    out = t.groupby("group", observed=True).agg(
        price_vs_value=("gap", "median"), listings=("gap", "size"),
        reviews_12m=("reviews_12m", "median"), occupancy_nights=("occupancy_nights", "median"),
        mean_occupancy_nights=("occupancy_nights", "mean"), mean_reviews_12m=("reviews_12m", "mean"))
    return out.reset_index()


def demand_check_ci(d, oof, n_boot=200, seed=0, col="estimated_occupancy_l365d"):
    """Bootstrap 95% intervals for how much less the most overpriced and most underpriced
    fifths are booked than the fairly priced middle fifth (as a share of the middle's mean).
    Prices also react to demand (hosts cut prices when bookings are slow), so this is an
    association, not proof that overpricing causes fewer bookings."""
    gap = np.exp(d.log_price - oof)
    q = pd.qcut(gap, 5, labels=False)
    y = d[col].to_numpy(float)
    groups = {k: y[q.to_numpy() == i] for k, i in [("underpriced", 0), ("fair", 2), ("overpriced", 4)]}
    rng = np.random.default_rng(seed)
    rows = []
    for name in ("underpriced", "overpriced"):
        a, m = groups[name], groups["fair"]
        boots = [rng.choice(a, len(a)).mean() / rng.choice(m, len(m)).mean() - 1 for _ in range(n_boot)]
        rows.append({"group": name, "vs fair (%)": 100 * (a.mean() / m.mean() - 1),
                     "lo": 100 * np.percentile(boots, 2.5), "hi": 100 * np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


def grouped_shap(model, Xf, groups):
    """Mean |SHAP| per signal group (log-price units) and each row's group contributions."""
    contrib = model.predict(Xf, pred_contrib=True)  # last column is the base value
    C = pd.DataFrame(contrib[:, :-1], columns=Xf.columns, index=Xf.index)
    per_group = pd.DataFrame({g: C[[c for c in cols if c in C]].sum(axis=1) for g, cols in groups.items()})
    share = per_group.abs().mean() / per_group.abs().mean().sum()
    return per_group, share.sort_values(ascending=False), float(contrib[0, -1])


def breakdown_eur(per_group_row: pd.Series, base_log: float) -> pd.DataFrame:
    """Turn one listing's log contributions into euro steps, adding groups one by one
    (largest first) from the Paris baseline."""
    order = per_group_row.abs().sort_values(ascending=False).index
    level, rows = base_log, []
    for g in order:
        new = level + per_group_row[g]
        rows.append({"group": g, "eur": np.exp(new) - np.exp(level)})
        level = new
    return pd.DataFrame(rows), float(np.exp(base_log)), float(np.exp(level))
