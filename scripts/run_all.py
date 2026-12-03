"""Run every analysis and save small result tables to results/ (committed). ~45 min on a laptop CPU.

    python scripts/run_all.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_sample  # noqa: E402
from src.explain import careless_split, demand_check, demand_check_ci, grouped_shap  # noqa: E402
from src.features import build  # noqa: E402
from src.model import ablation, at_reference_quote, conformal_coverage, cross_validate, fit_full, metrics  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def step(name):
    print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)


def main():
    d = load_sample()
    photo = pd.read_csv(ROOT / "data" / "derived" / "photo_features.csv", index_col="id")
    has_photo = d.id.isin(photo.index)
    print(f"{len(d)} listings, {has_photo.sum()} with a readable photo; keeping those", flush=True)
    d = d[has_photo].reset_index(drop=True)
    X, G = build(d, photo)
    full = [c for g in G.values() for c in g]

    step("how the split changes the score")
    rows = []
    for how, label in [("random", "Random split"), ("host", "Whole hosts held out"), ("area", "Whole areas held out")]:
        rows.append({"split": label, **metrics(d.log_price, cross_validate(d, X, full, how))})
    rows.append({"split": "Careless: neighbour prices include the listing itself, random split",
                 **metrics(d.log_price, careless_split(d, X, full))})
    pd.DataFrame(rows).to_csv(RES / "split_comparison.csv", index=False)

    step("what each group of signals adds (held-out areas)")
    abl, oof = ablation(d, X, G, "area")
    abl.to_csv(RES / "ablation.csv", index=False)

    step("intervals")
    cov, width = conformal_coverage(d, oof)
    cov.assign(overall_half_width=width).to_csv(RES / "conformal.csv", index=False)

    step("does the score mean value? bookings vs over/under-pricing")
    demand_check(d, oof).to_csv(RES / "demand.csv", index=False)
    demand_check_ci(d, oof).to_csv(RES / "demand_ci.csv", index=False)

    step("full model, SHAP and values at the standard quote")
    m, Xf = fit_full(d, X, full)
    R = at_reference_quote(Xf)
    per_group, share, base = grouped_shap(m, R, G)
    share.rename("share").to_csv(RES / "shap_share.csv")
    pd.DataFrame(m.predict(R, pred_contrib=True)[:, :-1], columns=R.columns).filter(like="ph_").round(4).assign(
        id=d.id).to_csv(RES / "photo_shap.csv", index=False)

    value = np.exp(m.predict(R))
    values = pd.DataFrame({
        "id": d.id, "arrondissement": d.neighbourhood_cleansed, "room_type": d.room_type,
        "accommodates": d.accommodates, "lat": d.latitude.round(4), "lon": d.longitude.round(4),
        "asking_price": d.price, "predicted_same_quote": np.exp(oof).round(2),
        "value_standard_quote": value.round(2),
        "value_low": (value / width).round(2), "value_high": (value * width).round(2),
        "price_vs_value": np.exp(d.log_price - oof).round(3),
    })
    values = values.join(per_group.add_prefix("contrib_").round(4))
    values.to_csv(RES / "values.csv", index=False)
    pd.Series({"base_log": base, "interval_factor": width}).to_csv(RES / "meta.csv")
    for c in [c for c in photo.columns if not c.startswith("ph_pc")]:
        values[c] = X[c].to_numpy()
    values[["id", *[c for c in photo.columns if not c.startswith("ph_pc")]]].round(4).to_csv(RES / "photo_traits.csv", index=False)
    step("done")


if __name__ == "__main__":
    main()
