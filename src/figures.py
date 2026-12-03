"""Charts for the README and notebook. Each signal group keeps one colour everywhere."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed categorical order (validated reference palette): location, place, photos, host, reviews.
GROUP_COLOR = {"location": "#257de0", "place": "#f47230", "photos": "#00b894", "host": "#f2a600",
               "reviews": "#ee7fac", "quote": "#9a9a9a"}
GROUP_LABEL = {"location": "Location", "place": "The place itself", "photos": "Photos", "host": "Host behaviour",
               "reviews": "Guest reviews", "quote": "Dates quoted"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})


def _title(ax, title, sub=None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")


def shap_share(share: pd.Series, path=None):
    s = share.drop("quote", errors="ignore")
    s = s / s.sum()
    s = s.sort_values()
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.barh([GROUP_LABEL[g] for g in s.index], 100 * s.values, color=[GROUP_COLOR[g] for g in s.index],
            height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(s.values):
        ax.text(100 * v + 0.8, i, f"{100 * v:.0f}%", va="center", color=INK, fontsize=9.5)
    ax.set_xlabel("Share of the model's total explanation (mean |SHAP|)")
    ax.set_xlim(0, 100 * s.max() + 9)
    ax.grid(axis="y", visible=False)
    _title(ax, "What a Paris listing's value is made of",
           "Average size of each group's push on the predicted price, at a standard 2-night stay")
    if path:
        fig.savefig(path)
    return fig


def ablation(abl: pd.DataFrame, path=None):
    """Median % error on held-out areas: base, base + one group, full, full minus one group."""
    add = abl[abl.model.str.startswith("+")].copy()
    base = abl.loc[abl.model == "quote + place", "median error (%)"].iloc[0]
    full = abl.loc[abl.model == "all groups", "median error (%)"].iloc[0]
    drop = abl[abl.model.str.startswith("all but")].copy()
    add["group"] = add.model.str.replace("+ ", "").str.replace(" only", "")
    drop["group"] = drop.model.str.replace("all but ", "")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    a = add.sort_values("median error (%)", ascending=False)
    axes[0].barh([GROUP_LABEL[g] for g in a.group], base - a["median error (%)"], color=[GROUP_COLOR[g] for g in a.group],
                 height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(base - a["median error (%)"]):
        axes[0].text(v + 0.05, i, f"−{v:.1f} pts", va="center", fontsize=9, color=INK)
    axes[0].set_xlabel(f"Error removed when added alone (base: {base:.1f}%)")
    b = drop[drop.group != "place"].sort_values("median error (%)")
    axes[1].barh([GROUP_LABEL[g] for g in b.group], b["median error (%)"] - full, color=[GROUP_COLOR[g] for g in b.group],
                 height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(b["median error (%)"] - full):
        axes[1].text(v + 0.02, i, f"+{v:.2f} pts", va="center", fontsize=9, color=INK)
    axes[1].set_xlabel(f"Error added when removed from the full model ({full:.1f}%)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
    fig.suptitle("What each group of signals is worth to the prediction", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK, y=1.06)
    fig.text(0.01, 0.985, "Median error in % of the price, on areas of Paris the model never saw · left: on top of "
             "size & type · right: what's lost without it", color=MUTED, fontsize=9.5, ha="left")
    fig.tight_layout()
    if path:
        fig.savefig(path)
    return fig


def splits(sc: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    s = sc.iloc[::-1]
    colors = ["#ec4647" if "Careless" in x else "#257de0" for x in s.split]
    ax.barh(s.split.str.replace(", random split", "\n+ random split"), s["median error (%)"], color=colors,
            height=0.55, edgecolor="white", linewidth=2)
    for i, v in enumerate(s["median error (%)"]):
        ax.text(v + 0.15, i, f"{v:.1f}%", va="center", fontsize=9.5, color=INK)
    ax.set_xlabel("Median error (% of price) on listings the model didn't train on")
    ax.set_xlim(0, s["median error (%)"].max() * 1.2)
    ax.grid(axis="y", visible=False)
    _title(ax, "How you test changes how good the model looks",
           "The honest test holds out whole areas of Paris · red: a common leak")
    if path:
        fig.savefig(path)
    return fig


def demand(dm: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    labels = [f"{(v - 1) * 100:+.0f}%" for v in dm.price_vs_value]
    colors = ["#9a9a9a"] * len(dm)
    colors[len(dm) // 2] = "#257de0"
    colors[-1] = "#ec4647"
    ax.bar(range(len(dm)), dm.mean_occupancy_nights, color=colors, width=0.62, edgecolor="white", linewidth=2)
    for i, v in enumerate(dm.mean_occupancy_nights):
        ax.text(i, v + 2, f"{v:.0f}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(dm)))
    ax.set_xticklabels(["Most\nunderpriced", "", "Priced at\nits value", "", "Most\noverpriced"])
    for i, l in enumerate(labels):
        ax.text(i, -0.2, l, transform=ax.get_xaxis_transform(), ha="center", fontsize=8.5, color=MUTED, va="top")
    ax.set_ylabel("Nights booked in the last year (average)")
    ax.grid(axis="x", visible=False)
    _title(ax, "Listings priced above their value get booked less",
           "Fifths of listings by asking price ÷ predicted value · occupancy as estimated by Inside Airbnb")
    if path:
        fig.savefig(path)
    return fig


def photo_effects(traits: pd.DataFrame, pshap: pd.DataFrame, base_eur: float, path=None):
    """For each photo quality: average euro effect on value, top quarter vs bottom quarter of that trait."""
    names = {"ph_bright": "Bright vs dark", "ph_professional": "Professional vs amateur",
             "ph_stylish": "Stylish vs plain", "ph_spacious": "Spacious vs cramped", "ph_view": "Shows a view"}
    photo_total = pshap.drop(columns="id").sum(axis=1)
    rows = []
    for c, label in names.items():
        q1, q3 = traits[c].quantile([0.25, 0.75])
        top, bot = photo_total[traits[c] >= q3], photo_total[traits[c] <= q1]
        rows.append((label, base_eur * (np.exp(top.mean()) - np.exp(bot.mean()))))
    r = pd.DataFrame(rows, columns=["trait", "eur"]).sort_values("eur")
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.barh(r.trait, r.eur, color=GROUP_COLOR["photos"], height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(r.eur):
        ax.text(v + (0.3 if v >= 0 else -0.3), i, f"{v:+.0f} €", va="center", ha="left" if v >= 0 else "right",
                fontsize=9.5, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in the photo's contribution to nightly value (€), top vs bottom quarter of the trait")
    lim = max(abs(r.eur).max() * 1.35, 3)
    ax.set_xlim(-lim if r.eur.min() < 0 else 0, lim)
    _title(ax, "What the main photo is worth, by what it shows",
           "Listings with the most vs least of each trait · traits overlap, so don't add the bars up")
    if path:
        fig.savefig(path)
    return fig


def value_map(values: pd.DataFrame, geojson: Path, path=None):
    """Median value of a standard entire home for 2-4 guests, per arrondissement."""
    gj = json.loads(Path(geojson).read_text(encoding="utf8"))
    v = values[(values.room_type == "Entire home/apt") & values.accommodates.between(2, 4)]
    med = v.groupby("arrondissement").value_standard_quote.median()
    fig, ax = plt.subplots(figsize=(8, 6))
    patches, vals = [], []
    for f in gj["features"]:
        name = f["properties"]["neighbourhood"]
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            patches.append(Polygon(np.array(poly[0]), closed=True))
            vals.append(med.get(name, np.nan))
    cmap = plt.get_cmap("Blues")
    pc = PatchCollection(patches, cmap=cmap, edgecolor="white", linewidth=1.2)
    pc.set_array(np.array(vals))
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect(1 / np.cos(np.radians(48.86)))
    ax.axis("off")
    cb = fig.colorbar(pc, ax=ax, shrink=0.6, pad=0.01)
    cb.set_label("€ per night, median", color=INK)
    for f in gj["features"]:
        name = f["properties"]["neighbourhood"]
        geom = f["geometry"]
        poly = np.array((geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]))
        cx, cy = poly[:, 0].mean(), poly[:, 1].mean()
        if name in med:
            ax.text(cx, cy, f"{med[name]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if med[name] > med.median() else INK)
    _title(ax, "What the same kind of stay is worth across Paris",
           "Predicted value of an entire home for 2–4 guests, 2 nights booked 4 weeks ahead")
    if path:
        fig.savefig(path)
    return fig
