"""Turn a listing into model inputs, in named groups so each group's worth can be measured.

    quote     when Inside Airbnb asked for the price (season, how far ahead, stay length).
              Not part of a listing's value: the model learns it so it can be held fixed.
    place     what is being rented: type, size, beds, bathrooms, amenities
    location  where it is: coordinates, arrondissement, distance to the centre and sights,
              and what comparable listings nearby charge (computed inside each training fold)
    photos    what the main photo shows, read by CLIP
    host      how the host operates: Superhost, experience, professional or not, profile,
              registration, minimum stay
    reviews   what guests said about the place (quality scores)

Left out on purpose, so a listing's value comes from what it *is*, not from how much it is
booked (which the value is later checked against):
    review counts, reviews per month, free nights in the next year   booking signals
    the "value for money" review score                               guests rate it against the price paid
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

CENTRE = (48.8566, 2.3522)  # Hôtel de Ville
SIGHTS = {"eiffel": (48.8584, 2.2945), "louvre": (48.8606, 2.3376), "notre_dame": (48.8530, 2.3499),
          "sacre_coeur": (48.8867, 2.3431), "champs": (48.8698, 2.3075)}
REFERENCE_QUOTE = {"q_month": 10, "q_days_ahead": 28, "q_nights": 2, "q_weekday": 2}  # 2 nights, 4 weeks ahead


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _amenities(d: pd.DataFrame, top: int = 60) -> tuple[pd.DataFrame, list[str]]:
    lists = d.amenities.fillna("[]").apply(json.loads).apply(lambda xs: {x.strip().lower() for x in xs})
    counts = pd.Series([a for s in lists for a in s]).value_counts()
    # Skip near-universal ones (wifi, smoke alarm...) that can't tell listings apart.
    keep = [a for a in counts.index if 0.03 < counts[a] / len(d) < 0.97][:top]
    cols = {f"am_{re.sub(r'[^a-z0-9]+', '_', a)[:40]}": lists.apply(lambda s, a=a: int(a in s)) for a in keep}
    out = pd.DataFrame(cols, index=d.index)
    out["am_count"] = lists.apply(len)
    return out, list(out.columns)


def _baths(text: pd.Series) -> pd.DataFrame:
    t = text.fillna("").str.lower()
    n = t.str.extract(r"([\d.]+)")[0].astype(float)
    n = n.where(~t.str.contains("half"), 0.5)
    return pd.DataFrame({"baths": n, "bath_shared": t.str.contains("shared").astype(int)}, index=text.index)


def build(d: pd.DataFrame, photo: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Return the feature table and {group: [columns]}. `photo` is indexed by listing id."""
    X = pd.DataFrame(index=d.index)
    groups: dict[str, list[str]] = {}

    # quote
    ci = d.quote_checkin
    X["q_month"] = ci.dt.month
    X["q_days_ahead"] = (ci - pd.Timestamp("2026-09-16")).dt.days
    X["q_nights"] = d.quote_nights
    X["q_weekday"] = ci.dt.weekday
    groups["quote"] = ["q_month", "q_days_ahead", "q_nights", "q_weekday"]

    # place
    X["private_room"] = (d.room_type == "Private room").astype(int)
    X["property"] = d.property_type.where(d.property_type.map(d.property_type.value_counts()) >= 50, "other").astype("category")
    for c in ("accommodates", "bedrooms", "beds"):
        X[c] = d[c]
    X = X.join(_baths(d.bathrooms_text))
    am, am_cols = _amenities(d)
    X = X.join(am)
    X["desc_len"] = d.description.fillna("").str.len()
    groups["place"] = ["private_room", "property", "accommodates", "bedrooms", "beds", "baths", "bath_shared",
                       "desc_len", *am_cols]

    # location (the nearby-price feature is added per fold by `add_neighbour_price`)
    X["lat"], X["lon"] = d.latitude, d.longitude
    X["km_centre"] = km(d.latitude, d.longitude, *CENTRE)
    for name, (la, lo) in SIGHTS.items():
        X[f"km_{name}"] = km(d.latitude, d.longitude, la, lo)
    X["arrondissement"] = d.neighbourhood_cleansed.astype("category")
    groups["location"] = ["lat", "lon", "km_centre", *[f"km_{s}" for s in SIGHTS], "arrondissement", "nb_price"]

    # host
    X["superhost"] = (d.host_is_superhost == "t").astype(int)
    X["host_years"] = d.hosts_time_as_host_years
    X["host_listings"] = np.log1p(d.calculated_host_listings_count)
    X["host_entire_homes"] = np.log1p(d.calculated_host_listings_count_entire_homes)
    X["host_profile_pic"] = (d.host_has_profile_pic == "t").astype(int)
    X["host_verified"] = (d.host_identity_verified == "t").astype(int)
    X["host_about_len"] = d.host_about.fillna("").str.len()
    lic = d.license.fillna("").str.lower()
    X["license"] = np.select([lic.str.match(r"^\d{6,}"), lic.str.contains("exempt"), lic.str.contains("available")],
                             ["registered", "exempt", "on request"], "none")
    X["license"] = X["license"].astype("category")
    X["minimum_nights"] = d.minimum_nights
    groups["host"] = ["superhost", "host_years", "host_listings", "host_entire_homes", "host_profile_pic",
                      "host_verified", "host_about_len", "license", "minimum_nights"]

    # reviews
    scores = ("rating", "cleanliness", "location", "accuracy", "communication", "checkin")
    for c in scores:
        X[f"score_{c}"] = d[f"review_scores_{c}"]
    groups["reviews"] = [f"score_{c}" for c in scores]

    # photos
    if photo is not None:
        P = photo.reindex(d.id).set_axis(d.index)
        X = X.join(P)
        groups["photos"] = list(P.columns)
    return X, groups


def add_neighbour_price(X: pd.DataFrame, log_price: pd.Series, train_idx, k: int = 25) -> pd.Series:
    """Median log price of the k nearest *training* listings of the same room kind.
    Training rows leave themselves out, so nothing a row is scored on comes from its own price."""
    nb = pd.Series(np.nan, index=X.index)
    for priv in (0, 1):
        tr = [i for i in train_idx if X.at[i, "private_room"] == priv]
        allr = X.index[X.private_room == priv]
        tree = BallTree(np.radians(X.loc[tr, ["lat", "lon"]].to_numpy()), metric="haversine")
        _, ind = tree.query(np.radians(X.loc[allr, ["lat", "lon"]].to_numpy()), k=k + 1)
        trp = log_price.loc[tr].to_numpy()
        trset = set(tr)
        tr_arr = np.array(tr)
        for row, neigh in zip(allr, ind):
            ids = tr_arr[neigh]
            if row in trset:
                neigh = neigh[ids != row]
            nb.at[row] = np.median(trp[neigh[:k]])
    return nb
