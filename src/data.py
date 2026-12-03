"""Load Inside Airbnb's Paris listings (scrape of 16 Sept 2026) and build the modelling sample.

Which listings are in the study, and why:
- a price was quoted (the listing was bookable on Inside Airbnb's sample dates)
- at least one review in the last 12 months, so the price is one people actually pay
- minimum stay of 7 nights or fewer and a quoted stay of 7 nights or fewer: the short-stay market
  (Paris also has many 30-night-minimum rentals, a different product)
- entire homes and private rooms (hotel and shared rooms are too few)
- quoted price between EUR 20 and EUR 3,000 a night (outside that are placeholders)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SCRAPE_DATE = pd.Timestamp("2026-09-16")


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW / "listings.csv.gz", low_memory=False)


def load_sample(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    d = load_raw() if raw is None else raw
    checkin = pd.to_datetime(d.price_quote_checkin_date)
    nights = (pd.to_datetime(d.price_quote_checkout_date) - checkin).dt.days
    price = d.price_quote_price_per_night
    keep = (
        price.notna()
        & (d.number_of_reviews_ltm > 0)
        & (d.minimum_nights <= 7)
        & (nights <= 7)
        & d.room_type.isin(["Entire home/apt", "Private room"])
        & price.between(20, 3000)
    )
    out = d[keep].copy()
    out["price"] = price[keep]
    out["log_price"] = np.log(out.price)
    out["quote_checkin"] = checkin[keep]
    out["quote_nights"] = nights[keep]
    return out.reset_index(drop=True)
