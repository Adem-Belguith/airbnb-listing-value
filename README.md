# What is a Paris listing worth?

**Turning location, photos, host behaviour, the place itself and guest reviews into one value per listing,
with a range, a breakdown in euros, and a check against real bookings.**

Built on 26,759 real Paris listings (Inside Airbnb, September 2026) and their main photos, read by CLIP.

![What a Paris listing's value is made of](figures/value_parts.png)

## Findings

- **The model predicts a listing's value to within a median of €33 (15.1%)** on areas of Paris it never saw
  (R² 0.83 on log price). Each value comes with an 80% range of ×/÷1.35, so €200 means €149–€269. On held-out
  areas the range contained the real price 79–82% of the time.
- **Size and location set about 70% of a listing's value. The main photo is the next biggest lever.**
  Removing the photo signals makes the model 1.2 points worse. That's more than removing the review scores (0.6)
  and everything about the host (0.3) put together ([chart](figures/ablation.png)).
- **What the photo shows matters.** Listings whose main photo looks most stylish get about **€60 a night** more from
  their photo than those that look plainest. Professional, spacious and bright photos are each worth about €40–44
  ([chart](figures/photo_traits.png)). These traits overlap, so the amounts don't add up.
- **Host behaviour adds the least.** Superhost status, experience and being a professional add little that the
  review scores don't already carry.
- **The score means value.** Bookings fall steadily as the asking price rises above value. Listings asking 36% above
  their value are booked **16% less** than fairly priced ones (95% interval −18.5% to −13.5%), and underpriced ones
  about the same as fairly priced ones ([chart](figures/demand.png)). The model uses no booking signals, so this
  check is independent. Price and demand push each other, though, so it's an association.
- **Where value lives:** the same kind of stay is worth about €150 a night in the 19th and 20th, and €295–320
  in the 6th, 1st, 8th and 4th ([map](figures/map.png)).

**One listing, step by step.** This is a 2-guest entire flat in the Marais (3rd):

| | € / night |
|---|---|
| Paris baseline | 249 |
| The place: small, for 2 guests | −76 |
| Location: the Marais | +40 |
| Guest reviews: strong | +12 |
| Host | +11 |
| Photo: about average | −1 |
| **Value** (80% range) | **235** (174–316) |
| Asking price | 299, **29% above its value** |

**What I'd tell a host or a platform:** use the value as a pricing check, since listings asking well above it sit
empty more often. Treat the main photo as the cheapest lever a host controls, and flag listings whose photo
undersells the place.

## What "value" means

A listing's **value** is the nightly price it commands among listings that people actually book. The model learns it
from the asking prices of listings booked in the last year. It gives that value **for one standard stay: 2 nights,
booked 4 weeks ahead.** Inside Airbnb now records a price quote for specific dates, and the dates move the price a
lot: September quotes have a median of €290, the other months about €160. The model learns the quote's month, lead
time and length, so every listing can then be priced for the same stay.

**Which listings:**
- a quoted price, and at least one review in the last 12 months;
- short stays only (minimum and quoted stay of 7 nights or fewer), which leaves out Paris's 30-night rentals;
- entire homes and private rooms;
- €20–3,000 a night.

That's 26,759 of 77,149 listings, and 26,318 of them still had a photo.

## How it works

1. **Five groups of signals:**
   - **the place:** type, size, beds, bathrooms, 60 amenities;
   - **location:** coordinates, arrondissement, distance to the centre and five sights, and what the 25 nearest
     comparable listings charge;
   - **photos:** CLIP's reading of the main photo;
   - **host behaviour:** Superhost, years hosting, number of listings, profile, registration number, minimum stay;
   - **guest reviews:** six quality scores (overall, cleanliness, location, accuracy, communication, check-in).

   **Left out on purpose:** review counts, reviews per month and free nights are booking signals. Keeping them
   out means value comes from what a listing *is*, and the booking check (step 7) stays independent. With them in,
   the model was about 0.7 points more accurate, but the booking check was muddied. The "value for money" score is also
   left out, because guests rate it against the price they paid.
2. **Photos are read by CLIP**, an image model that compares a photo with written descriptions. Each photo gets five
   contrasts, a label for what it shows, and 16 summary numbers:
   - the contrasts are bright vs dark, professional vs amateur, stylish vs plain, spacious vs cramped, and a view vs
     no view;
   - the label says whether it shows a bedroom, living room, kitchen, bathroom, facade or view.

   Checks: "view" photos cluster near the Eiffel Tower, professional hosts have more professional-looking photos,
   and private rooms lead with a bedroom.
3. **A gradient-boosted model (LightGBM)** predicts log price from all of it.
4. **Honest testing:** Paris is cut into ~1 km squares and whole squares are held out, because neighbouring listings
   are often one host's identical flats. A random split, a by-host split and a common leak are shown for comparison
   ([chart](figures/splits.png)). Here they flatter the model by only 0.7 to 1.1 points, and the honest number is
   the one quoted.
5. **What each group is worth:** add each group to size and type alone, then remove each from the full model. Then
   **SHAP** splits every prediction into euro contributions per group.
6. **Ranges:** split conformal prediction. The 80th percentile of the errors made on *other* areas becomes each
   listing's ×/÷ range.
7. **Check that the score means value:** compare how often listings are booked when they ask above or below it.

## Limits

- One snapshot of one city.
- Asking prices, not prices paid.
- Occupancy is Inside Airbnb's estimate, built from reviews.
- CLIP sees only the main photo.
- Photo effects are what the model learned, not what retaking a photo would earn: a stylish photo usually also
  means a stylish flat.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate    # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

1. Download Paris's `listings.csv.gz` and `neighbourhoods.geojson` from [Inside Airbnb](https://insideairbnb.com/get-the-data/)
   (scrape of 16 September 2026) into `data/raw/`.
2. *Optional:* `python scripts/fetch_photos.py` then `python scripts/tag_photos.py` (CLIP, ~20 min on CPU).
   The CLIP numbers are already committed in `data/derived/photo_features.csv`.
3. `python scripts/run_all.py` (about 45 min) writes `results/`. Open [notebooks/analysis.ipynb](notebooks/analysis.ipynb)
   for the full walk-through.

```
src/data.py        the study sample and why each filter is there
src/features.py    the five signal groups (+ the quote dates, held fixed)
src/model.py       LightGBM, area / host / random splits, ablation, conformal ranges, standard stay
src/explain.py     the leak demo, booking check, SHAP by group, euro breakdowns
src/figures.py     the charts
```

## Credits

- Data: [Inside Airbnb](https://insideairbnb.com/), Paris, 16 September 2026, licensed CC BY 4.0.
- Listing photos belong to their hosts and are not redistributed. Only the numbers CLIP derived from them are committed.
- CLIP model: OpenCLIP ViT-B/32 trained on LAION-2B.
- This is an independent project and is not affiliated with Airbnb.
