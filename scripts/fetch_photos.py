"""Download each modelled listing's main photo (480 px wide) for CLIP to read.

Research use only. The photo links come from Inside Airbnb's public file, but the images
are served by Airbnb and belong to their hosts: check Airbnb's terms before running this,
keep the request rate low, and never republish the photos. They stay in data/raw/photos/
(git-ignored) and only the numbers CLIP derives from them are committed, so you do not
need this script to reproduce the study.

    python scripts/fetch_photos.py
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_sample  # noqa: E402

OUT = ROOT / "data" / "raw" / "photos"
session = requests.Session()
session.headers["User-Agent"] = "listing-value-study/1.0 (research; non-commercial)"


def fetch(item) -> str:
    lid, url = item
    p = OUT / f"{lid}.jpg"
    if p.exists():
        return "cached"
    for i in range(5):
        try:
            # The CDN only resizes under /im/: the plain path returns the 5 MB original.
            small = url.replace("muscache.com/pictures/", "muscache.com/im/pictures/") + "?im_w=480"
            r = session.get(small, timeout=30)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                tmp = p.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(p)
                return "ok"
            if r.status_code in (403, 404, 410):
                return f"gone {r.status_code}"
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    return "failed"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_sample()
    items = list(zip(d.id, d.picture_url))
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(8) as ex:
        for i, res in enumerate(ex.map(fetch, items), 1):
            key = res.split()[0]
            counts[key] = counts.get(key, 0) + 1
            if i % 1000 == 0:
                print(i, counts, flush=True)
    print("done", counts, flush=True)


if __name__ == "__main__":
    main()
