"""Read each listing's main photo with CLIP and save only the resulting numbers.

Three kinds of numbers per photo, all in data/derived/photo_features.csv (committed):
  ph_<quality>   how much more the photo looks like the first description than the second
                 (bright vs dark, professional vs amateur, ...), in CLIP similarity points
  ph_shows_<x>   what the photo shows: bedroom, living room, kitchen, bathroom, facade, view
  ph_pc1..16     the photo's first 16 principal components: the rest of what CLIP sees,
                 without names

    python scripts/tag_photos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_sample  # noqa: E402

PHOTOS = ROOT / "data" / "raw" / "photos"
OUT = ROOT / "data" / "derived" / "photo_features.csv"
MODEL, WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"

QUALITIES = {
    "bright": ("a bright, sunlit room", "a dark, dimly lit room"),
    "professional": ("a professional, well-composed real estate photo", "a blurry, badly framed amateur phone photo"),
    "stylish": ("a stylish, elegantly decorated Parisian apartment", "a plain, dated, basic room"),
    "spacious": ("a spacious, airy room", "a small, cramped, cluttered room"),
    "view": ("a view over Paris rooftops or the Eiffel Tower", "an interior room with no view"),
}
SHOWS = {
    "bedroom": "a photo of a bed in a bedroom",
    "living": "a photo of a living room with a sofa",
    "kitchen": "a photo of a kitchen",
    "bathroom": "a photo of a bathroom",
    "facade": "a photo of a building facade or a street",
    "view": "a photo of the view from a window or balcony",
}


@torch.no_grad()
def main():
    d = load_sample()
    ids = [i for i in d.id if (PHOTOS / f"{i}.jpg").exists()]
    print(f"{len(ids)} of {len(d)} listings have a photo", flush=True)

    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS)
    tok = open_clip.get_tokenizer(MODEL)
    model.eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    def enc_text(texts):
        t = model.encode_text(tok(texts))
        return t / t.norm(dim=-1, keepdim=True)

    pos = enc_text([a for a, _ in QUALITIES.values()])
    neg = enc_text([b for _, b in QUALITIES.values()])
    shows = enc_text(list(SHOWS.values()))

    embs, kept = [], []
    for start in range(0, len(ids), 128):
        batch, ok = [], []
        for i in ids[start:start + 128]:
            try:
                batch.append(preprocess(Image.open(PHOTOS / f"{i}.jpg").convert("RGB")))
                ok.append(i)
            except Exception:
                pass  # unreadable file: treated as no photo
        f = model.encode_image(torch.stack(batch))
        embs.append((f / f.norm(dim=-1, keepdim=True)).numpy())
        kept += ok
        if (start // 128) % 20 == 0:
            print(f"{start + len(batch)}/{len(ids)}", flush=True)
    E = np.vstack(embs)
    Et = torch.from_numpy(E)

    out = pd.DataFrame(index=pd.Index(kept, name="id"))
    q = (Et @ pos.T - Et @ neg.T).numpy() * 100
    for j, name in enumerate(QUALITIES):
        out[f"ph_{name}"] = q[:, j].round(3)
    logits = 100 * (Et @ shows.T)
    probs = torch.softmax(logits, dim=1).numpy()
    for j, name in enumerate(SHOWS):
        out[f"ph_shows_{name}"] = probs[:, j].round(4)
    pcs = PCA(16, random_state=0).fit_transform(E)
    for j in range(16):
        out[f"ph_pc{j + 1}"] = pcs[:, j].round(4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT)
    print(f"saved {OUT}: {len(out)} photos")
    print(out.filter(like="ph_shows").idxmax(axis=1).value_counts())


if __name__ == "__main__":
    main()
