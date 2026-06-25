"""
Download a balanced real-vs-AI-generated image set for honest DCD evaluation.

Saves LOSSLESS PNG (JPEG would add compression artifacts that corrupt the
PSD / noise-signal features DCD depends on) into the user's Downloads folder:

    <Downloads>/dcd_data/<slug>/real/*.png
    <Downloads>/dcd_data/<slug>/fake/*.png

Run:  python data/download_real_data.py [N_PER_CLASS] [DATASET]
Default dataset: JamieWithofs/Deepfake-and-real-images (256x256 face photos).
"""
import sys, os, pathlib, json, re

N_PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
DATASET = sys.argv[2] if len(sys.argv) > 2 else "JamieWithofs/Deepfake-and-real-images"
SLUG = re.sub(r"[^a-zA-Z0-9]+", "_", DATASET).strip("_").lower()

DOWNLOADS = pathlib.Path(os.path.expanduser("~")) / "Downloads"
OUT = DOWNLOADS / "dcd_data" / SLUG
(OUT / "real").mkdir(parents=True, exist_ok=True)
(OUT / "fake").mkdir(parents=True, exist_ok=True)

import io
from datasets import load_dataset, Image as HFImage
from PIL import Image as PILImage

print(f"Loading {DATASET} (streaming) -> {OUT}", flush=True)
ds = load_dataset(DATASET, split="train", streaming=True)

names = None
try:
    names = list(ds.features["label"].names)
except Exception:
    pass
print("label names:", names, flush=True)

# Disable image decoding so we can skip discarded rows without paying PIL decode.
ds = ds.cast_column("image", HFImage(decode=False))

def is_real(label_int):
    if names:
        return "real" in names[label_int].lower()
    return label_int == 1   # fallback

counts = {"real": 0, "fake": 0}
seen = 0
for ex in ds:
    seen += 1
    if counts["real"] >= N_PER_CLASS and counts["fake"] >= N_PER_CLASS:
        break
    cls = "real" if is_real(ex["label"]) else "fake"
    if counts[cls] >= N_PER_CLASS:
        if seen % 2000 == 0:
            print(f"  scanned {seen} | real {counts['real']} fake {counts['fake']} (skipping)", flush=True)
        continue
    try:
        raw = ex["image"]                       # {'bytes':..., 'path':...}, NOT decoded
        img = PILImage.open(io.BytesIO(raw["bytes"]))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        if max(img.size) > 1024:
            img.thumbnail((1024, 1024))
        img.save(OUT / cls / f"{cls}_{counts[cls]:05d}.png")   # PNG = lossless
        counts[cls] += 1
    except Exception as e:
        print("  skip:", type(e).__name__, str(e)[:50], flush=True)
        continue
    if counts[cls] % 200 == 0:
        print(f"  scanned {seen} | real {counts['real']} fake {counts['fake']}", flush=True)

meta = {"dataset": DATASET, "slug": SLUG, "label_names": names,
        "n_real": counts["real"], "n_fake": counts["fake"],
        "out_dir": str(OUT), "format": "PNG (lossless)"}
(OUT / "manifest.json").write_text(json.dumps(meta, indent=2))
print("\nDONE:", json.dumps(meta), flush=True)
