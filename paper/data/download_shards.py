"""
Efficient real-vs-fake download via direct parquet shards (original image bytes,
no re-compression). For JamieWithofs/Deepfake-and-real-images the train split is
ordered Fake(0) then Real(1): shard 0 = fakes, shard 2 = reals.

Saves LOSSLESS PNG to <Downloads>/dcd_data/<slug>/{real,fake}.
Run: python data/download_shards.py [N_PER_CLASS]
"""
import sys, os, io, json, pathlib

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
REPO = "JamieWithofs/Deepfake-and-real-images"
SLUG = "jamiewithofs_deepfake_and_real_images"

DOWNLOADS = pathlib.Path(os.path.expanduser("~")) / "Downloads"
OUT = DOWNLOADS / "dcd_data" / SLUG
for c in ("real", "fake"):
    (OUT / c).mkdir(parents=True, exist_ok=True)

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from PIL import Image as PILImage

# (parquet file, target label int, class folder)
JOBS = [
    ("data/train-00000-of-00003.parquet", 0, "fake"),
    ("data/train-00002-of-00003.parquet", 1, "real"),
]

manifest = {"dataset": REPO, "slug": SLUG, "n_per_class": N, "saved": {}}

for fname, target_label, cls in JOBS:
    print(f"\n== {cls}: downloading shard {fname} ...", flush=True)
    local = hf_hub_download(REPO, fname, repo_type="dataset")
    print(f"   got {local}", flush=True)
    pf = pq.ParquetFile(local)
    saved = 0
    for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
        d = batch.to_pydict()
        for img_struct, lab in zip(d["image"], d["label"]):
            if lab != target_label:
                continue
            try:
                img = PILImage.open(io.BytesIO(img_struct["bytes"]))
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                if max(img.size) > 1024:
                    img.thumbnail((1024, 1024))
                img.save(OUT / cls / f"{cls}_{saved:05d}.png")
                saved += 1
            except Exception as e:
                print("   skip:", type(e).__name__, str(e)[:50], flush=True)
                continue
            if saved % 200 == 0:
                print(f"   {cls}: {saved}/{N}", flush=True)
            if saved >= N:
                break
        if saved >= N:
            break
    manifest["saved"][cls] = saved
    print(f"   {cls}: saved {saved}", flush=True)

(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("\nDONE:", json.dumps(manifest["saved"]), flush=True)
