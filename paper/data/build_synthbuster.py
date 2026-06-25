"""
Build a cross-generator benchmark from synthbuster-plus (test split).

Each image has label (0=real, 1=fake) and source (generator name). We extract
to per-generator folders so a leave-one-generator-out protocol can be composed:

  <Downloads>/dcd_data/synthbuster/real/*.png
  <Downloads>/dcd_data/synthbuster/fake__<generator>/*.png

All images center-cropped + resized to 256 (lossless PNG).
Run: python data/build_synthbuster.py [CAP_PER_BUCKET]
"""
import sys, os, io, json, pathlib
from collections import Counter

CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
REPO = "marco-willi/synthbuster-plus"
OUT = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
OUT.mkdir(parents=True, exist_ok=True)

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from PIL import Image

def norm(img, size=256):
    img = img.convert("RGB"); w, h = img.size
    s = min(w, h); l, t = (w-s)//2, (h-s)//2
    return img.crop((l, t, l+s, t+s)).resize((size, size), Image.LANCZOS)

LABELS = {0: "real", 1: "fake"}
counts = Counter()
for shard in range(9):
    fname = f"data/test-{shard:05d}-of-00009.parquet"
    print(f"== shard {shard}: downloading {fname}", flush=True)
    local = hf_hub_download(REPO, fname, repo_type="dataset")
    pf = pq.ParquetFile(local)
    for b in pf.iter_batches(batch_size=128, columns=["image", "label", "source"]):
        d = b.to_pydict()
        for img_s, lab, src in zip(d["image"], d["label"], d["source"]):
            bucket = "real" if lab == 0 else f"fake__{src}"
            if counts[bucket] >= CAP:
                continue
            try:
                im = Image.open(io.BytesIO(img_s["bytes"]))
                (OUT / bucket).mkdir(exist_ok=True)
                norm(im).save(OUT / bucket / f"{counts[bucket]:05d}.png")
                counts[bucket] += 1
            except Exception as e:
                print("  skip", type(e).__name__, str(e)[:40], flush=True)
    print(f"   running counts: {dict(counts)}", flush=True)

(OUT / "manifest.json").write_text(json.dumps(dict(counts), indent=2))
print("\nDONE:", json.dumps(dict(counts)), flush=True)
