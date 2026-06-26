"""
Fetch ProGAN (GAN-architecture) fake images as a cross-architecture test generator.
Source: frp94/progan_val (ForenSynths ProGAN). label names tell which is fake.
Saves 256px lossless PNG to <Downloads>/dcd_data/gan_test/fake__progan/.
Run: python data/build_progan.py [N]
"""
import sys, os, io, json, pathlib
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
REPO = "frp94/progan_val"
OUT = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "gan_test" / "fake__progan"
OUT.mkdir(parents=True, exist_ok=True)

from huggingface_hub import hf_hub_download
from datasets import load_dataset, Features
import pyarrow.parquet as pq
from PIL import Image

# label names
names = None
try:
    ds = load_dataset(REPO, split="train", streaming=True)
    names = list(ds.features["label"].names)
except Exception as e:
    print("name lookup failed:", str(e)[:60])
print("label names:", names, flush=True)
def is_fake(l):
    if names: return "fake" in names[l].lower() or names[l] == "1"
    return l == 1

def norm(img, size=256):
    img = img.convert("RGB"); w, h = img.size; s = min(w, h); l, t = (w-s)//2, (h-s)//2
    return img.crop((l, t, l+s, t+s)).resize((size, size), Image.LANCZOS)

saved = 0
for shard in ["data/test-00001-of-00002.parquet", "data/test-00000-of-00002.parquet",
              "data/validation-00001-of-00002.parquet"]:
    if saved >= N: break
    try:
        local = hf_hub_download(REPO, shard, repo_type="dataset")
    except Exception as e:
        print("skip", shard, str(e)[:40]); continue
    pf = pq.ParquetFile(local)
    for b in pf.iter_batches(batch_size=128, columns=["image", "label"]):
        d = b.to_pydict()
        for img_s, lab in zip(d["image"], d["label"]):
            if not is_fake(lab) or saved >= N: continue
            try:
                im = Image.open(io.BytesIO(img_s["bytes"])) if isinstance(img_s, dict) else img_s
                norm(im).save(OUT / f"progan_{saved:05d}.png"); saved += 1
            except Exception:
                continue
        if saved >= N: break
    print(f"  {shard}: total saved {saved}", flush=True)

(OUT.parent / "manifest.json").write_text(json.dumps({"source": REPO, "label_names": names, "n_progan": saved}, indent=2))
print("DONE progan fakes:", saved, flush=True)
