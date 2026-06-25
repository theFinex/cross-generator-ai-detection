"""
Prepare a clean train/test dataset for the real-data DCD study.

Academic protocol: TRAIN from the official 'train' split, TEST from the official
'test' split (no leakage). Balanced classes, lossless PNG.

  <Downloads>/dcd_data/jamiewithofs_deepfake_and_real_images/
      train/{real,fake}/*.png   (N_TRAIN each)
      test/{real,fake}/*.png     (N_TEST each)

Run: python data/prep_dataset.py [N_TRAIN] [N_TEST]
"""
import sys, os, io, json, pathlib

N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
N_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
REPO = "JamieWithofs/Deepfake-and-real-images"
SLUG = "jamiewithofs_deepfake_and_real_images"
OUT = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / SLUG

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from PIL import Image

def extract(parquet_file, split_dir, n_per_class):
    local = hf_hub_download(REPO, parquet_file, repo_type="dataset")
    pf = pq.ParquetFile(local)
    counts = {0: 0, 1: 0}   # 0=Fake, 1=Real
    name = {0: "fake", 1: "real"}
    for c in name.values():
        (OUT / split_dir / c).mkdir(parents=True, exist_ok=True)
    for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
        d = batch.to_pydict()
        for img_struct, lab in zip(d["image"], d["label"]):
            if counts.get(lab, n_per_class) >= n_per_class:
                if counts[0] >= n_per_class and counts[1] >= n_per_class:
                    return counts
                continue
            try:
                img = Image.open(io.BytesIO(img_struct["bytes"]))
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                if max(img.size) > 1024:
                    img.thumbnail((1024, 1024))
                img.save(OUT / split_dir / name[lab] / f"{name[lab]}_{counts[lab]:05d}.png")
                counts[lab] += 1
            except Exception as e:
                print("  skip", type(e).__name__, str(e)[:40], flush=True)
        if counts[0] >= n_per_class and counts[1] >= n_per_class:
            break
        print(f"  [{split_dir}] fake {counts[0]} real {counts[1]}", flush=True)
    return counts

print("== TRAIN (fakes from shard 0, reals from shard 2) ==", flush=True)
tr0 = extract("data/train-00000-of-00003.parquet", "train", N_TRAIN)  # fakes
tr2 = extract("data/train-00002-of-00003.parquet", "train", N_TRAIN)  # reals
print("== TEST (official test split) ==", flush=True)
te = extract("data/test-00000-of-00001.parquet", "test", N_TEST)

meta = {"dataset": REPO, "train": {"fake": tr0[0], "real": tr2[1]},
        "test": {"fake": te[0], "real": te[1]}}
(OUT / "split_manifest.json").write_text(json.dumps(meta, indent=2))
print("\nDONE:", json.dumps(meta), flush=True)
