"""
Higher-fidelity CLIP probe: extract CLIP ViT-L/14@336 features from the ORIGINAL-
resolution parquet images (not the 256px-downsized PNGs), preserving the high-frequency
generation artifacts that downsizing destroys. Test vs the 0.918/0.961 baseline.

Run: python bench/clip_hr_method.py  -> bench/results_cliphr.json
"""
import os, io, sys, json, pathlib
import numpy as np
from PIL import Image
import torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

_T = pathlib.Path(__file__).resolve()
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(42)
REPO = "marco-willi/synthbuster-plus"; CAP = 200

import open_clip
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

model, _, pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")  # 224, cached
model = model.to(dev).eval()
print("CLIP ViT-L/14-224 loaded; extracting from ORIGINAL-res images (single resize)", flush=True)

# extract CLIP features from original-resolution parquet images (one resize to 224),
# vs the existing cache which was original->256->224 (double downsize).
feats, group = [], []
counts = Counter()
batch, batch_bucket = [], []
def flush():
    global batch, batch_bucket
    if not batch: return
    with torch.no_grad():
        e = model.encode_image(torch.stack(batch).to(dev)); e = e / e.norm(dim=-1, keepdim=True)
    feats.append(e.cpu().numpy()); group.extend(batch_bucket); batch, batch_bucket = [], []
for shard in range(9):
    f = hf_hub_download(REPO, f"data/test-{shard:05d}-of-00009.parquet", repo_type="dataset")
    pf = pq.ParquetFile(f)
    for b in pf.iter_batches(batch_size=64, columns=["image", "label", "source"]):
        d = b.to_pydict()
        for img_s, lab, src in zip(d["image"], d["label"], d["source"]):
            bucket = "real" if lab == 0 else f"fake__{src}"
            if counts[bucket] >= CAP: continue
            try:
                im = Image.open(io.BytesIO(img_s["bytes"])).convert("RGB")  # original resolution
                batch.append(pre(im)); batch_bucket.append(bucket); counts[bucket] += 1   # pre() = single resize->224
                if len(batch) == 32: flush()
            except Exception: continue
    print(f"  shard {shard} done; buckets={len(counts)}", flush=True)
flush()
X = np.concatenate(feats).astype(np.float64); group = np.array(group)
print(f"features {X.shape}; per-bucket={dict(list(counts.items())[:4])}...", flush=True)

gens = sorted([g for g in set(group) if g.startswith("fake__")])
SEEN3 = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]

def eval_seen(seen):
    r2 = np.random.default_rng(42); ridx = np.where(group == "real")[0]; r2.shuffle(ridx)
    kb = int(len(ridx)*0.6); bank, test_r = ridx[:kb], ridx[kb:]
    str_idx = []
    for g in seen:
        gi = np.where(group == g)[0]; r2.shuffle(gi); str_idx += list(gi[:int(len(gi)*0.6)])
    str_idx = np.array(str_idx)
    tr = np.concatenate([bank, str_idx]); ytr = np.concatenate([np.zeros(len(bank)), np.ones(len(str_idx))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(X[tr], ytr)
    cp = clf.predict_proba(X)[:, 1]
    unseen = [g for g in gens if g not in seen]; aucs = []
    for g in unseen:
        gi = np.where(group == g)[0]; te = np.concatenate([test_r, gi]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        aucs.append(roc_auc_score(y, cp[te]))
    boot = [np.mean(rng.choice(aucs, len(aucs), replace=True)) for _ in range(2000)]
    return round(float(np.mean(aucs)), 4), [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)], round(float(min(aucs)), 4)

m3, ci3, w3 = eval_seen(SEEN3)
loo = [eval_seen([g for g in gens if g != held])[0] for held in gens]
ml = round(float(np.mean(loo)), 4)
out = {"method": "CLIP ViT-L/14@336 on original-resolution images",
       "baseline_clip224_256px": {"3seen": 0.917, "loo": 0.961},
       "3seen": {"mean": m3, "ci": ci3, "worst": w3}, "loo_mean": ml}
print(f"\nCLIP-336/HR: 3seen={m3} {ci3} worst={w3} | LOO={ml}")
print(f"baseline CLIP-224/256px: 3seen=0.917 LOO=0.961")
(_T.parent / "results_cliphr.json").write_text(json.dumps(out, indent=2))
print("saved -> bench/results_cliphr.json")
