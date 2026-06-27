"""
Multi-view forensic CLIP: from original-resolution images, extract CLIP ViT-L/14@336
features on (1) several crops (center + 4 corners) and (2) a high-pass residual crop,
then test single-view, crop-pooled, residual, and ensembled probes vs the 0.918/0.961
baseline. Crops preserve local generation artifacts that a single resize destroys.

Run: python bench/clip_multiview.py  -> bench/results_multiview.json
"""
import os, io, json, pathlib
import numpy as np
from PIL import Image, ImageFilter
import torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import open_clip
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

_T = pathlib.Path(__file__).resolve()
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(42)
REPO = "marco-willi/synthbuster-plus"; CAP = 200; S = 224

model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
model = model.to(dev).eval()
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

def to_tensor(im):
    x = torch.from_numpy(np.asarray(im, dtype=np.float32)/255.0).permute(2, 0, 1)
    return (x - MEAN) / STD

def crops_of(im):
    """center + 4 corner 336 crops of an image resized so short side ~ 1.4*S."""
    w, h = im.size; scale = int(S*1.4)/min(w, h)
    im2 = im.resize((max(S, int(w*scale)), max(S, int(h*scale))), Image.LANCZOS)
    W, H = im2.size
    boxes = [((W-S)//2, (H-S)//2), (0, 0), (W-S, 0), (0, H-S), (W-S, H-S)]
    return [im2.crop((x, y, x+S, y+S)) for x, y in boxes]

def residual_crop(im):
    c = im.resize((S, S), Image.LANCZOS)
    hp = Image.fromarray(np.clip(np.asarray(c, float) - np.asarray(c.filter(ImageFilter.GaussianBlur(1.5)), float) + 128, 0, 255).astype(np.uint8))
    return hp

feat_center, feat_pool, feat_res, group = [], [], [], []
counts = Counter()
buf_c, buf_p, buf_r, buf_g = [], [], [], []
def flush():
    global buf_c, buf_p, buf_r, buf_g
    if not buf_g: return
    with torch.no_grad():
        ec = model.encode_image(torch.stack(buf_c).to(dev)); ec = (ec/ec.norm(dim=-1, keepdim=True)).cpu().numpy()
        # pooled: average of 5 crops per image
        bp = torch.stack(buf_p).to(dev)  # (N*5,3,S,S)
        ep = model.encode_image(bp); ep = (ep/ep.norm(dim=-1, keepdim=True)).reshape(len(buf_g), 5, -1).mean(1).cpu().numpy()
        er = model.encode_image(torch.stack(buf_r).to(dev)); er = (er/er.norm(dim=-1, keepdim=True)).cpu().numpy()
    feat_center.append(ec); feat_pool.append(ep); feat_res.append(er); group.extend(buf_g)
    buf_c, buf_p, buf_r, buf_g = [], [], [], []

for shard in range(9):
    f = hf_hub_download(REPO, f"data/test-{shard:05d}-of-00009.parquet", repo_type="dataset")
    for b in pq.ParquetFile(f).iter_batches(batch_size=32, columns=["image", "label", "source"]):
        d = b.to_pydict()
        for img_s, lab, src in zip(d["image"], d["label"], d["source"]):
            bucket = "real" if lab == 0 else f"fake__{src}"
            if counts[bucket] >= CAP: continue
            try:
                im = Image.open(io.BytesIO(img_s["bytes"])).convert("RGB")
                cs = crops_of(im)
                buf_c.append(to_tensor(cs[0])); buf_p.extend([to_tensor(c) for c in cs]); buf_r.append(to_tensor(residual_crop(im)))
                buf_g.append(bucket); counts[bucket] += 1
                if len(buf_g) == 16: flush()
            except Exception: continue
    print(f"  shard {shard}; buckets={len(counts)}", flush=True)
flush()
CENTER = np.concatenate(feat_center).astype(np.float64)
POOL = np.concatenate(feat_pool).astype(np.float64)
RES = np.concatenate(feat_res).astype(np.float64)
group = np.array(group)
np.savez(_T.parent / "multiview_features.npz", center=CENTER, pool=POOL, res=RES, groups=group)
print(f"center{CENTER.shape} pool{POOL.shape} res{RES.shape}", flush=True)
gens = sorted([g for g in set(group) if g.startswith("fake__")])
SEEN3 = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]

def probe_scores(X, seen):
    r2 = np.random.default_rng(42); ridx = np.where(group == "real")[0]; r2.shuffle(ridx)
    kb = int(len(ridx)*0.6); bank, test_r = ridx[:kb], ridx[kb:]
    str_idx = []
    for g in seen:
        gi = np.where(group == g)[0]; r2.shuffle(gi); str_idx += list(gi[:int(len(gi)*0.6)])
    str_idx = np.array(str_idx); tr = np.concatenate([bank, str_idx]); ytr = np.concatenate([np.zeros(len(bank)), np.ones(len(str_idx))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(X[tr], ytr)
    return clf.predict_proba(X)[:, 1], test_r, bank

def eval_feat(Xs, seen, ens=False):
    if ens:
        scs, test_r = [], None
        for X in Xs:
            s, test_r, _ = probe_scores(X, seen); scs.append(s)
        cp = np.mean(scs, axis=0)
    else:
        cp, test_r, _ = probe_scores(Xs[0], seen)
    unseen = [g for g in gens if g not in seen]; aucs = []
    for g in unseen:
        gi = np.where(group == g)[0]; te = np.concatenate([test_r, gi]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        aucs.append(roc_auc_score(y, cp[te]))
    return float(np.mean(aucs))

def loo(Xs, ens=False): return round(float(np.mean([eval_feat(Xs, [g for g in gens if g != h], ens) for h in gens])), 4)

variants = {
  "center336": [CENTER], "5crop-pool": [POOL], "residual": [RES],
  "center+pool ens": [CENTER, POOL], "center+residual ens": [CENTER, RES], "all3 ens": [CENTER, POOL, RES]}
out = {"baseline": {"3seen": 0.917, "loo": 0.961}, "variants": {}}
for name, Xs in variants.items():
    m3 = round(eval_feat(Xs, SEEN3, ens=len(Xs) > 1), 4); ml = loo(Xs, ens=len(Xs) > 1)
    out["variants"][name] = {"3seen": m3, "loo": ml}
    print(f"  {name:22s} 3seen={m3} LOO={ml}  (base 0.917/0.961)", flush=True)
(_T.parent / "results_multiview.json").write_text(json.dumps(out, indent=2))
print("saved -> bench/results_multiview.json", flush=True)
