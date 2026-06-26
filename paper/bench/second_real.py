"""
Second real-image source (de-confound the one-class model, limitation L1).

Fit detectors on RAISE reals (+ seen diffusion fakes), then measure their
false-positive rate on a DIFFERENT real source (ImageNet/imagenette photos):
how often is a real photo from a new distribution wrongly called fake?
This quantifies each detector's sensitivity to the real distribution.

Run: python bench/second_real.py  -> bench/results_secondreal.json
"""
import os, io, json, pathlib
import numpy as np
from PIL import Image
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

_T = pathlib.Path(__file__).resolve()
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(42)

# synthbuster CLIP features + split
clip = np.load(_T.parent / "clip_features.npz", allow_pickle=True)
group = np.array([str(g) for g in clip["groups"]]); CLIP = clip["X"].astype(np.float64)
gens = sorted([g for g in set(group) if g.startswith("fake__")])
SEEN = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]
ridx = np.where(group == "real")[0]; rng.shuffle(ridx); kb = int(len(ridx)*0.6)
bank_r, test_r = ridx[:kb], ridx[kb:]
seen_tr = np.concatenate([np.where(group == s)[0][:120] for s in SEEN])
tr = np.concatenate([bank_r, seen_tr]); ytr = np.concatenate([np.zeros(len(bank_r)), np.ones(len(seen_tr))])

# extract CLIP for a second real source (imagenette)
import open_clip
model, _, pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai"); model = model.to(dev).eval()
# second real source = JamieWithofs real faces on disk (different content + source than RAISE)
SR_DIR = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "jamiewithofs_deepfake_and_real_images" / "test" / "real"
sr_files = sorted(SR_DIR.glob("*.png"))[:400]
print(f"second-source real photos (JamieWithofs faces): {len(sr_files)}", flush=True)
feats, batch = [], []
for f in sr_files:
    batch.append(pre(Image.open(f).convert("RGB")))
    if len(batch) == 64:
        with torch.no_grad():
            e = model.encode_image(torch.stack(batch).to(dev)); e = e / e.norm(dim=-1, keepdim=True)
        feats.append(e.cpu().numpy()); batch = []
if batch:
    with torch.no_grad():
        e = model.encode_image(torch.stack(batch).to(dev)); e = e / e.norm(dim=-1, keepdim=True)
    feats.append(e.cpu().numpy())
SR = np.concatenate(feats).astype(np.float64)
print(f"second-source reals: {SR.shape}", flush=True)

# CLIP-probe
disc = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(CLIP[tr], ytr)
# one-class
lw = LedoitWolf().fit(CLIP[bank_r]); mean = CLIP[bank_r].mean(0); prec = lw.precision_.astype(np.float64)
def maha(X): d = X - mean; return np.einsum("ij,jk,ik->i", d, prec, d)
thr_oc = np.percentile(maha(CLIP[bank_r]), 95)   # 95th pct of training reals = 5% FPR by design

res = {
  "clip_probe": {
    "fpr_held_out_RAISE_reals": round(float((disc.predict_proba(CLIP[test_r])[:, 1] > 0.5).mean()), 4),
    "fpr_second_source_ImageNet": round(float((disc.predict_proba(SR)[:, 1] > 0.5).mean()), 4)},
  "one_class": {
    "fpr_held_out_RAISE_reals": round(float((maha(CLIP[test_r]) > thr_oc).mean()), 4),
    "fpr_second_source_ImageNet": round(float((maha(SR) > thr_oc).mean()), 4)},
  "n_second_source": int(len(SR))}
print(json.dumps(res, indent=2))
(_T.parent / "results_secondreal.json").write_text(json.dumps(res, indent=2))
print("saved -> bench/results_secondreal.json")
