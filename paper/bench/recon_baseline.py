"""
Reconstruction-based detector (AEROBLADE/DIRE-style), 6th detector family.

Uses a frozen Stable-Diffusion VAE (AutoencoderKL): encode->decode each image and
measure reconstruction error. Latent-diffusion images pass through such a VAE with
LOWER error than real photos, so (negative) reconstruction error is a training-free
fake score. Evaluated on the same shared split; reports per-generator AUC + CI.

Run: python bench/recon_baseline.py   ->  bench/results_recon.json
"""
import os, sys, json, pathlib, time
import numpy as np
from PIL import Image
import torch
from sklearn.metrics import roc_auc_score

_T = pathlib.Path(__file__).resolve()
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(42)

from diffusers import AutoencoderKL
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(dev).eval()
for p in vae.parameters(): p.requires_grad_(False)

buckets = ["real"] + sorted([d.name for d in DATA.glob("fake__*")])
files, group = [], []
for b in buckets:
    for f in sorted((DATA/b).glob("*.png")):
        files.append(str(f)); group.append(b)
group = np.array(group)

def load(p, size=256):
    im = Image.open(p).convert("RGB").resize((size, size), Image.LANCZOS)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32)/127.5 - 1.0).permute(2, 0, 1)
    return x

err = np.zeros(len(files))
t0 = time.perf_counter()
with torch.no_grad():
    batch, idx = [], []
    def flush(batch, idx):
        x = torch.stack(batch).to(dev)
        lat = vae.encode(x).latent_dist.mean
        rec = vae.decode(lat).sample
        e = (x - rec).abs().mean(dim=[1, 2, 3]).cpu().numpy()
        err[idx] = e
    for i, p in enumerate(files):
        batch.append(load(p)); idx.append(i)
        if len(batch) == 16:
            flush(batch, idx); batch, idx = [], []
            if (i+1) % 320 == 0: print(f"  {i+1}/{len(files)} ({time.perf_counter()-t0:.0f}s)", flush=True)
    if batch: flush(batch, idx)

# lower recon error -> more likely (latent-diffusion) fake; score_fake = -err
score = -err
np.savez(_T.parent / "recon_scores.npz", err=err, groups=group)
ridx = np.where(group == "real")[0]; rng.shuffle(ridx); test_r = ridx[int(len(ridx)*0.6):]
gens = sorted([g for g in set(group) if g.startswith("fake__")])
SEEN = {"fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"}
unseen = [g for g in gens if g not in SEEN]

def auc_ci(s, y):
    a = roc_auc_score(y, s); idx = np.arange(len(y))
    boot = [roc_auc_score(y[i], s[i]) for i in (rng.choice(idx, len(idx), replace=True) for _ in range(500)) if len(set(y[i])) > 1]
    return round(float(a), 4), [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]

per = {}
for g in gens:
    gi = np.where(group == g)[0]; te = np.concatenate([test_r, gi]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
    per[g.replace("fake__", "")] = auc_ci(score[te], y)
unseen_means = [per[g.replace("fake__", "")][0] for g in unseen]
out = {"method": "VAE-reconstruction (AEROBLADE/DIRE-style, sd-vae-ft-mse, training-free)",
       "mean_unseen": round(float(np.mean(unseen_means)), 4),
       "worst": round(float(min(unseen_means)), 4),
       "per_generator": per}
(_T.parent / "results_recon.json").write_text(json.dumps(out, indent=2))
print(f"\nVAE-recon mean unseen AUC = {out['mean_unseen']}  worst={out['worst']}", flush=True)
for g, a in sorted(per.items(), key=lambda x: x[1][0]): print(f"  {g:22s} {a[0]}")
print("saved -> bench/results_recon.json", flush=True)
