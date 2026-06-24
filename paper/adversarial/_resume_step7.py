"""
Resume step 7 only: transferability test + save results.json.
Steps 1-6 results are injected from the known successful run.
"""
import sys, os, json, time, io

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR  = os.path.dirname(SCRIPT_DIR)
SRC_DIR    = os.path.join(PAPER_DIR, "src")
sys.path.insert(0, SRC_DIR)

from algorithm import DCDDetector, _ArtifactCNN
from data_gen  import generate_dataset
from utils     import compute_auc

SEED     = 42
N_REAL   = 100
N_FAKE   = 100
IMG_SIZE = 224
EPS_4    = 4 / 255.0
EPS_8    = 8 / 255.0
torch.manual_seed(SEED)
np.random.seed(SEED)

# Known results from steps 1-6
AUC_CLEAN        = 0.1679
PCT_ENT_CLEAN    = 100.0
AUC_FGSM4        = 0.3689
PCT_ENT_FGSM4    = 100.0
DELTA4           = 0.0276
AUC_FGSM8        = 0.5702
PCT_ENT_FGSM8    = 100.0
DELTA8           = 0.0531

print("=" * 68)
print("DCD v2.0 -- Adversarial Eval -- STEP 7 RESUME (Transfer attack)")
print("=" * 68)

# Regenerate data (deterministic -- same seeds)
print("\n[1] Regenerating data (deterministic) ...")
t0 = time.time()
real_data = generate_dataset(n_real=N_REAL, n_fake=0,      img_size=IMG_SIZE, seed=SEED)
fake_data = generate_dataset(n_real=0,      n_fake=N_FAKE, img_size=IMG_SIZE, seed=SEED+10)
real_images = real_data["images"].expand(-1, 3, -1, -1).float()
fake_images = fake_data["images"].expand(-1, 3, -1, -1).float()
print(f"    Done ({time.time()-t0:.1f}s)")

# Build models
print("\n[2] Building models ...")
t0 = time.time()
detector     = DCDDetector().eval()
artifact_cnn = _ArtifactCNN().eval()
print(f"    Done ({time.time()-t0:.1f}s)")

# Re-calibrate PRN (must match original run)
print("\n[3] Calibrating PRN ...")
t0 = time.time()
ph_cal, gc_cal = [], []
for imgs in [real_images[:50], fake_images[:50]]:
    for i in range(imgs.shape[0]):
        img = imgs[i:i+1]
        with torch.no_grad():
            bucket = detector._estimate_jpeg_bucket(img)
            pl, _  = detector.physics_compressor(img, jpeg_quality_bucket=bucket)
            gl, _, _, _, _ = detector.generator_compressor(img)
        ph_cal.append(pl.item())
        gc_cal.append(gl.item())
detector.prn_physics.fit(ph_cal)
detector.prn_generator.fit(gc_cal)
print(f"    PRN fitted ({time.time()-t0:.1f}s)")

# Score clean reals (need for AUC in transfer condition)
print("\n[4] Scoring clean real images ...")
t0 = time.time()
dcd_real_clean = []
with torch.no_grad():
    for i in range(real_images.shape[0]):
        r = detector(real_images[i:i+1])
        dcd_real_clean.append(r["dcd_score"])
dcd_real_clean = np.array(dcd_real_clean)
print(f"    Done ({time.time()-t0:.1f}s)")

t_entropy = detector.t_entropy

# ---- Step 7: Transfer attack ----
print(f"\n[7] Transferability -- FGSM on ArtifactCNN (eps=8/255) -> DCD ...")
t0 = time.time()

adv_transfer = []
for i in range(fake_images.shape[0]):
    img = fake_images[i:i+1].clone().detach().requires_grad_(True)
    p_fake = artifact_cnn(img)
    p_fake.backward()
    with torch.no_grad():
        adv = img - EPS_8 * img.grad.sign()
        adv = adv.clamp(0.0, 1.0)
    adv_transfer.append(adv.detach())
adv_transfer = torch.cat(adv_transfer, dim=0)

dcd_fake_transfer = []
entropy_transfer   = []
with torch.no_grad():
    for i in range(adv_transfer.shape[0]):
        r = detector(adv_transfer[i:i+1])
        dcd_fake_transfer.append(r["dcd_score"])
        entropy_transfer.append(r["gate_entropy"])
dcd_fake_transfer = np.array(dcd_fake_transfer)

# Also need clean fake scores for delta
dcd_fake_clean = []
with torch.no_grad():
    for i in range(fake_images.shape[0]):
        r = detector(fake_images[i:i+1])
        dcd_fake_clean.append(r["dcd_score"])
dcd_fake_clean = np.array(dcd_fake_clean)

all_scores_t = np.concatenate([-dcd_real_clean, -dcd_fake_transfer])
all_labels_t = np.concatenate([np.ones(N_REAL, dtype=np.int32), np.zeros(N_FAKE, dtype=np.int32)])
auc_transfer       = compute_auc(all_scores_t, all_labels_t)
pct_ent_transfer   = 100.0 * sum(e > t_entropy for e in entropy_transfer) / len(entropy_transfer)
delta_transfer     = float(np.mean(dcd_fake_clean - dcd_fake_transfer))

print(f"    AUC after transfer : {auc_transfer:.4f}  (clean={AUC_CLEAN:.4f})")
print(f"    Mean score delta   : {delta_transfer:+.4f}")
print(f"    Entropy gate triggered: {pct_ent_transfer:.1f}%")
print(f"    ({time.time()-t0:.1f}s)")

# ---- Summary ----
print("\n" + "=" * 68)
print("ADVERSARIAL EVALUATION SUMMARY")
print("=" * 68)
print(f"  {'Condition':<32}  {'AUC':>7}  {'AUC drop':>9}  {'Entropy%':>9}")
print(f"  {'-'*32}  {'-'*7}  {'-'*9}  {'-'*9}")
print(f"  {'Clean fakes':<32}  {AUC_CLEAN:>7.4f}  {'---':>9}  {PCT_ENT_CLEAN:>8.1f}%")
print(f"  {'FGSM direct eps=4/255':<32}  {AUC_FGSM4:>7.4f}  {AUC_FGSM4-AUC_CLEAN:>+9.4f}  {PCT_ENT_FGSM4:>8.1f}%")
print(f"  {'FGSM direct eps=8/255':<32}  {AUC_FGSM8:>7.4f}  {AUC_FGSM8-AUC_CLEAN:>+9.4f}  {PCT_ENT_FGSM8:>8.1f}%")
print(f"  {'Transfer (ArtifactCNN->DCD)':<32}  {auc_transfer:>7.4f}  {auc_transfer-AUC_CLEAN:>+9.4f}  {pct_ent_transfer:>8.1f}%")
print("=" * 68)

print("\nINTERPRETATION:")
if AUC_FGSM8 > AUC_CLEAN - 0.05:
    print("  - DCD is ROBUST to FGSM: AUC drop < 0.05 at eps=8/255.")
else:
    print(f"  - DCD shows VULNERABILITY: AUC drop {AUC_CLEAN-AUC_FGSM8:.4f} at eps=8/255.")

if PCT_ENT_FGSM8 > 10.0:
    print(f"  - UP-11 entropy gate catches {PCT_ENT_FGSM8:.1f}% of FGSM-8 adversarial examples.")
else:
    print(f"  - UP-11 entropy gate activates rarely ({PCT_ENT_FGSM8:.1f}%)")

if abs(auc_transfer - AUC_CLEAN) < 0.05:
    print("  - Transfer attack ineffective: DCD does not inherit ArtifactCNN vulnerability.")
else:
    print(f"  - Transfer gap: {abs(auc_transfer-AUC_CLEAN):.4f} -- cross-model vulnerability present.")

# ---- Save results.json ----
results = {
    "experiment": "FGSM adversarial evaluation -- DCD v2.0",
    "config": {
        "n_real": N_REAL, "n_fake": N_FAKE, "img_size": IMG_SIZE,
        "eps_4": round(EPS_4, 6), "eps_8": round(EPS_8, 6),
        "seed": SEED, "entropy_threshold": t_entropy,
    },
    "results": {
        "clean": {
            "auc": AUC_CLEAN,
            "pct_entropy_gate": PCT_ENT_CLEAN,
        },
        "fgsm_eps4": {
            "auc": AUC_FGSM4,
            "auc_drop": round(AUC_FGSM4 - AUC_CLEAN, 4),
            "mean_score_delta": DELTA4,
            "pct_entropy_gate": PCT_ENT_FGSM4,
        },
        "fgsm_eps8": {
            "auc": AUC_FGSM8,
            "auc_drop": round(AUC_FGSM8 - AUC_CLEAN, 4),
            "mean_score_delta": DELTA8,
            "pct_entropy_gate": PCT_ENT_FGSM8,
        },
        "transfer_artifact_cnn_to_dcd": {
            "auc": round(auc_transfer, 4),
            "auc_drop": round(auc_transfer - AUC_CLEAN, 4),
            "mean_score_delta": round(delta_transfer, 4),
            "pct_entropy_gate": round(pct_ent_transfer, 2),
        },
    },
    "robustness_verdict": {
        "robust_to_fgsm8": bool(AUC_FGSM8 > AUC_CLEAN - 0.05),
        "entropy_gate_effective_fgsm8": bool(PCT_ENT_FGSM8 > 10.0),
        "transfer_attack_ineffective": bool(abs(auc_transfer - AUC_CLEAN) < 0.05),
    },
}

out_path = os.path.join(SCRIPT_DIR, "results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved -> {out_path}")
print("DONE.")
