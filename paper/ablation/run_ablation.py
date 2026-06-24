"""
DCD v2.0 Ablation Study
=======================
5 configurations tested on the SAME test set (seed=42, 1000 images):

1. FULL_DCD       — full MultiScaleDCD, all 8 upgrades
2. NO_PHYSICS     — PhysicsCompressor replaced with random noise (GC alone)
3. NO_GENERATOR   — GeneratorCompressor replaced with random noise (PC alone)
4. SINGLE_SCALE   — MultiScaleDCD at full resolution only (no 112, 56 scales)
5. NO_OOD_GATE    — UP-6 Mahalanobis gate removed (GC always active)

Results written to: paper/ablation/results.json
"""

import sys
import os
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup — add src/ to sys.path so we can import from algorithm.py etc.
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR    = os.path.join(SCRIPT_DIR, "..", "src")
sys.path.insert(0, SRC_DIR)

from algorithm import (
    MultiScaleDCD,
    DCDDetector,
    PhysicsCompressor,
    GeneratorCompressor,
    DualBranchDriftMonitor,
    PercentileRankNormalizer,
    _estimate_jpeg_quality,
)
from data_gen import generate_train_val_test
from utils import compute_auc, bootstrap_ci

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
torch.manual_seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# Build the canonical test set  (seed=42 → test split uses seed=44)
# ---------------------------------------------------------------------------
print("=" * 65)
print("DCD v2.0 — Ablation Study")
print("=" * 65)

print("\n[1] Generating test set (seed=42, n=1000) ...")
t0 = time.time()
splits = generate_train_val_test(seed=42)
test   = splits["test"]
images_all = test["images"]   # (1000, 1, 224, 224)  — grayscale single-channel
labels_all = test["labels"]   # 1=REAL, 0=FAKE
print(f"    Done in {time.time()-t0:.1f}s  |  "
      f"real={int((labels_all==1).sum())}  fake={int((labels_all==0).sum())}")

# The data_gen produces 1-channel images; models expect 3-channel.
# Replicate the channel dim: (N,1,H,W) → (N,3,H,W)
images_3ch = images_all.expand(-1, 3, -1, -1).float()   # (1000, 3, 224, 224)
labels_np  = labels_all.numpy()


# ---------------------------------------------------------------------------
# Helper: run a scoring function over the whole test set and return scores
# ---------------------------------------------------------------------------
def run_scorer(name, score_fn, images, labels):
    """
    score_fn(img_batch: Tensor(1,3,H,W)) -> float   (higher = more REAL)

    Runs image-by-image (batch size 1) for maximum compatibility with all
    ablation variants.  Returns np.ndarray of scores.
    """
    scores = []
    n = len(images)
    print(f"  Scoring {n} images for {name} ...", end="", flush=True)
    t0 = time.time()
    with torch.no_grad():
        for i in range(n):
            img = images[i:i+1]            # (1, 3, 224, 224)
            s   = score_fn(img)
            scores.append(float(s))
            if (i + 1) % 200 == 0:
                print(f" {i+1}", end="", flush=True)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s")
    return np.array(scores, dtype=np.float64)


# ---------------------------------------------------------------------------
# Helper: compute AUC + 95% bootstrap CI
# ---------------------------------------------------------------------------
def evaluate(name, scores, labels):
    auc  = compute_auc(scores, labels)
    ci   = bootstrap_ci(scores, labels, n_bootstrap=1000, seed=42)
    print(f"  {name:20s}  AUC={auc:.4f}  CI=[{ci['auc_lower']:.4f}, {ci['auc_upper']:.4f}]")
    return auc, ci["auc_lower"], ci["auc_upper"]


# ===========================================================================
# CONFIG 1: FULL_DCD
# ===========================================================================
print("\n[2] CONFIG 1 — FULL_DCD (all 8 upgrades, MultiScaleDCD)")

full_model = MultiScaleDCD().eval()

def score_full(img):
    res = full_model(img)
    # DCD: REAL has low final_score (closer to 0), FAKE high (closer to 1)
    # For AUC we need higher score = more REAL → invert
    return 1.0 - res["final_score"]

scores_full = run_scorer("FULL_DCD", score_full, images_3ch, labels_np)
auc_full, ci_lower_full, ci_upper_full = evaluate("FULL_DCD", scores_full, labels_np)


# ===========================================================================
# CONFIG 2: NO_PHYSICS — replace PhysicsCompressor with random noise output
#            Tests GeneratorCompressor alone.
# ===========================================================================
print("\n[3] CONFIG 2 — NO_PHYSICS (PC → random noise, GC alone)")

class _RandomPhysicsCompressor(nn.Module):
    """Drops all physics processing; returns fixed random noise as physics_loss."""
    def __init__(self, seed=42):
        super().__init__()
        self._rng = torch.Generator()
        self._rng.manual_seed(seed)

    def forward(self, image, jpeg_quality_bucket="Q60_plus"):
        # Random scalar in ~same range as real physics_loss (L1 loss ≈ 0.3–0.7)
        noise_val = 0.3 + 0.4 * torch.rand(1, generator=self._rng).item()
        physics_loss = torch.tensor(noise_val)
        physics_features = {
            "depth_map": None,
            "normals": None,
            "light_map": None,
            "gate_entropy": 0.0,
            "consistency_score": None,
            "noise_color_ratio": None,
            "shading_consistency": None,
            "jpeg_quality_bucket": jpeg_quality_bucket,
        }
        return physics_loss, physics_features


nophys_model = MultiScaleDCD().eval()
# Patch every DCDDetector's physics_compressor
nophys_model.detector.physics_compressor = _RandomPhysicsCompressor(seed=42)

def score_nophys(img):
    res = nophys_model(img)
    return 1.0 - res["final_score"]

scores_nophys = run_scorer("NO_PHYSICS", score_nophys, images_3ch, labels_np)
auc_nophys, ci_lower_nophys, ci_upper_nophys = evaluate("NO_PHYSICS", scores_nophys, labels_np)


# ===========================================================================
# CONFIG 3: NO_GENERATOR — replace GeneratorCompressor with random noise
#            Tests PhysicsCompressor alone.
# ===========================================================================
print("\n[4] CONFIG 3 — NO_GENERATOR (GC → random noise, PC alone)")

class _RandomGeneratorCompressor(nn.Module):
    """Drops all VAE processing; returns fixed random noise as generator_loss."""
    def __init__(self, seed=123):
        super().__init__()
        self._rng = torch.Generator()
        self._rng.manual_seed(seed)
        # Keep latent_dim so callers can read it
        self.LATENT_DIM = 128
        # Keep the Mahalanobis threshold attribute (used elsewhere)
        self.mahal_threshold = 50.0
        self.w_kl = 0.1

    def forward(self, image, gc_ood_override=False):
        noise_val = 0.3 + 0.4 * torch.rand(1, generator=self._rng).item()
        generator_loss = torch.tensor(noise_val)
        latent = torch.zeros(image.shape[0], self.LATENT_DIM)
        gc_ood = False
        mahal_dist = 0.0
        gc_info = {
            "recon_loss": noise_val,
            "kl_loss": 0.0,
            "kl_contribution": 0.0,
            "mahal_dist": mahal_dist,
            "gc_ood": gc_ood,
        }
        return generator_loss, latent, gc_ood, mahal_dist, gc_info


nogen_model = MultiScaleDCD().eval()
nogen_model.detector.generator_compressor = _RandomGeneratorCompressor(seed=123)

def score_nogen(img):
    res = nogen_model(img)
    return 1.0 - res["final_score"]

scores_nogen = run_scorer("NO_GENERATOR", score_nogen, images_3ch, labels_np)
auc_nogen, ci_lower_nogen, ci_upper_nogen = evaluate("NO_GENERATOR", scores_nogen, labels_np)


# ===========================================================================
# CONFIG 4: SINGLE_SCALE — MultiScaleDCD with only full resolution (224x224)
#            Remove 112 and 56 sub-scales; keep 5 crops at full scale.
# ===========================================================================
print("\n[5] CONFIG 4 — SINGLE_SCALE (full res only, no 112/56 scales)")

class SingleScaleDCD(nn.Module):
    """MultiScaleDCD variant: only the 224x224 scale, no 112/56."""

    NUM_CROP_SCORES = 5

    def __init__(self):
        super().__init__()
        self.detector = DCDDetector()
        # Feature vector: 1 scale score + 5 crop scores + 4 extra = 10
        n_features = 1 + self.NUM_CROP_SCORES + 4
        self.agg_weights = nn.Parameter(torch.ones(n_features) / n_features)
        self.agg_bias    = nn.Parameter(torch.zeros(1))
        self._drift_monitor = DualBranchDriftMonitor()

    @staticmethod
    def _make_crops(image):
        B, C, H, W = image.shape
        h2, w2 = H // 2, W // 2
        crops = [
            image[:, :, :h2, :w2],
            image[:, :, :h2, w2:],
            image[:, :, h2:, :w2],
            image[:, :, h2:, w2:],
            image[:, :, H//4: 3*H//4, W//4: 3*W//4],
        ]
        return [F.interpolate(c, size=(H, W), mode="bilinear", align_corners=False)
                for c in crops]

    def forward(self, image):
        canonical = F.interpolate(image, size=(224, 224), mode="bilinear",
                                  align_corners=False)
        # Single scale only
        with torch.no_grad():
            full_res = self.detector(canonical)
        scale_dcd_scores = [full_res["dcd_score"]]

        # 5 crops
        crops = self._make_crops(canonical)
        crop_results    = []
        crop_dcd_scores = []
        for crop in crops:
            with torch.no_grad():
                res = self.detector(crop)
            crop_results.append(res)
            crop_dcd_scores.append(res["dcd_score"])

        consistency_score   = full_res.get("consistency_score") or 0.0
        noise_color_ratio   = full_res.get("noise_color_ratio") or 1.0
        shading_consistency = full_res.get("shading_consistency") or 0.5
        gate_entropy        = full_res.get("gate_entropy") or 0.0

        feat = torch.tensor(
            scale_dcd_scores + crop_dcd_scores +
            [consistency_score, noise_color_ratio, shading_consistency, gate_entropy],
            dtype=torch.float32,
        )
        weights    = F.softmax(self.agg_weights, dim=0)
        final_raw  = (weights * feat).sum() + self.agg_bias.squeeze()
        final_score = torch.sigmoid(final_raw).item()

        if gate_entropy > self.detector.t_entropy:
            final_verdict = "FAKE"
        else:
            final_verdict = "FAKE" if final_score > 0.5 else "REAL"

        all_physics = [full_res["physics_loss"]] + [r["physics_loss"] for r in crop_results]
        all_gen     = [full_res["generator_loss"]] + [r["generator_loss"] for r in crop_results]
        self._drift_monitor.update(float(np.mean(all_physics)), float(np.mean(all_gen)))

        return {
            "final_score":   final_score,
            "final_verdict": final_verdict,
            "scale_scores":  scale_dcd_scores,
            "crop_scores":   crop_dcd_scores,
            "gate_entropy":  gate_entropy,
            "gc_ood":        full_res["gc_ood"],
        }


single_model = SingleScaleDCD().eval()

def score_single(img):
    res = single_model(img)
    return 1.0 - res["final_score"]

scores_single = run_scorer("SINGLE_SCALE", score_single, images_3ch, labels_np)
auc_single, ci_lower_single, ci_upper_single = evaluate("SINGLE_SCALE", scores_single, labels_np)


# ===========================================================================
# CONFIG 5: NO_OOD_GATE — remove UP-6 Mahalanobis gate (GC always active)
#            GC computes full ELBO even for OOD/novel inputs.
# ===========================================================================
print("\n[6] CONFIG 5 — NO_OOD_GATE (Mahalanobis gate disabled, GC always active)")

class _NoOODGeneratorCompressor(GeneratorCompressor):
    """
    Identical to GeneratorCompressor but gc_ood is ALWAYS False,
    so UP-2 KL contribution is never suppressed and GC always runs fully.
    """
    def forward(self, image, gc_ood_override=False):
        gen_loss, latent, _gc_ood_ignored, mahal_dist, gc_info = super().forward(
            image, gc_ood_override=gc_ood_override
        )
        # Force gc_ood=False regardless of Mahalanobis distance
        gc_info["gc_ood"] = False
        return gen_loss, latent, False, mahal_dist, gc_info


nood_model = MultiScaleDCD().eval()
nood_model.detector.generator_compressor = _NoOODGeneratorCompressor()

def score_nood(img):
    res = nood_model(img)
    return 1.0 - res["final_score"]

scores_nood = run_scorer("NO_OOD_GATE", score_nood, images_3ch, labels_np)
auc_nood, ci_lower_nood, ci_upper_nood = evaluate("NO_OOD_GATE", scores_nood, labels_np)


# ===========================================================================
# Assemble results dict
# ===========================================================================
print("\n[7] Computing deltas vs FULL_DCD ...")

results = {
    "FULL_DCD": {
        "auc":       round(auc_full, 6),
        "ci_lower":  round(ci_lower_full, 6),
        "ci_upper":  round(ci_upper_full, 6),
    },
    "NO_PHYSICS": {
        "auc":            round(auc_nophys, 6),
        "ci_lower":       round(ci_lower_nophys, 6),
        "ci_upper":       round(ci_upper_nophys, 6),
        "delta_vs_full":  round(auc_nophys - auc_full, 6),
    },
    "NO_GENERATOR": {
        "auc":            round(auc_nogen, 6),
        "ci_lower":       round(ci_lower_nogen, 6),
        "ci_upper":       round(ci_upper_nogen, 6),
        "delta_vs_full":  round(auc_nogen - auc_full, 6),
    },
    "SINGLE_SCALE": {
        "auc":            round(auc_single, 6),
        "ci_lower":       round(ci_lower_single, 6),
        "ci_upper":       round(ci_upper_single, 6),
        "delta_vs_full":  round(auc_single - auc_full, 6),
    },
    "NO_OOD_GATE": {
        "auc":            round(auc_nood, 6),
        "ci_lower":       round(ci_lower_nood, 6),
        "ci_upper":       round(ci_upper_nood, 6),
        "delta_vs_full":  round(auc_nood - auc_full, 6),
    },
}

out_path = os.path.join(SCRIPT_DIR, "results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n    Results written → {out_path}")

# ===========================================================================
# Final summary table
# ===========================================================================
print("\n" + "=" * 65)
print("ABLATION RESULTS SUMMARY")
print("=" * 65)
print(f"{'Config':<20}  {'AUC':>6}  {'CI_lo':>6}  {'CI_hi':>6}  {'ΔAUC':>8}")
print("-" * 65)

def fmt(name, auc, lo, hi, delta=None):
    d = f"{delta:+.4f}" if delta is not None else "  base "
    print(f"{name:<20}  {auc:.4f}  {lo:.4f}  {hi:.4f}  {d:>8}")

fmt("FULL_DCD",     auc_full,   ci_lower_full,   ci_upper_full)
fmt("NO_PHYSICS",   auc_nophys, ci_lower_nophys, ci_upper_nophys, auc_nophys - auc_full)
fmt("NO_GENERATOR", auc_nogen,  ci_lower_nogen,  ci_upper_nogen,  auc_nogen  - auc_full)
fmt("SINGLE_SCALE", auc_single, ci_lower_single, ci_upper_single, auc_single - auc_full)
fmt("NO_OOD_GATE",  auc_nood,   ci_lower_nood,   ci_upper_nood,   auc_nood   - auc_full)
print("=" * 65)
print("DONE.")
