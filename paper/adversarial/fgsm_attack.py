"""
Adversarial evaluation of DCD v2.0 — FGSM attack suite.

Tests:
  1. Direct FGSM on DCD (eps=4/255 and eps=8/255)
     Goal: push DCD score toward REAL (adversary maximises p_real = minimises p_fake)
     Attacks FULL pipeline including PhysicsCompressor path.

  2. Transferability: FGSM on ArtifactCNN baseline → apply perturbation to DCD
     Tests whether DCD inherits vulnerability from a standard CNN detector.

  3. Gate entropy check (UP-11): measures how often the adversarial suppression of
     one signal raises the entropy alarm — the novel DCD defence.

Metrics per condition:
  - AUC on clean fakes (real images as class 1, clean fakes as class 0)
  - AUC on FGSM fakes eps=4/255
  - AUC on FGSM fakes eps=8/255
  - AUC on transfer-attack fakes
  - % of adversarial examples triggering entropy gate

Output: terminal + results.json saved alongside this script.
"""

import sys
import os
import json
import time

# Force UTF-8 stdout on Windows (avoids cp1252 UnicodeEncodeError)
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup: allow imports from src/
# ---------------------------------------------------------------------------
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR   = os.path.dirname(SCRIPT_DIR)
SRC_DIR     = os.path.join(PAPER_DIR, "src")
sys.path.insert(0, SRC_DIR)

from algorithm import (
    DCDDetector,
    MultiScaleDCD,
    _ArtifactCNN,
    PhysicsCompressor,
    GeneratorCompressor,
)
from data_gen import generate_dataset
from utils import compute_auc

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N_REAL  = 100   # real images used as the "clean real" reference class
N_FAKE  = 100   # fake images attacked
IMG_SIZE = 224
EPS_4   = 4  / 255.0
EPS_8   = 8  / 255.0

DEVICE = "cpu"


# ===========================================================================
# Helper: DCD scalar score from a SINGLE image tensor (grad-capable)
# ===========================================================================

def dcd_score_differentiable(detector: DCDDetector, image: torch.Tensor) -> torch.Tensor:
    """
    Returns a SCALAR tensor proportional to DCD's p_fake signal,
    computed with full gradients enabled through both compressor paths.

    We define the attackable loss as:
        loss = norm_physics - norm_generator
    (positive = FAKE verdict; adversary wants this NEGATIVE = REAL verdict)

    We bypass PRN normalization (which is not differentiable) and instead
    use the raw physics_loss and generator_loss which ARE differentiable.
    The sign convention matches the DCD score: high physics + low generator = FAKE.

    To fool DCD into calling FAKE→REAL we minimise this quantity, i.e.:
        grad direction = -sign( d(physics_loss - gen_loss) / d(image) )
    FGSM update: x_adv = x + eps * (-sign(grad)) = x - eps * sign(grad)
    """
    # --- Physics path ---
    jpeg_bucket = detector._estimate_jpeg_bucket(image)
    physics_loss, physics_features = detector.physics_compressor(
        image, jpeg_quality_bucket=jpeg_bucket
    )

    # --- Generator path ---
    generator_loss, _, gc_ood, _, _ = detector.generator_compressor(image)

    # Combine: higher = more FAKE. Adversary wants to MINIMISE this.
    # Both losses are scalar tensors with grad_fn.
    score = physics_loss - generator_loss
    return score, physics_features.get("gate_entropy", 0.0)


# ===========================================================================
# FGSM: attack a batch of fake images to fool DCD
# ===========================================================================

def fgsm_attack_dcd(
    detector: DCDDetector,
    fake_images: torch.Tensor,
    eps: float,
) -> tuple:
    """
    Apply FGSM to each fake image to minimise DCD_score (push toward REAL).

    Returns:
        adv_images   : (N, C, H, W) adversarial images, clamped to [0,1]
        gate_entropies: list of gate_entropy values AFTER attack
    """
    detector.eval()
    adv_list       = []
    gate_entropies = []

    for i in range(fake_images.shape[0]):
        img = fake_images[i:i+1].clone().detach().requires_grad_(True)

        # Forward with grad
        score, _ = dcd_score_differentiable(detector, img)

        # Minimise score → push to REAL: loss = score, we want score ↓
        # So gradient step: x_adv = x - eps * sign(d_score/d_x)
        score.backward()

        with torch.no_grad():
            grad_sign = img.grad.sign()
            adv_img   = img - eps * grad_sign          # adversarial direction
            adv_img   = adv_img.clamp(0.0, 1.0)

        # Measure gate entropy on the adversarial image (no grad needed)
        with torch.no_grad():
            _, adv_feats = dcd_score_differentiable(
                detector, adv_img.requires_grad_(False)
            )
        gate_entropies.append(
            adv_feats if isinstance(adv_feats, float) else float(adv_feats)
        )
        adv_list.append(adv_img.detach())

    return torch.cat(adv_list, dim=0), gate_entropies


# ===========================================================================
# FGSM on ArtifactCNN baseline (for transferability test)
# ===========================================================================

def fgsm_attack_artifact_cnn(
    artifact_cnn: _ArtifactCNN,
    fake_images: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """
    Compute FGSM perturbations using ArtifactCNN's gradient.
    ArtifactCNN outputs p(fake); adversary minimises p(fake) = maximises p(real).
    grad direction: -sign( d p_fake / d x ) = subtract gradient to lower p_fake.

    Returns:
        adv_images : (N, C, H, W), clamped to [0,1]
    """
    artifact_cnn.eval()
    adv_list = []

    for i in range(fake_images.shape[0]):
        img = fake_images[i:i+1].clone().detach().requires_grad_(True)
        p_fake = artifact_cnn(img)          # scalar in [0,1]
        p_fake.backward()
        with torch.no_grad():
            grad_sign = img.grad.sign()
            adv_img   = img - eps * grad_sign   # lower p_fake
            adv_img   = adv_img.clamp(0.0, 1.0)
        adv_list.append(adv_img.detach())

    return torch.cat(adv_list, dim=0)


# ===========================================================================
# Score a batch with DCD (raw dcd_score for AUC; higher = more FAKE)
# Uses the PRN-normalized path via DCDDetector.forward() with no_grad.
# ===========================================================================

def score_batch_dcd(detector: DCDDetector, images: torch.Tensor) -> np.ndarray:
    """
    Returns array of raw dcd_score values (float).
    Higher dcd_score = detector thinks MORE FAKE.
    For AUC computation (REAL=1, FAKE=0) we use -dcd_score as our "score"
    so that higher value = more REAL = correct for REAL class.
    """
    scores = []
    detector.eval()
    with torch.no_grad():
        for i in range(images.shape[0]):
            result = detector(images[i:i+1])
            scores.append(result["dcd_score"])
    return np.array(scores, dtype=np.float64)


def get_gate_entropies(detector: DCDDetector, images: torch.Tensor) -> list:
    """Collect gate_entropy for each image."""
    entropies = []
    detector.eval()
    with torch.no_grad():
        for i in range(images.shape[0]):
            result = detector(images[i:i+1])
            entropies.append(result["gate_entropy"])
    return entropies


# ===========================================================================
# AUC helper: real=1, fake=0, score = -dcd_score (higher → more REAL)
# ===========================================================================

def compute_auc_for_condition(
    dcd_scores_real: np.ndarray,
    dcd_scores_fake: np.ndarray,
) -> float:
    """
    Combine real + fake dcd_scores and compute AUC for separating them.
    We use -dcd_score as the ranking signal: lower dcd = more REAL.
    REAL label = 1, FAKE label = 0.
    AUC = P(score_real > score_fake) in terms of -dcd_score.
    """
    all_scores = np.concatenate([-dcd_scores_real, -dcd_scores_fake])
    all_labels = np.concatenate([
        np.ones(len(dcd_scores_real),  dtype=np.int32),
        np.zeros(len(dcd_scores_fake), dtype=np.int32),
    ])
    return compute_auc(all_scores, all_labels)


# ===========================================================================
# Main evaluation
# ===========================================================================

def main():
    print("=" * 68)
    print("DCD v2.0  --  Adversarial Evaluation (FGSM)")
    print("=" * 68)

    # ------------------------------------------------------------------
    # 1. Generate data
    # ------------------------------------------------------------------
    print(f"\n[1] Generating data  (real={N_REAL}, fake={N_FAKE}, size={IMG_SIZE}) ...")
    t0 = time.time()

    real_data = generate_dataset(n_real=N_REAL, n_fake=0,     img_size=IMG_SIZE, seed=SEED)
    fake_data = generate_dataset(n_real=0,      n_fake=N_FAKE, img_size=IMG_SIZE, seed=SEED+10)

    # Images are (N,1,H,W) in [0,1] — expand to 3-channel for DCD
    real_images = real_data["images"].expand(-1, 3, -1, -1).float()
    fake_images = fake_data["images"].expand(-1, 3, -1, -1).float()

    print(f"    Real: {real_images.shape}  Fake: {fake_images.shape}  "
          f"({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 2. Build models
    # ------------------------------------------------------------------
    print("\n[2] Building models ...")
    t0 = time.time()

    detector     = DCDDetector().eval()
    artifact_cnn = _ArtifactCNN().eval()

    print(f"    DCDDetector + ArtifactCNN built  ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 3. Calibrate PRN normalizers on clean real images
    #    (gives the normalizers some spread to work with)
    # ------------------------------------------------------------------
    print("\n[3] Calibrating PRN normalizers on real images ...")
    t0 = time.time()

    physics_losses_cal = []
    gen_losses_cal     = []
    for i in range(min(50, N_REAL)):
        img = real_images[i:i+1]
        with torch.no_grad():
            bucket = detector._estimate_jpeg_bucket(img)
            pl, _  = detector.physics_compressor(img, jpeg_quality_bucket=bucket)
            gl, _, _, _, _ = detector.generator_compressor(img)
        physics_losses_cal.append(pl.item())
        gen_losses_cal.append(gl.item())

    # Also calibrate on fakes
    for i in range(min(50, N_FAKE)):
        img = fake_images[i:i+1]
        with torch.no_grad():
            bucket = detector._estimate_jpeg_bucket(img)
            pl, _  = detector.physics_compressor(img, jpeg_quality_bucket=bucket)
            gl, _, _, _, _ = detector.generator_compressor(img)
        physics_losses_cal.append(pl.item())
        gen_losses_cal.append(gl.item())

    detector.prn_physics.fit(physics_losses_cal)
    detector.prn_generator.fit(gen_losses_cal)
    print(f"    PRN fitted on {len(physics_losses_cal)} samples  ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 4. Baseline: score clean real and clean fake images
    # ------------------------------------------------------------------
    print("\n[4] Scoring CLEAN images ...")
    t0 = time.time()

    dcd_real_clean  = score_batch_dcd(detector, real_images)
    dcd_fake_clean  = score_batch_dcd(detector, fake_images)

    auc_clean = compute_auc_for_condition(dcd_real_clean, dcd_fake_clean)
    entropy_clean = get_gate_entropies(detector, fake_images)
    t_entropy = detector.t_entropy
    pct_entropy_clean = 100.0 * sum(e > t_entropy for e in entropy_clean) / len(entropy_clean)

    print(f"    AUC clean fakes    : {auc_clean:.4f}")
    print(f"    Entropy gate (clean fakes): {pct_entropy_clean:.1f}%  (threshold={t_entropy})")
    print(f"    ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 5. FGSM eps=4/255 on DCD
    # ------------------------------------------------------------------
    print(f"\n[5] FGSM on DCD -- eps=4/255 ({EPS_4:.5f}) ...")
    t0 = time.time()

    adv_fgsm4, gate_ent_fgsm4 = fgsm_attack_dcd(detector, fake_images, eps=EPS_4)
    dcd_fake_fgsm4 = score_batch_dcd(detector, adv_fgsm4)

    auc_fgsm4 = compute_auc_for_condition(dcd_real_clean, dcd_fake_fgsm4)
    pct_entropy_fgsm4 = 100.0 * sum(e > t_entropy for e in gate_ent_fgsm4) / len(gate_ent_fgsm4)

    # Score delta (how much the attack moved the DCD score)
    delta4 = float(np.mean(dcd_fake_clean - dcd_fake_fgsm4))

    print(f"    AUC after FGSM-4   : {auc_fgsm4:.4f}  (clean={auc_clean:.4f})")
    print(f"    Mean score delta   : {delta4:+.4f}  (negative = pushed toward REAL)")
    print(f"    Entropy gate triggered: {pct_entropy_fgsm4:.1f}%")
    print(f"    ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 6. FGSM eps=8/255 on DCD
    # ------------------------------------------------------------------
    print(f"\n[6] FGSM on DCD -- eps=8/255 ({EPS_8:.5f}) ...")
    t0 = time.time()

    adv_fgsm8, gate_ent_fgsm8 = fgsm_attack_dcd(detector, fake_images, eps=EPS_8)
    dcd_fake_fgsm8 = score_batch_dcd(detector, adv_fgsm8)

    auc_fgsm8 = compute_auc_for_condition(dcd_real_clean, dcd_fake_fgsm8)
    pct_entropy_fgsm8 = 100.0 * sum(e > t_entropy for e in gate_ent_fgsm8) / len(gate_ent_fgsm8)

    delta8 = float(np.mean(dcd_fake_clean - dcd_fake_fgsm8))

    print(f"    AUC after FGSM-8   : {auc_fgsm8:.4f}  (clean={auc_clean:.4f})")
    print(f"    Mean score delta   : {delta8:+.4f}")
    print(f"    Entropy gate triggered: {pct_entropy_fgsm8:.1f}%")
    print(f"    ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 7. Transferability: FGSM on ArtifactCNN → test on DCD
    # ------------------------------------------------------------------
    print(f"\n[7] Transferability -- FGSM on ArtifactCNN (eps=8/255) -> DCD ...")
    t0 = time.time()

    adv_transfer = fgsm_attack_artifact_cnn(artifact_cnn, fake_images, eps=EPS_8)
    dcd_fake_transfer = score_batch_dcd(detector, adv_transfer)

    # Gate entropy on transfer attack
    entropy_transfer = get_gate_entropies(detector, adv_transfer)
    auc_transfer = compute_auc_for_condition(dcd_real_clean, dcd_fake_transfer)
    pct_entropy_transfer = 100.0 * sum(e > t_entropy for e in entropy_transfer) / len(entropy_transfer)

    delta_transfer = float(np.mean(dcd_fake_clean - dcd_fake_transfer))

    print(f"    AUC after transfer : {auc_transfer:.4f}  (clean={auc_clean:.4f})")
    print(f"    Mean score delta   : {delta_transfer:+.4f}")
    print(f"    Entropy gate triggered: {pct_entropy_transfer:.1f}%")
    print(f"    ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 8. Summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 68)
    print("ADVERSARIAL EVALUATION SUMMARY")
    print("=" * 68)
    print(f"  {'Condition':<30}  {'AUC':>7}  {'AUC drop':>9}  {'Entropy%':>9}")
    print(f"  {'-'*30}  {'-'*7}  {'-'*9}  {'-'*9}")
    print(f"  {'Clean fakes':<30}  {auc_clean:>7.4f}  {'---':>9}  {pct_entropy_clean:>8.1f}%")
    print(f"  {'FGSM direct eps=4/255':<30}  {auc_fgsm4:>7.4f}  {auc_fgsm4-auc_clean:>+9.4f}  {pct_entropy_fgsm4:>8.1f}%")
    print(f"  {'FGSM direct eps=8/255':<30}  {auc_fgsm8:>7.4f}  {auc_fgsm8-auc_clean:>+9.4f}  {pct_entropy_fgsm8:>8.1f}%")
    print(f"  {'Transfer (ArtifactCNN→DCD)':<30}  {auc_transfer:>7.4f}  {auc_transfer-auc_clean:>+9.4f}  {pct_entropy_transfer:>8.1f}%")
    print("=" * 68)

    # Interpretation
    print("\nINTERPRETATION:")
    if auc_fgsm8 > auc_clean - 0.05:
        print("  - DCD is ROBUST to FGSM: AUC drop < 0.05 at eps=8/255.")
    else:
        print(f"  - DCD shows VULNERABILITY: AUC drop {auc_clean-auc_fgsm8:.4f} at eps=8/255.")

    if pct_entropy_fgsm8 > 10.0:
        print(f"  - UP-11 entropy gate catches {pct_entropy_fgsm8:.1f}% of FGSM-8 adversarial examples.")
    else:
        print(f"  - UP-11 entropy gate activates rarely ({pct_entropy_fgsm8:.1f}%) — "
              f"gate threshold may need recalibration on real data.")

    if abs(auc_transfer - auc_clean) < 0.05:
        print("  - Transfer attack ineffective: DCD does not inherit ArtifactCNN vulnerability.")
    else:
        print(f"  - Transfer gap: {abs(auc_transfer-auc_clean):.4f} — "
              f"some cross-model vulnerability present.")

    # ------------------------------------------------------------------
    # 9. Save results.json
    # ------------------------------------------------------------------
    results = {
        "experiment": "FGSM adversarial evaluation — DCD v2.0",
        "config": {
            "n_real":   N_REAL,
            "n_fake":   N_FAKE,
            "img_size": IMG_SIZE,
            "eps_4":    round(EPS_4, 6),
            "eps_8":    round(EPS_8, 6),
            "seed":     SEED,
            "entropy_threshold": t_entropy,
        },
        "results": {
            "clean": {
                "auc":                  round(auc_clean,          4),
                "pct_entropy_gate":     round(pct_entropy_clean,  2),
                "mean_dcd_score_fake":  round(float(np.mean(dcd_fake_clean)), 4),
                "mean_dcd_score_real":  round(float(np.mean(dcd_real_clean)), 4),
            },
            "fgsm_eps4": {
                "auc":              round(auc_fgsm4,         4),
                "auc_drop":         round(auc_fgsm4 - auc_clean, 4),
                "mean_score_delta": round(delta4,             4),
                "pct_entropy_gate": round(pct_entropy_fgsm4, 2),
            },
            "fgsm_eps8": {
                "auc":              round(auc_fgsm8,         4),
                "auc_drop":         round(auc_fgsm8 - auc_clean, 4),
                "mean_score_delta": round(delta8,             4),
                "pct_entropy_gate": round(pct_entropy_fgsm8, 2),
            },
            "transfer_artifact_cnn_to_dcd": {
                "auc":              round(auc_transfer,          4),
                "auc_drop":         round(auc_transfer - auc_clean, 4),
                "mean_score_delta": round(delta_transfer,         4),
                "pct_entropy_gate": round(pct_entropy_transfer,  2),
            },
        },
        "robustness_verdict": {
            "robust_to_fgsm8": bool(auc_fgsm8 > auc_clean - 0.05),
            "entropy_gate_effective_fgsm8": bool(pct_entropy_fgsm8 > 10.0),
            "transfer_attack_ineffective":  bool(abs(auc_transfer - auc_clean) < 0.05),
        },
    }

    out_path = os.path.join(SCRIPT_DIR, "results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {out_path}")
    print("DONE.")
    return results


if __name__ == "__main__":
    main()
