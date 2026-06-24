# Batch 1 — Agent 1: PRAGMATIST & SYSTEMS THINKER
# Oracle Role: Implementation upgrade proposals within <200ms / PyTorch-only constraints
# Date: 2026-06-24

---

## B1A1-1

**Name:** GC Spectral-Perceptual Loss Replacement (MSE → FFT + LPIPS)

**Target ADD Phase:** P2 — Generator Compressor (Section 3.3 Training Protocol, Section 3.4 Inference)

**Specific Mechanism Change:**
Replace the VAE reconstruction loss `L_recon = MSE(recon, original)` with a composite loss:

```
L_recon = λ_lpips * LPIPS(recon, original) + λ_fft * L_FFT(recon, original)

L_FFT = MSE(|FFT2(recon)|, |FFT2(original)|)   # magnitude spectrum loss
λ_lpips = 0.6
λ_fft   = 0.4
```

LPIPS (VGG-based perceptual similarity) penalizes high-frequency feature discrepancies. L_FFT directly penalizes magnitude spectrum mismatches, forcing the VAE to faithfully encode GAN ringing, diffusion noise banding, and autoregressive tiling artifacts — all of which live in the 8–64 px frequency band that MSE systematically ignores. At inference, the loss term used for `generator_loss` stays MSE(recon, image) to preserve the normalized score range. The change is training-only.

**Expected Delta:**
- generator_loss gap (mean_fake - mean_real): +0.015 to +0.030 absolute (estimated: MSE currently collapses high-freq artifacts into the same reconstruction error as real-image texture noise; spectral loss forces the latent space to encode those artifact dimensions separately)
- AUC-ROC (GC branch alone): +0.03 to +0.06 on GAN-family images; +0.01 to +0.03 on diffusion-family images
- False-positive rate on real images: -0.01 to -0.02 (real images' high-frequency content is natural, not patterned — LPIPS penalizes patterned artifacts more than random texture noise)

**Implementation Complexity:** LOW
- Add `lpips` Python package (pip install lpips, ~20MB, one import); no new architectures
- Swap one line in training loop: `loss = lpips_fn(recon, original) + 0.4 * fft_loss(recon, original)`
- GC VAE architecture unchanged; only training loss changes
- Inference pipeline: zero change — `generator_loss = recon_loss` (MSE at inference) is preserved
- Retrain GC on same 2M dataset: ~12h on A100 (same cost as baseline)

**Downstream Risk:** LOW
- Inference loss function is unchanged — PRN calibration CDFs, isotonic regression, aggregation weights remain valid
- LPIPS uses frozen VGG features: no GPU memory spike at training time (VGG features cached per batch)
- Risk: LPIPS gradients can be noisy for images with fine artistic textures; mitigate by clamping `λ_lpips` and warming up from MSE-only for the first 5 epochs

---

## B1A1-2

**Name:** Dual-Branch KS Drift Monitor (PC + GC symmetric detection)

**Target ADD Phase:** P5 — Confidence Calibration + P6 — Online Adaptation (Sections 6, 7.1)

**Specific Mechanism Change:**
The current KS-test trigger operates on the aggregated DCD_score distribution (Section 7.1). Replace with three parallel monitors:

```
Monitor A (existing):  KS-test on raw generator_loss distribution     → GC drift
Monitor B (new):       KS-test on raw physics_loss distribution       → PC/sensor drift
Monitor C (new):       KS-test on |DCD_score| distribution            → score compression signal
```

Each monitor maintains its own rolling window (500 images) and its own baseline distribution (fitted at calibration time from the held-out calibration set's raw loss values). Triggers:
- Monitor A fires → LoRA adaptation of GC (existing path)
- Monitor B fires → recalibration of PRN physics CDF + isotonic regression (new path; PC stays frozen, only calibration updates)
- Monitor C fires AND |median_DCD| < 0.15 → score compression alert; flag that PRN CDFs need refresh

Implementation: three `scipy.stats.ks_2samp` calls per 500-image window. Total overhead: <1ms per image amortized.

**Expected Delta:**
- Silent score collapse incidents from real-image sensor drift: -80% (Monitor B catches ISP/transcoding shifts that currently produce invisible false positives)
- Calibration staleness detection latency: from "unbounded / manual" to "detected within 500 images of onset"
- False positive rate stability over deployment lifetime: measurably improved (estimated -0.03 to -0.06 FPR drift over 6 months vs. current unchecked drift)

**Implementation Complexity:** LOW
- scipy already in the dependency tree (scikit-learn imports it)
- Add two KS baseline distributions to the calibration state dict: `cal_physics_losses` (10K samples) and `cal_generator_losses` (10K samples)
- Wire Monitor B trigger to a recalibration function: `recalibrate_prn(new_real_sample_batch)` — same isotonic + PRN refit, just on new data
- No model changes, no new training

**Downstream Risk:** VERY LOW
- Additive monitoring path; does not touch inference scores
- False alarm risk on Monitor B: set p-value threshold conservatively at 0.001 (vs. 0.01 for Monitor A) to avoid spurious recalibration cycles from temporary distribution blips
- Single cascade risk: if Monitor B fires and PRN is recalibrated while Monitor A is also firing, there is a transient window of mixed normalization. Mitigate: recalibration locks a mutex; adaptation and recalibration cannot run simultaneously.

---

## B1A1-3

**Name:** PBAD Gate Entropy as Feature 12 in Aggregation

**Target ADD Phase:** P3 — DCD Score Computation + P4 — Multi-Scale (Sections 4, 5.4)

**Specific Mechanism Change:**
`PBADReconstructor.branch_diagnostics()` already computes `gate_entropy` (average Shannon entropy of the per-pixel branch weight distribution across the 512×512 spatial grid). This value is currently produced but discarded. Wire it into the aggregation stage as a 13th feature alongside the 11 DCD scale/crop scores:

```python
# Current aggregation (Section 5.4):
final_score = sigmoid(w @ scores_11 + bias)   # w ∈ R^11

# Upgraded aggregation:
gate_ent_norm = (gate_entropy - cal_gate_ent_mean) / cal_gate_ent_std   # z-score normalize
features_13 = torch.cat([scores_11, gate_ent_norm.unsqueeze(0), kl_spread.unsqueeze(0)])
# kl_spread = std(log_var) from GC encoder — spread of latent uncertainty
final_score = sigmoid(w @ features_13 + bias)  # w ∈ R^13
```

`kl_spread` (std of GC encoder's log_var across the latent dimensions at inference) is a zero-cost secondary GC signal: generated images produce tightly clustered latent uncertainty (the GC knows what it is); real images produce high-variance latent uncertainty (the GC is uncertain how to encode unfamiliar structure). This is the GC-branch analog to gate_entropy.

Retrain only the 13-parameter logistic aggregation on the existing calibration set. No model retraining required.

**Expected Delta:**
- AUC-ROC (full system): +0.01 to +0.03 (gate_entropy is an independent signal with estimated partial correlation ~0.3 to 0.5 with DCD_score; adds independent information on borderline cases)
- Near-zero DCD score accuracy: +0.04 to +0.08 AUC on images scoring |DCD| < 0.1 (the hardest case — gate_entropy provides a tiebreaker)
- Latency: +0ms (gate_entropy already computed in PBAD forward pass; kl_spread is `log_var.std()`, one reduction op)

**Implementation Complexity:** VERY LOW
- `gate_entropy = -(gate * gate.log()).sum(dim=1).mean()` — already in PBAD
- `kl_spread = log_var.std()` — one line in GC inference
- Retrain 13-parameter logistic on calibration set: <1 second
- Update calibration state dict to store `cal_gate_ent_mean`, `cal_gate_ent_std`, new `w` vector

**Downstream Risk:** NEGLIGIBLE
- Aggregation is a 13-parameter linear model; no overfitting risk on 20K calibration samples (13 << 20K)
- If gate_entropy or kl_spread are uninformative, L2 regularization on the logistic fit will shrink their weights toward zero automatically — no performance regression possible
- Backward compatibility: store both w_11 and w_13 vectors; fall back to w_11 if PBAD or new GC diagnostics are unavailable

---

## B1A1-4

**Name:** MiDaS Backbone Swap — DPT-Hybrid → Depth-Anything-V2-Small

**Target ADD Phase:** P1 — Physics Compressor (Section 2.2, 2.7 Latency Budget)

**Specific Mechanism Change:**
Replace MiDaS v3.1 DPT-Large (ViT-L/16 backbone, ~344M params, 28ms) with Depth-Anything-V2-Small (ViT-S/14 backbone, ~24M params, ~9ms on RTX 3060) as the depth estimator. Depth-Anything-V2 is trained on 62M images and significantly outperforms MiDaS v3.1 on fine-grained depth boundary accuracy, particularly for:
- Faces and hair regions (where MiDaS produces blob-like depth with poor boundary detail)
- Uniform texture regions (where MiDaS hallucinates depth from texture gradient signals — a known failure mode that inflates physics_loss for real images)
- JPEG-compressed inputs (DA-V2 was fine-tuned on degraded inputs; MiDaS was not)

The depth map output contract (1×H×W, metric or relative depth) is identical. The PBAD reconstructor input shape (7×512×512) is unchanged.

**Latency calculation:**
```
Old PC total:  28 (MiDaS) + 32 (Omnidata) + 18 (DPT-Illum) + 10 (PBAD) + 4 (loss) = 92ms
New PC total:   9 (DA-V2-S) + 32 (Omnidata) + 18 (DPT-Illum) + 10 (PBAD) + 4 (loss) = 73ms
Savings: -19ms → freed budget for multi-scale passes or batch size increase
```

With saved budget: run one additional scale pass (S3 at 64×64 upsampled) or increase multi-scale batch to 4 crops from 3 without exceeding 200ms total.

**Expected Delta:**
- physics_loss false inflation on uniform-texture real images: -0.010 to -0.020 absolute (DA-V2-S does not hallucinate depth gradients from texture; MiDaS does)
- physics_loss gap (mean_fake - mean_real): +0.008 to +0.018 absolute (better depth boundaries sharpen the inconsistency signal on generated faces)
- AUC-ROC (PC branch alone): +0.01 to +0.03
- PC inference: -19ms freed latency

**Implementation Complexity:** LOW
- Depth-Anything-V2 weights: publicly available on HuggingFace (`depth-anything/Depth-Anything-V2-Small-hf`)
- Output normalization: DA-V2-S outputs metric depth in meters; normalize to [0,1] using 0.1–20m clip before feeding PBAD (one-line clamp)
- Retrain physics reconstructor: YES, because the depth map value distribution changes from relative (MiDaS) to metric (DA-V2); ~6h on A100. Retraining cost is unavoidable but bounded.
- No change to Omnidata, DPT-Illumination, PBAD, or downstream stages

**Downstream Risk:** MEDIUM
- Requires physics reconstructor retraining to adapt to metric vs. relative depth (non-trivial but well-defined)
- DA-V2-S is smaller than DPT-Large — if some physics consistency signal was captured by MiDaS's larger capacity, DA-V2-S may miss it. Validate on held-out set before promoting.
- Risk mitigation: run parallel inference (both depth models) during a validation phase and compare physics_loss distributions on real vs. fake sets before committing to the swap

---

## B1A1-5

**Name:** Content-Adaptive Saliency Crops for Non-Face Images

**Target ADD Phase:** P4 — Multi-Scale Extension (Section 5.3)

**Specific Mechanism Change:**
The current non-face crop strategy (Section 5.3) places 8 random 256×256 crops at full resolution. This is structurally uninformed: for inpainted or partially-synthesized images, random crops have high probability of landing on unmodified real regions, producing low physics_loss AND low generator_loss, weakening the DCD signal.

Replace random crops with saliency-guided crop placement using gradient-magnitude edge density as a proxy for synthesis likelihood:

```python
# At inference, before crop extraction (non-face path):
gray = image.mean(dim=0)                              # H×W
edge_map = torch.abs(F.conv2d(gray, sobel_x) + 
                     F.conv2d(gray, sobel_y))         # H×W gradient magnitude

# Tile image into N×N grid of 256×256 windows
# Score each window by mean edge_map value
# Rank windows: top 4 by edge density + 4 random (prevents all-edge-region bias)
# Use these 8 windows as crops (replaces random placement)
```

The Sobel kernels are fixed 3×3 tensors — no learned parameters, no model loading. Total overhead: <2ms.

Rationale: synthesized regions in partially-generated images (inpainting, face swaps, background replacement) have characteristic edge structure — either unnaturally sharp boundaries at the synthesis seam or unnaturally smooth interiors. Edge-density-guided crops preferentially land on seam regions and high-frequency synthesis artifacts, which are precisely where both compressors show the strongest divergence.

**Expected Delta:**
- Detection rate on inpainted/partially-synthesized images: +0.05 to +0.12 AUC (current random crop placement misses synthesis seams ~60% of the time on small-inpaint cases; saliency guidance reduces this miss rate to ~20%)
- Full-scene deepfake AUC: neutral to +0.01 (full-scene fakes have uniform synthesis; saliency guidance does not help or hurt)
- Latency: +2ms (Sobel over 512×512 gray image on GPU)

**Implementation Complexity:** LOW
- Fixed Sobel kernels: 4 tensor constants, no learning
- Crop selection logic: sort + index, no new dependencies
- Face path is unchanged (RetinaFace crops remain as designed)
- Fallback: if edge map is uniformly flat (blank sky, solid background), fall back to grid-tiled crops to avoid degenerate selection

**Downstream Risk:** LOW
- If saliency crops land systematically on high-frequency regions, real images with high-texture backgrounds (foliage, crowds) will generate higher physics_loss crops on average. Mitigate: cap the edge density threshold at 90th percentile of the image's own edge distribution (relative threshold, not absolute) so the selection is content-normalized.
- Aggregation weights (w_13 vector from B1A1-3) automatically re-weight if crop scores change distribution; retrain logistic on updated calibration set.

---

## B1A1-6

**Name:** Calibration Set Split Discipline — 4-Way Holdout Partition

**Target ADD Phase:** P3 Score + P5 Calibration (Sections 4.1–4.3, 5.4, 6.2–6.3)

**Specific Mechanism Change:**
The current 20K calibration set (10K real + 10K synthetic, Section 8.3) is used for four overlapping purposes: PRN CDF fitting, threshold selection, isotonic regression, and bootstrap CI (Section 8.3 / 10X audit hidden gap #2). This creates cumulative overfitting risk — the calibration pipeline is fitting, tuning, and validating against the same data distribution.

Replace the single 20K calibration set with a 4-way stratified partition, each balanced 50/50 real/synthetic:

```
Total calibration pool: 40K images (2× current — require collecting additional 20K)

Split A (8K):  PRN CDF fitting (normalization constants)
Split B (8K):  Aggregation weight training (logistic w vector)
Split C (8K):  Threshold selection + isotonic regression fit
Split D (16K): Bootstrap CI construction + held-out AUC reporting
```

Splits A/B/C are never evaluated against each other. Split D is pure holdout — never used in any fitting step.

Additionally, enforce that the isotonic regression is fit on Split C only, and validated on Split D, with a monotonicity-preserving early-stop if calibration error on D exceeds a 0.05 ECE (expected calibration error) threshold.

No model changes. No new training. Only data collection (additional 20K calibration images from same distribution as the original 20K) and calibration code refactoring.

**Expected Delta:**
- Calibration reliability (ECE): -0.02 to -0.05 (reduced overfitting in isotonic regression; isotonic is non-parametric and can memorize 20K samples when fit/validated on the same data)
- P_fake confidence interval accuracy: CI width becomes empirically verified on independent held-out Split D instead of self-referential bootstrap
- Deployment false positive rate stability: measurably improved — split discipline reduces the risk that the calibration pipeline confuses in-distribution memorization with genuine generalization

**Implementation Complexity:** LOW
- Collect 20K additional calibration images (same distribution: real from COCO/FFHQ holdout, synthetic from same generator families used in GC training)
- Refactor calibration code into 4 sequential fitting stages with explicit data gates between splits
- No model changes, no new dependencies
- Adds one new validation report: calibration ECE on Split D before accepting any calibration update

**Downstream Risk:** LOW
- If Split A distribution differs from Split B/C by sampling noise, PRN CDFs may not optimally cover the tails seen in threshold selection. Mitigate: stratify all 4 splits by generator family and real-image source to ensure balanced representation.
- One-time cost: collecting the additional 20K images. This is bounded and does not require retraining any model.
- Legitimate risk: smaller fitting set (8K per split vs. 20K unified) may produce noisier PRN CDFs at the extreme tails. The 0.5% tail clip already in PRN (Section 12 of ADD Promoted Changes) absorbs this noise.

---

## Systems Leverage Map

Reading DCD as a system, the failure cascades follow two main paths:

**Cascade A — GC weakness amplifies downstream:**
GC MSE loss (B1A1-1 target) → weak generator_loss separation → borderline DCD scores → isotonic regression cannot calibrate well → wide CI → low-confidence verdicts → aggregation weights cannot compensate.
Fix B1A1-1 (spectral loss) tightens the generator_loss distribution, which improves every downstream stage without touching them.

**Cascade B — Drift invisibility compounds silently:**
Single-branch KS monitor (B1A1-2 target) → PC drift from new sensors is invisible → PRN CDFs go stale → norm_physics values shift → DCD_score bias shifts → all downstream P_fake outputs drift with no error signal.
Fix B1A1-2 (dual-branch monitor) breaks this cascade by making PC drift visible and triggering bounded recalibration.

**Single highest-leverage point:** B1A1-1 sits at the origin of Cascade A. It fixes the GC's systematic underweighting of the most discriminative artifact frequencies, which widens generator_loss separation and improves AUC, calibration, and adaptation signal quality simultaneously — all without touching any other pipeline component or adding inference latency.

---

## Priority Order (pragmatist ranking, lowest complexity / highest impact first)

1. B1A1-3 — Gate entropy as feature 12/13 (zero latency, zero retraining, immediate free signal)
2. B1A1-2 — Dual-branch KS monitor (system reliability multiplier, no model changes)
3. B1A1-1 — GC spectral loss (highest AUC delta, retraining required but bounded)
4. B1A1-5 — Saliency crops (addresses structural gap on inpainting; low complexity)
5. B1A1-4 — DA-V2-S depth swap (-19ms freed budget + better real-image accuracy; requires reconstructor retrain)
6. B1A1-6 — Calibration set split discipline (long-term reliability; needs additional 20K images)
