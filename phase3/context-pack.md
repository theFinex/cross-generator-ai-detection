# Phase 3 — Context Pack
# DCD Full Algorithm + Upgrade Candidates + Dependency Map + Counterfactual Baseline Trace
# Date: 2026-06-24

---

## SECTION A — ALGORITHM DESCRIPTION (ADD) WITH PROMOTED CHANGES

The DCD pipeline consists of 6 parts operating sequentially on each image.
Promoted from Phase 1: PRN normalization (Iter 1), PBAD reconstructor (Iter 2).
These are the baseline ALL simulations are measured against.

### Baseline State (post-Phase-1 promotions):

**P1 — Physics Compressor (PBAD baseline)**
- MiDaS v3.1 → depth (1ch, 512×512), 28ms
- Omnidata v2 → normals (3ch, 512×512), 32ms
- DPT-Illumination → lighting (3ch, 512×512), 18ms
- PBADReconstructor: 3 parallel BranchDecoders (depth→RGB, normals→RGB, lighting→RGB) +
  AttentionGate (Conv 9→32→3, softmax). gate_entropy computed, currently discarded.
  Latency: 10ms. Total PC: 92ms.
- physics_loss = L1(recon, image) + 0.1 * perceptual(recon, image)

**P2 — Generator Compressor (VAE baseline)**
- Lightweight ConvVAE: 28M params, trained on 2M synthetic images (11 generator families)
- Encoder: 3→64→128→256→512 (stride-2 Conv) → Linear(512*16*16, 1024) → μ(512), log_σ²(512)
- Decoder: reverse, ConvTranspose2d, Tanh output
- At inference: generator_loss = MSE(recon_256, image_256). KL discarded.
- Latency: 40ms.

**P3 — DCD Score (PRN baseline)**
- norm_physics   = PRN.physics(physics_loss)   [percentile rank via CDF, 0.5% tail clip]
- norm_generator = PRN.generator(generator_loss) [same]
- DCD_score = norm_physics - norm_generator ∈ [-1, 1]
- Threshold: ~+0.05 (F1-optimal on calibration set)

**P4 — Multi-Scale Aggregation**
- 3 scales (512, 256, 128→256) + 8 crops (face: 1 full + 4 region + 3 boundary; else random)
- 11 DCD scores → final_score = sigmoid(w[11] @ scores + bias), w learned via L2-regularized
  logistic regression on 20K calibration samples

**P5 — Confidence Calibration**
- Isotonic regression: raw final_score → P_fake
- Bootstrap CI: 200 models, 5th/95th percentile
- Output schema: verdict, P_fake, CI, dcd_score_raw, physics_loss_norm, generator_loss_norm,
  scale_scores, top_crop_score, inference_ms

**P6 — Online Adaptation**
- KS-test on rolling 500-image window (GC branch only, currently)
- Trigger threshold: p < 0.01
- LoRA rank-8 on GC encoder Conv2d layers if triggered
- AUC delta guard: reject adapter if baseline AUC drops >3%

---

## SECTION B — UPGRADE CANDIDATES GROUPED BY PART

### P1 Candidates

**UP-3: Physics Cross-Map Consistency Score**
Computes 3 geometry constraints on already-extracted PC maps (no new model inference):
- consistency_DN: depth gradient alignment with normal horizontal component
- consistency_NL: Lambertian predicted intensity vs. actual luminance
- consistency_DL: shadow boundary alignment with depth-occlusion
consistency_score = c_DN + c_NL + c_DL → wired as 12th feature in P4 aggregation
Cost: ~3ms pure vector ops. Impact: 8. Solve%: 70%. EV: 5.60.

**UP-4: Sensor Physics Compressor**
Adds two sensor-level channels:
- ISP noise signature: high-pass residual PSD → noise_color_ratio (freq_low/freq_high)
  Real cameras: ratio >3 (pink/colored noise). Neural generators: ratio ~1 (white/no noise).
- Intrinsic shading channel: IID-Net / Intrinsic Diffusion (4th PC channel, ~30ms, shared backbone)
  shading_consistency = cosine_sim(intrinsic_shading, predicted_shading_from_normals)
Both wired as aggregation features. Target: closes W2 (render blind spot).
Cost: +30ms. Impact: 9. Solve%: 60%. EV: 5.40.

**UP-7: Contrastive Sharpening of Estimator Heads**
Post-training phase only (no inference change):
- Unfreeze final 2 layers of MiDaS, Omnidata, DPT-Illumination (~500K params each)
- Contrastive fine-tune on 50K real + 50K fake pairs:
  L = -log(sigmoid(physics_loss_fake - physics_loss_real - 0.02))
- Accept-gate: fine-tuned only if physics_loss gap increases AND real physics_loss unchanged
Cost: ~2h A100, zero inference overhead. Impact: 9. Solve%: 62%. EV: 5.58.

**UP-12: JPEG Quality-Conditioned Dual-Path Physics Branch**
- Estimate JPEG Q via DCT coefficient histogram (<2ms)
- Q≥60: standard pipeline
- Q∈[40,60): DnCNN restoration before PC + CDF bucket 2
- Q<40: bypass Omnidata+DPT, run MiDaS only + DCT consistency score + CDF bucket 3
- JPEG ghost scan (Q30/60/90, ~40ms) → ghost_score: if >0.6, down-weight PC in aggregation
- 3 separate PRN CDFs fitted at calibration (Q-stratified), no new model training
Cost: <3ms routing overhead (DnCNN adds ~15ms on middle path). Impact: 8. Solve%: 80%. EV: 6.40.

**UP-13: Stochastic Physics Augmentation**
- K=3 augmentations before physics estimators at inference (not to displayed image):
  random gamma γ~U[0.85,1.15], random crop-pad ε~U[0,16]px, depth τ~U[0.9,1.1]
- Average K physics_loss values
- Effect: adversary must minimize E[physics_loss] over augmentation distribution (~30× harder)
- Clean image AUC cost: ~0.01. Latency cost: +2× PC latency (K=2 practical default)
Cost: +90ms (K=2). Impact: 7. Solve%: 70%. EV: 4.90.

**UP-16: Physics-Regime Content Routing**
- MobileNetV3-Small classifier (~5ms): routes to 4 regimes (face/portrait, outdoor, indoor, object)
- 4×2 = 8 PRN CDFs fitted on regime-stratified calibration subsets
- Content-conditioned gating: w_physics(C) = softmax(W_p @ C + b_p)
  DCD_gated = w_physics * norm_physics - (1-w_physics) * norm_generator
  When classifier uncertain: reduces exactly to current flat subtraction (monotone improvement)
Cost: +5ms (MobileNetV3), calibration data collection effort. Impact: 7. Solve%: 72%. EV: 5.04.

---

### P2 Candidates

**UP-1: GC Spectral-Perceptual Training Loss**
Training-only change: MSE → composite loss
L = 0.6*LPIPS(recon, orig) + 0.4*MSE(|FFT2(recon)|, |FFT2(orig)|)
Forces GC latent space to encode high-frequency artifacts (GAN ringing, diffusion noise banding).
Inference loss stays MSE. No architecture change.
Cost: training-time only (~15% longer convergence). Impact: 7. Solve%: 75%. EV: 5.25.

**UP-5: GC Contrastive ELBO Training**
Training-only change: C-ELBO
L = L_ELBO(synthetic) - 0.1 * L_recon(real)
Real mini-batch=16, synthetic=64. KL NOT computed on real path. No real images in decoder.
100K real images (FFHQ+COCO) added to training corpus (5% of total).
Effect: engineered generator_loss gap (≥0.09–0.11 target vs. emergent ~0.06 baseline).
Cost: training-time only, +5% data overhead. Impact: 8. Solve%: 65%. EV: 5.20.

**UP-6: GC OOD Mahalanobis Gate**
At inference after GC encoder: compute Mahalanobis distance of μ(512-dim) from training-distribution
covariance (512×512 matrix, ~2MB, fitted on calibration fake images).
If dist > 99th percentile: gc_ood=True → down-weight GC in P4 aggregation (×0.2), route to
PC-primary scoring, queue for LoRA adaptation.
Cost: ~2ms Mahalanobis computation. Impact: 8. Solve%: 72%. EV: 5.76.

**UP-15: DCD Ghost Curve (Hybrid)**
Train 4 GC VAEs at latent dims {64, 128, 256, 512} (shared weights except final latent projection).
At inference: ghost_curve = [gc_d.recon_loss(image) for d in {64,128,256,512}]
Fake test: has_interior_minimum = curve[1] < curve[0] AND curve[1] < curve[2]
Generated images have native compression dimension → interior minimum. Real images → monotone.
k_eff = active latent dims at gc[512] → BIC penalty.
DCD_ghost = ghost_score * (1 + bic_penalty)
Latency: +60ms (4 lightweight VAE passes, batched). Impact: 7. Solve%: 55%. EV: 3.85.

---

### P3 Candidates

**UP-2: ELBO Log-Likelihood Ratio Scoring**
Replace generator_loss = recon_loss with full ELBO at inference:
log_p_gen = -recon_loss - KL(q(z|x) || p(z))
KL already computed in GC forward pass, currently discarded.
Real images: high KL (GC uncertain about latent encoding). Fake images: low KL.
DCD_score extended: (recon_physics + calibrated_scale * KL_physics) - (recon_gen + KL_gen)
PRN normalization still applied. Adds second independent detection axis.
Cost: zero (KL already computed). Impact: 7. Solve%: 80%. EV: 5.60.

**UP-9: BIC Branch Complexity Matching**
BIC = -2*log_likelihood + k_eff * ln(n_pixels), k_eff = active_latent_dims
BIC-adjusted DCD: DCD_BIC = BIC_phys - BIC_gen
Generated images that fool basic DCD: plausible physics + low active latent dims in GC.
Real images need more active dims → BIC penalty separates them.
Targets near-zero DCD zone specifically.
Cost: ~2ms additional. Impact: 6. Solve%: 65%. EV: 3.90.

**UP-14: SNCV + Model Validity Certificate**
(A) SNCV: z_physics = (physics_loss_S0 - mean_crops) / std_crops; same for gen.
DCD_sncv = z_physics - z_generator. Zero calibration data required.
If sign(DCD_sncv) != sign(DCD_prn): set in_domain=UNCERTAIN.
(B) Validity Certificate appended to every output:
{model_version_hash, calibration_date, calibration_auc, days_since_calibration,
in_domain_flag, sncv_agreement, input_quality_flag, render_risk_flag, certificate_hash}
render_risk_flag fires when both raw losses are low (W2 blind spot alert).
Cost: ~1ms. Impact: 6. Solve%: 88%. EV: 5.28.

---

### P4 Candidates

**UP-8: Spatial DCD Map + CNN Aggregator**
Replace 8 random/saliency crops with 16×16 grid of 32×32 patches (256 patches).
Per patch: crop from existing PC maps (zero re-inference) + lightweight patch GC (32×32,
~1M params, shared weights, batched GPU call).
DCD_map[i,j] = 16×16 spatial score map.
CNN aggregation head (3-layer, global avg pool → sigmoid) replaces flat logistic.
Spatial map = human-interpretable forensic output.
Latency: +30ms for 256-patch GC batch. Impact: 7. Solve%: 58%. EV: 4.06.

**UP-11: Gate Entropy Adversarial Shield**
Promote PBAD gate_entropy (already computed, currently discarded) to co-equal channel:
- Own isotonic calibration → entropy_P_fake
- OR-logic verdict: FAKE if DCD_score > T_dcd OR gate_entropy > T_entropy
- gate_entropy as 13th feature in logistic aggregation
- When gate_entropy > 75th percentile on REAL verdict: widen CI by 1.5×
- Add gate_entropy, entropy_P_fake to output schema
Adversarial constraint: suppressing entropy requires simultaneous consistency of depth,
normals, AND lighting within L∞=8/255 — physically overconstrained.
Cost: ~40 lines Python, zero inference overhead, no retraining. Impact: 8. Solve%: 82%. EV: 6.56.

---

### P5 Candidates

(UP-11 and UP-14 have P5 components — covered above under P4 and P3 respectively)

---

### P6 Candidates

**UP-10: Dual-Branch PRN Residual Drift Monitor**
Three-layer drift monitoring:
(A) residual_physics = physics_loss - CDF_pc.inverse(norm_physics)
    residual_gen = generator_loss - CDF_gc.inverse(norm_generator)
    CUSUM control charts on both residuals over rolling 200-image windows.
(B) KS-test added to raw PC branch physics_loss (currently GC-only).
(C) SNCV vs. PRN agreement rate (from UP-14): if <80%, flag CALIBRATION_STALE.
PC drift → PC-CDF-only recalibration. GC drift → existing LoRA path.
Cost: ~20 lines Python, zero model calls, zero latency. Impact: 7. Solve%: 90%. EV: 6.30.

---

## SECTION C — DEPENDENCY MAP

```
PROMOTIONS (pre-existing in baseline):
  Iter-1 PRN  ──────────────────────────────────→ UP-10 depends on PRN CDFs
  Iter-2 PBAD ──────────────────────────────────→ UP-11 depends on gate_entropy output

CANDIDATE DEPENDENCIES:
  UP-3 (P1 consistency_score) ──────────────────→ UP-4 (shading_consistency extends UP-3 checks)
  UP-6 (OOD gate, gc_ood flag) ─────────────────→ UP-11 (OOD amplifies entropy channel weight)
  UP-12 (JPEG routing, Q-conditioned CDFs) ─────→ UP-16 (shares routing infrastructure)
  UP-2 (ELBO KL reinstated) ───────────────────→ UP-9 (BIC uses log_likelihood from ELBO)
  UP-14 (SNCV agreement) ──────────────────────→ UP-10 (UP-10 clause C reads SNCV agreement)
  UP-15 (ghost_curve score) ───────────────────→ P3 DCD_score computation (adds DCD_ghost term)

INDEPENDENT (no cross-candidate dependencies):
  UP-1, UP-5, UP-7, UP-8, UP-13
```

**Cascade risk:** UP-6 + UP-11 are synergistic — deploying both creates a stronger OOD response
than either alone, but also concentrates detection risk on PC branch when GC is OOD flagged.
Must verify PC alone has adequate AUC on novel generator families.

---

## SECTION D — COUNTERFACTUAL BASELINE TRACE (NO UPGRADES)

This is the DCD pipeline run step-by-step with ZERO upgrades, on a generated image
(SD2.1, 512×512, JPEG Q=75 portrait face). Used as the reference delta for all simulations.

**Input image:** SD2.1 face generation, JPEG Q=75, 512×512

### Step 1 — Preprocessing (2ms)
PIL decode → resize 512×512 (PC path) and 256×256 (GC path) → normalize to [-1,1].
No face crop extraction yet (RetinaFace runs at P4 crop stage).
Output: image_512, image_256.

### Step 2 — Physics Compressor (92ms with PBAD)
- MiDaS: depth_map (1×512×512). SD2.1 faces have plausible but slightly inconsistent depth
  (generator tends to flatten depth variation in background; depth cues mismatch shadow edges).
- Omnidata: normal_map (3×512×512). Normals on cheek/forehead region slightly off — SD2.1
  uses global attention that introduces subtle tilt errors in specular highlight normals.
- DPT-Illumination: lighting_map (3×512×512). Lighting direction reasonable at global level
  but local inconsistencies: subsurface scatter in skin not reproduced, specular placement wrong.
- PBAD: AttentionGate sees depth/normal/lighting branches produce inconsistent reconstructions.
  Gate entropy HIGH (0.88 nats) — branches disagree, gate distributes weight widely.
  recon quality poor: L1 loss = 0.13 (vs. ~0.04 real baseline).
- physics_loss = 0.13 + 0.1 * perceptual_loss ≈ 0.146
Output: physics_loss = 0.146. gate_entropy = 0.88 nats. (entropy discarded in baseline).

### Step 3 — Generator Compressor (40ms)
- GC VAE encoder: SD2.1 image → μ(512), log_σ²(512). VAE was trained on SD2.1 images.
  Latent posterior is tight (GC knows this distribution). KL is low (~0.018 per dim).
- GC decoder: reconstruction quality high. MSE(recon, image_256) = 0.021.
- generator_loss = 0.021 (KL discarded at inference in baseline).
Output: generator_loss = 0.021.

### Step 4 — Normalization / PRN (<1ms)
- PRN.physics(0.146):  physics_loss 0.146 → well above calibration real-image median (~0.04).
  Percentile rank: ~0.87 on the [real ∪ fake] calibration distribution.
  norm_physics = 0.87.
- PRN.generator(0.021): generator_loss 0.021 → well below calibration real-image median (~0.08).
  Percentile rank: ~0.11.
  norm_generator = 0.11.
- DCD_score = 0.87 - 0.11 = +0.76 → strongly FAKE signal.
Output: DCD_score = +0.76.

### Step 5 — Multi-Scale Aggregation (60ms additional)
Scale scores [S0, S1, S2]: [+0.76, +0.68, +0.61] (lower res = less physics detail, lower gap).
8 face crop scores: range [+0.55, +0.82], top crop (tight face) = +0.82.
All 11 scores strongly positive. Logistic aggregation: final_score = sigmoid(w @ scores + bias).
With all scores >+0.5: final_score = 0.93.
Output: final_score = 0.93.

### Step 6 — Calibration (<2ms)
Isotonic regression: 0.93 → P_fake = 0.91.
Bootstrap CI: [0.84, 0.96].
Verdict: FAKE.
Output: P_fake=0.91, CI=[0.84, 0.96], verdict=FAKE, dcd_score_raw=+0.76, inference_ms=152.

### Step 7 — Drift Monitoring (async, 0 inference latency)
KS-test on rolling 500-image GC window. Not triggered (p=0.21). No adaptation.
PC branch: NOT monitored in baseline. Silent.

---

### Counterfactual near-failure case: SD2.1 image with JPEG Q=35 (W1 stress)

**Step 2 variant:** MiDaS, Omnidata, DPT-Illumination all degrade under Q<40 compression.
physics_loss inflated by estimator noise even for fake image (estimators produce inconsistent
outputs from both physics errors AND JPEG noise — baseline cannot distinguish).
physics_loss = 0.17 (only marginally higher than real would produce: ~0.14 at Q=35).
norm_physics = 0.91 (barely useful signal).
generator_loss = 0.028 (GC unaffected by JPEG — resamples to 256×256 anyway).
norm_generator = 0.13.
DCD_score = +0.78 → still FAKE, but the physics gap has narrowed. In borderline cases
(near-real SD2.1), this JPEG degradation collapses DCD_score toward zero.
**Baseline has NO routing logic for Q<40 — same CDFs applied regardless.**
This is the W1 failure mode that UP-12 targets.

---

### Counterfactual adversarial case: PGD attack (W3 stress)

Adversary runs 100-step PGD with L∞=8/255 to minimize DCD_score by:
- Suppressing physics_loss (perturb image so reconstructor succeeds → lower physics_loss)
- Inflating generator_loss (perturb latent-space so VAE reconstruction fails)
After attack: physics_loss drops to ~0.06, generator_loss rises to ~0.07.
DCD_score = PRN(0.06) - PRN(0.07) ≈ 0.38 - 0.52 = -0.14 → REAL (attack succeeded).
**Baseline has no defense.** gate_entropy is computed (0.91 nats after attack, because
adversarial noise makes branches MORE inconsistent) but discarded. This is the W3 failure
mode that UP-11 targets.
