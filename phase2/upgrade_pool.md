# DCD Phase 2 — Upgrade Pool
# Synthesized from 12 Oracle Agents across 4 Batches
# Date: 2026-06-24

---

## SYNTHESIS METADATA

Oracle files consumed: batch1_agent_1, batch1_agent_2, batch1_agent_3, batch2_agent_5, batch2_agent_6, batch2_agent_7, batch2_agent_8, batch3_agent_9, batch3_agent_10, batch4_agent_11, batch4_agent_12, batch4_agent_13
Reference files: phase1/algorithm_design.md, phase1_handoff.md, locked_theory.md
Total raw proposals catalogued: 57 distinct upgrade ideas before deduplication
Total candidates after dedup + merge: 16

---

## DEDUPLICATION LOG (same-mechanism merges)

The following raw oracle IDs were merged before pool entry:

| Merged Group | Surviving Pool Entry | Raw IDs Collapsed |
|---|---|---|
| Spectral / FFT loss for GC | UP-1 | B1A1-1, B3A9-2 (both MSE→FFT spectral GC training loss) |
| Physics cross-consistency checks (shading+depth-normal+shadow) | UP-3 | B1A2-4, B1A3-5, B2A8-3, B3A10-1, B4A11-2 (all Lambertian/shading equation residuals on PC feature maps) |
| Dual-branch KS drift monitor | UP-10 | B1A1-2, B4A12-5, B4A13-6 (all expand KS monitoring to PC branch + CDW) |
| Contrastive GC training (real-as-repulsor) | UP-5 | B2A5-2, B4A11-4 (both introduce real images as negative in GC training) |
| GC OOD gate / Mahalanobis | UP-6 | B1A3-4, B3A10-3 (both use latent Mahalanobis distance as OOD gate) |
| Gate entropy as aggregation feature | UP-11 | B1A1-3, B4A11-5, B4A13-1 (all promote gate_entropy to scored detection channel) |
| JPEG quality-conditioned routing | UP-12 | B2A6-3, B2A7-1 (JPEG Q-bucketed PRN + ghost as compression-history probe) |
| Intrinsic decomposition (reflectance+shading 4th PC channel) | UP-4 | B2A7-6, B4A12-3 (both add sensor/shading as independent physics channel) |
| Contrastive sharpening of estimator heads | UP-7 | B3A9-4 (unique — no full merge, but informed by B4A11-4 contrastive philosophy) |
| PRN residual drift monitor (CUSUM) | UP-10b | B4A11-1 (specialized CUSUM residual; absorbed as mechanism variant into UP-10) |

---

## UPGRADE POOL — 16 CANDIDATES

---

### UP-1
**Name:** GC Spectral-Perceptual Training Loss (MSE → FFT + LPIPS)
**Target ADD Phase:** P2 — Generator Compressor training (Section 3.3)
**Mechanism:** Replace MSE-only VAE reconstruction loss with composite loss: L = 0.6*LPIPS(recon, orig) + 0.4*MSE(|FFT2(recon)|, |FFT2(orig)|). Forces GC latent space to encode high-frequency artifacts (GAN ringing, diffusion noise banding, upsampling grid artifacts) that MSE systematically ignores. Inference loss reverts to MSE — training-only change. Falsifiable: generator_loss gap (mean_fake - mean_real) must increase by ≥0.010 on held-out set vs. MSE baseline.
**Origin agents:** B1A1-1, B3A9-2
**Impact:** 7
**Solve%:** 75%
**EV:** 5.25
**Decay:** DURABLE
**Quality Score:** 82

---

### UP-2
**Name:** ELBO Log-Likelihood Ratio Scoring (Reinstate KL at Inference)
**Target ADD Phase:** P3 — DCD Score Computation (Section 4.2)
**Mechanism:** Replace `generator_loss = recon_loss` (inference line) with the full ELBO: `log_p_gen = -recon_loss - KL(q(z|x) || p(z))`. The KL term is already computed in the GC forward pass but discarded. Real images produce high-KL posteriors (GC is uncertain how to encode unfamiliar structure); generated images produce low-KL posteriors (GC trained on them). Re-enabling KL at inference adds a second independent detection axis without any model change. DCD_score becomes: `(recon_loss_physics + calibrated_scale * KL_physics) - (recon_loss_gen + KL_gen)`. PRN normalization still applied. Falsifiable: AUC must increase on near-zero DCD zone (|DCD| < 0.1) by ≥+0.02.
**Origin agents:** B1A2-1, B1A3-1, B2A5-7
**Impact:** 7
**Solve%:** 80%
**EV:** 5.60
**Decay:** PERMANENT
**Quality Score:** 86

---

### UP-3
**Name:** Physics Cross-Map Consistency Score (Lambertian + Depth-Normal Integrability)
**Target ADD Phase:** P1 — Physics Compressor, parallel to reconstruction (Sections 2.3–2.5)
**Mechanism:** After PC extracts depth D, normals N, and lighting L — before the reconstructor — compute three geometry constraints that must hold in any real photograph: (1) `consistency_DN = L1(depth_grad_x / ||depth_grad_x||, normal_x / ||normal_x||)` (integrability: depth gradient must align with normal horizontal component); (2) `consistency_NL = L1(clamp(dot(N, L), 0,1), luminance)` (Lambertian shading equation: predicted intensity vs. actual); (3) `consistency_DL = shadow_occlusion_alignment(D, L)` (shadow boundaries should align with depth-based occlusion). Sum `consistency_score = c_DN + c_NL + c_DL`. Wire as a 12th feature in P4 aggregation. No reconstruction needed — pure vector operations on already-computed maps, ~3ms. Falsifiable: AUC on photorealistic renders (currently ~0.50) must reach ≥0.65.
**Origin agents:** B1A2-4, B1A3-5, B2A8-3, B3A10-1, B4A11-2, B2A5-1
**Impact:** 8
**Solve%:** 70%
**EV:** 5.60
**Decay:** PERMANENT
**Quality Score:** 89

---

### UP-4
**Name:** Sensor Physics Compressor (ISP Noise Signature + Intrinsic Shading Channel)
**Target ADD Phase:** P1 — Physics Compressor, new 4th channel (Sections 2.2, 2.3)
**Mechanism:** Add two independent sensor-level physics signals that generators and renderers cannot fake: (A) ISP noise signature — extract high-pass residual `hp = image - avg_pool5x5(image)`, compute noise color ratio `freq_low / freq_high` from noise PSD; real cameras produce pink/colored noise (ratio > 3), generators/renderers produce white or zero noise (ratio ~1); (B) Add Intrinsic Diffusion (or IID-Net) as 4th PC channel: produces reflectance (3ch) + shading (3ch) maps in ~30ms (backbone shared with Omnidata). Compute `shading_consistency = cosine_similarity(intrinsic_shading, predicted_shading_from_normals)`. Wire noise_color_ratio and shading_consistency as additional aggregation features. Directly closes Weakness #2 (photorealistic renders pass geometry but cannot fake sensor noise or shading-normal cross-consistency). Falsifiable: AUC on Blender Cycles / Unreal Engine renders must improve from ~0.50 to ≥0.72.
**Origin agents:** B1A2-6, B2A7-6, B4A12-3, B4A12-1
**Impact:** 9
**Solve%:** 60%
**EV:** 5.40
**Decay:** DURABLE
**Quality Score:** 88

---

### UP-5
**Name:** GC Contrastive ELBO Training (Real Images as Hard Repulsors)
**Target ADD Phase:** P2 — Generator Compressor training (Section 3.3)
**Mechanism:** Replace pure VAE ELBO with C-ELBO: `L = L_ELBO(synthetic) - λ * L_recon(real)`, where `λ=0.1`, real mini-batch size=16 (vs. synthetic batch=64), KL term NOT computed on real path. Decoder never trained on real images (contamination prevention maintained). Only 100K real images (FFHQ + COCO) vs. 2M synthetic — real-image footprint is 5% of training corpus. Effect: GC encoder is penalized for generalizing to real images, widening generator_loss gap from emergent (~0.06) to engineered (~0.09–0.11) — a 50-80% increase in detection margin. Falsifiable: generator_loss gap (mean_real - mean_synth) must increase by ≥0.025 on held-out real set vs. pure ELBO baseline.
**Origin agents:** B2A5-2, B4A11-4
**Impact:** 8
**Solve%:** 65%
**EV:** 5.20
**Decay:** DURABLE
**Quality Score:** 84

---

### UP-6
**Name:** GC OOD Mahalanobis Gate (Novel Generator Family Protection)
**Target ADD Phase:** P2 — GC inference + P4 aggregation (Sections 3.4, 5.4)
**Mechanism:** After GC encoder produces mu (512-dim), compute Mahalanobis distance from GC's learned training-distribution covariance (512×512 matrix, ~2MB, fitted on calibration set fake images). If Mahalanobis distance > 99th percentile of training distribution: set `gc_ood=True`, down-weight GC branch in P4 aggregation (multiply GC weight by 0.2), route image to PC-primary scoring, queue for LoRA adaptation. Prevents the systematic false-negative (confident REAL) that the GC produces on novel generator architectures it has never seen. Falsifiable: false-negative rate on held-out generator families (not in GC training) must decrease by ≥30% relative.
**Origin agents:** B1A3-4, B3A10-3
**Impact:** 8
**Solve%:** 72%
**EV:** 5.76
**Decay:** DURABLE
**Quality Score:** 85

---

### UP-7
**Name:** Contrastive Sharpening of Physics Estimator Heads
**Target ADD Phase:** P1 — Physics Compressor post-training phase (Section 2.4)
**Mechanism:** After base PC training is complete, unfreeze only the final 2 layers of each estimator (MiDaS last transformer block, Omnidata final conv stack, DPT-Illumination final head; ~500K params each). Run contrastive fine-tuning on 50K real + 50K generated images with pairwise ranking loss: `L = -log(sigmoid(physics_loss_fake - physics_loss_real - 0.02))`. Accept-gate: fine-tuned heads accepted only if physics_loss gap increases AND real-image physics_loss does not increase on held-out set. Cost: ~2h on A100, no inference overhead, no architecture change. Theory is intact — estimators remain physically grounded, only output layers shift their emphasis toward the real-vs-fake discrimination axis. Falsifiable: physics_loss gap (mean_fake - mean_real) must increase by ≥0.025 absolute.
**Origin agents:** B3A9-4
**Impact:** 9
**Solve%:** 62%
**EV:** 5.58
**Decay:** DURABLE
**Quality Score:** 87

---

### UP-8
**Name:** Spatial DCD Map + CNN Aggregator (Dense Patch Detection)
**Target ADD Phase:** P4 — Multi-Scale Extension, structural upgrade (Section 5)
**Mechanism:** Replace 8 random/saliency crops with a 16×16 grid of 32×32 patches (256 patches). Per patch: use already-computed full-resolution PC maps (crop depth/normals/lighting — zero re-inference cost) + lightweight patch GC (shared-weight VAE restricted to 32×32, ~4×4 latent, 1M params, batched GPU call). Compute `DCD_map[i,j]` — a 16×16 spatial score map. Replace flat logistic aggregation with a 3-layer CNN head (global average pool → sigmoid) that learns spatial patterns (checkerboard layout = diffusion, localized face region = face-swap). Spatial map is also a human-interpretable output for forensic use. Latency: +30ms for 256-patch GC batch. Falsifiable: AUC on partial-synthesis / face-swap images must improve by ≥+0.05 vs. 8-crop baseline.
**Origin agents:** B2A5-5, B2A8-4
**Impact:** 7
**Solve%:** 58%
**EV:** 4.06
**Decay:** PERMANENT
**Quality Score:** 79

---

### UP-9
**Name:** BIC Branch Complexity Matching + Score Complexity Penalty
**Target ADD Phase:** P3 — DCD Score Computation (Section 4.2)
**Mechanism:** Audit GC effective capacity vs. PC effective capacity using BIC: `BIC = -2*log_likelihood + k_eff * ln(n_pixels)` where `k_eff = active_latent_dims` (sum of per-dimension KL usage). If BIC_GC >> BIC_PC by >10%, reduce GC latent dim from 512 to 256 or deepen PC reconstructor. Add BIC-adjusted DCD score: `DCD_BIC = BIC_phys - BIC_gen` (positive = fake — generator's penalized fit still better). Key insight: generated images that fool basic DCD by having plausible physics also have LOW active latent dims in GC (GC compresses them efficiently with few dims). Real images need more active dims. Falsifiable: AUC improvement of ≥+0.02 specifically on near-zero DCD zone.
**Origin agents:** B1A3-2, B2A8-4
**Impact:** 6
**Solve%:** 65%
**EV:** 3.90
**Decay:** PERMANENT
**Quality Score:** 74

---

### UP-10
**Name:** Dual-Branch PRN Residual Drift Monitor (CUSUM + KS on Both Branches)
**Target ADD Phase:** P6 — Online Adaptation, drift detection (Section 7.1)
**Mechanism:** Three-layer drift monitoring: (A) After PRN normalization, compute `residual_physics = physics_loss - CDF_pc.inverse(norm_physics)` and `residual_generator = generator_loss - CDF_gc.inverse(norm_generator)`. Apply CUSUM control charts to both residuals over rolling 200-image windows. (B) Add KS-test on raw PC branch physics_loss distribution (current system monitors GC only). (C) Compute SNCV vs. PRN agreement rate (from UP-14); if agreement < 80%, flag `CALIBRATION_STALE`. PC drift triggers PC-CDF-only recalibration; GC drift triggers existing LoRA path. Implementation: ~20 lines Python, no model calls, zero latency. Falsifiable: mean time to drift detection must reduce from ~2000 images (current KS) to ≤400 images; PC branch drift detection coverage increases from 0% to 100%.
**Origin agents:** B1A1-2, B4A11-1, B4A12-5, B4A13-6
**Impact:** 7
**Solve%:** 90%
**EV:** 6.30
**Decay:** PERMANENT
**Quality Score:** 88

---

### UP-11
**Name:** Gate Entropy as Co-Equal Detection Channel (Adversarial Shield)
**Target ADD Phase:** P4 aggregation + P5 calibration (Sections 5.4, 6.x)
**Mechanism:** Promote PBAD `gate_entropy` (already computed, currently discarded) to a co-equal scored channel with its own isotonic calibration and OR-logic verdict: `FAKE if DCD_score > T_dcd OR gate_entropy > T_entropy`. Calibrate T_entropy on held-out set via same isotonic protocol as DCD_score. Additionally: wire gate_entropy as 13th feature in logistic aggregation. When gate_entropy > 75th percentile on a REAL verdict, widen CI by 1.5×. Add `gate_entropy` and `entropy_P_fake` to output schema. Adversarial robustness mechanism: suppressing gate_entropy requires making depth, normals, and lighting branches simultaneously consistent in the perturbed image — a physically overconstrained system within L∞=8/255. Falsifiable: white-box PGD adversarial AUC must improve from ~55-60% to ≥70%.
**Origin agents:** B1A1-3, B4A11-5, B4A13-1, B2A8-1
**Impact:** 8
**Solve%:** 82%
**EV:** 6.56
**Decay:** PERMANENT
**Quality Score:** 90

---

### UP-12
**Name:** JPEG Quality-Conditioned Dual-Path Physics Branch
**Target ADD Phase:** P1 preprocessing + P3 normalization (Sections 2, 4.1)
**Mechanism:** Estimate JPEG quality Q via DCT coefficient histogram analysis (<2ms). Route: Q≥60 → standard full pipeline; Q∈[40,60) → apply lightweight DnCNN restoration before physics estimation + Q-conditioned PRN CDF bucket 2; Q<40 → bypass Omnidata+DPT (too noisy), run MiDaS depth only + DCT-domain consistency score as physics_loss substitute + Q-conditioned PRN CDF bucket 3. Three separate PRN CDFs fitted at calibration time from JPEG-recompressed calibration images (no new training). Additionally wire a JPEG ghost sparse scan (3 quality levels: Q30/60/90, ~40ms) as a compression-history flag: if ghost_score > 0.6, down-weight PC branch in aggregation. Falsifiable: AUC on JPEG Q<40 inputs must improve from near-random to ≥0.68.
**Origin agents:** B2A6-3, B2A7-1
**Impact:** 8
**Solve%:** 80%
**EV:** 6.40
**Decay:** DURABLE
**Quality Score:** 87

---

### UP-13
**Name:** Stochastic Physics Augmentation (Gradient Attack Disruption)
**Target ADD Phase:** P1 — Physics Compressor inference-time (Section 2.2)
**Mechanism:** At inference, apply K=3 stochastic augmentations to the image BEFORE the physics estimators (not to the displayed image): random gamma γ~U[0.85,1.15], random crop-and-pad ε~U[0,16]px, random depth output temperature scaling τ~U[0.9,1.1]. Average the K physics_loss values. Adversary must now minimize E[physics_loss] over augmentation distribution — computationally ~30× more expensive than minimizing a fixed loss. For speed-sensitive deployment: K=1 with random sampling. Effect on clean images: ~0.01 AUC cost from augmentation noise. Adversarial protection cost: +2× PC latency (K=2 suffices for most settings). Falsifiable: PGD attack success rate (DCD_score flipped to REAL) must decrease by ≥40% at L∞=8/255 perturbation budget.
**Origin agents:** B4A11-3, B4A13-1
**Impact:** 7
**Solve%:** 70%
**EV:** 4.90
**Decay:** DURABLE
**Quality Score:** 78

---

### UP-14
**Name:** Self-Normalizing Crop Variance (SNCV) + Model Validity Certificate
**Target ADD Phase:** P3 normalization + P5 output schema (Sections 4.1, 6.x)
**Mechanism:** Two linked additions: (A) SNCV — compute z-score normalization using the image's own 11-crop distribution as reference: `z_physics = (physics_loss_S0 - mean_crops) / std_crops`, same for generator. `DCD_sncv = z_physics - z_generator`. Zero calibration data required. If `sign(DCD_sncv) != sign(DCD_prn)`, set `in_domain=UNCERTAIN`. (B) Model Validity Certificate — append to every inference output: `{model_version_hash, calibration_date, calibration_auc, days_since_calibration, in_domain_flag, sncv_agreement, input_quality_flag, render_risk_flag, certificate_hash}`. `render_risk_flag` fires when both raw losses are low (photorealistic render blind spot, Weakness #2) — prevents false-assurance REAL verdicts. Falsifiable: SNCV detects ≥85% of stale-calibration failure cases where PRN is degraded.
**Origin agents:** B4A13-2, B4A13-4, B2A8-2
**Impact:** 6
**Solve%:** 88%
**EV:** 5.28
**Decay:** PERMANENT
**Quality Score:** 80

---

### UP-15 [HYBRID — Cross-Pollinated]
**Name:** DCD Ghost Curve + Latent Capacity Sweep (JPEG-Ghost × BIC × Multi-Capacity VAE)
**Hybrid origin:** B1A3-3 (JPEG ghost analog) + B1A3-2 (BIC complexity) + B2A6-3 (JPEG quality routing)
**Target ADD Phase:** P2 GC + P3 Score Computation
**Mechanism:** Train a FAMILY of GC VAEs at 4 latent dimensions (64, 128, 256, 512 — share all weights except the final latent projection layer). At inference, compute generator_loss at each capacity. Plot `ghost_curve = [gc[d].recon_loss(image) for d in {64,128,256,512}]`. Fake test: `has_interior_minimum = ghost_curve[1] < ghost_curve[0] AND ghost_curve[1] < ghost_curve[2]` — generated images have a native compression dimension; real images show monotonically decreasing curves. Separately compute `k_eff = sum of active latent dims at gc[512]` as the BIC penalty term. Combine: `DCD_ghost = ghost_score * (1 + bic_penalty)`. Cross-pollination insight: JPEG ghost works because every image has a native quality level; every generator has a native compression capacity — the DCD ghost curve finds it. Latency: +60ms (4 lightweight VAE forward passes, shared backbone, batched). Falsifiable: cross-generator AUC on held-out families (not in GC training) must improve by ≥+0.04.
**Origin agents:** B1A3-3, B1A3-2, B2A6-3
**Impact:** 7
**Solve%:** 55%
**EV:** 3.85
**Decay:** DURABLE
**Quality Score:** 76

---

### UP-16 [HYBRID — Cross-Pollinated]
**Name:** Physics-Regime Content Routing + Per-Regime PRN Calibration
**Hybrid origin:** B3A10-2 (single PC assumption) + B3A9-3 (content-conditioned gating) + B2A6-3 (quality routing)
**Target ADD Phase:** P1 preprocessing + P3 normalization + P4 aggregation
**Mechanism:** Add a routing classifier (MobileNetV3-Small, frozen, ~5ms) that categorizes each image into 4 physics regimes: (A) face/portrait, (B) outdoor scene, (C) indoor/studio, (D) object/product. Each regime gets its own PRN calibration curves (4×2 = 8 CDFs, fitted on regime-stratified calibration subsets). Additionally, replace flat branch subtraction with content-conditioned gating: `w_physics(C) = softmax(W_p @ C + b_p)`, `DCD_gated = w_physics * norm_physics - (1-w_physics) * norm_generator`. When C is uniform (classifier uncertain), reduces exactly to current flat subtraction — monotone improvement guaranteed. Cross-pollination: quality routing from JPEG path + content routing creates a unified input-conditioning layer. Falsifiable: false-positive rate on non-face domains (outdoor/product) must decrease by ≥20% relative; no regression on face domain.
**Origin agents:** B3A10-2, B3A9-3, B2A6-3
**Impact:** 7
**Solve%:** 72%
**EV:** 5.04
**Decay:** DURABLE
**Quality Score:** 81

---

## CROSS-POLLINATION REGISTER (3 Hybrids Designed)

### Hybrid 1 — UP-15: DCD Ghost Curve
Mechanisms combined: JPEG-ghost multi-quality sweep (B1A3-3) × BIC latent complexity penalty (B1A3-2) × JPEG quality routing infrastructure (B2A6-3).
Novel insight: the JPEG ghost "native quality level" concept maps exactly to the GC's "native compression dimension" — creating a generator-agnostic fingerprint test that requires no generator-specific training.

### Hybrid 2 — UP-16: Physics-Regime Content Routing
Mechanisms combined: per-regime PRN calibration (B3A10-2) × content-conditioned branch gating weights (B3A9-3) × quality-bucket routing logic (B2A6-3).
Novel insight: both quality routing and content routing are input-conditioning operations — unifying them into a single routing layer halves the calibration management complexity while doubling the conditioning axes.

### Hybrid 3 — UP-10/UP-11 Joint: Drift-Resistant Gate Entropy Shield
Mechanisms combined: CUSUM PRN residual drift monitor (B4A11-1) × gate entropy co-equal channel (B1A1-3, B4A13-1) × SNCV calibration validity flag (B4A13-2).
Novel insight: gate entropy monitors internal physics disagreement (inference-time signal), PRN residual CUSUM monitors distribution drift (deployment-time signal), and SNCV agreement monitors calibration staleness (calibration-time signal) — three orthogonal monitoring axes that together give complete observability over DCD's failure modes.

---

## BOLDNESS FLOOR CHECK

Candidates with Impact ≥ 7:
- UP-4 (Impact 9) — Sensor Physics Compressor — new structural detection axis for renders blind spot
- UP-7 (Impact 9) — Contrastive Sharpening of Estimator Heads — sharpens the instrument itself
- UP-3 (Impact 8) — Physics Cross-Map Consistency — generator-agnostic physics law tests
- UP-5 (Impact 8) — GC Contrastive ELBO — engineered vs. emergent detection margin
- UP-6 (Impact 8) — GC OOD Mahalanobis Gate — structural protection against novel generators
- UP-11 (Impact 8) — Gate Entropy Adversarial Shield — adversarial robustness via OR-logic
- UP-12 (Impact 8) — JPEG Quality-Conditioned Routing — closes Weakness #1 deployment gap
- UP-1 (Impact 7), UP-2 (Impact 7), UP-8 (Impact 7), UP-10 (Impact 7), UP-13 (Impact 7), UP-15 (Impact 7), UP-16 (Impact 7)

BOLDNESS FLOOR: PASSED (2 candidates at Impact 9, 6 at Impact 8)

---

## RANKED TABLE — BY EV (DESCENDING)

| Rank | ID | Name | Phase | Impact | Solve% | EV | Decay | QS |
|---|---|---|---|---|---|---|---|---|
| 1 | UP-11 | Gate Entropy Adversarial Shield | P4+P5 | 8 | 82% | 6.56 | PERMANENT | 90 |
| 2 | UP-12 | JPEG Quality-Conditioned Routing | P1+P3 | 8 | 80% | 6.40 | DURABLE | 87 |
| 3 | UP-10 | Dual-Branch PRN Residual Drift Monitor | P6 | 7 | 90% | 6.30 | PERMANENT | 88 |
| 4 | UP-6 | GC OOD Mahalanobis Gate | P2+P4 | 8 | 72% | 5.76 | DURABLE | 85 |
| 5 | UP-2 | ELBO Log-Likelihood Ratio Scoring | P3 | 7 | 80% | 5.60 | PERMANENT | 86 |
| 6 | UP-3 | Physics Cross-Map Consistency Score | P1 | 8 | 70% | 5.60 | PERMANENT | 89 |
| 7 | UP-7 | Contrastive Sharpening of Estimator Heads | P1 | 9 | 62% | 5.58 | DURABLE | 87 |
| 8 | UP-4 | Sensor Physics Compressor | P1 | 9 | 60% | 5.40 | DURABLE | 88 |
| 9 | UP-1 | GC Spectral-Perceptual Training Loss | P2 | 7 | 75% | 5.25 | DURABLE | 82 |
| 10 | UP-14 | SNCV + Model Validity Certificate | P3+P5 | 6 | 88% | 5.28 | PERMANENT | 80 |
| 11 | UP-16 | Physics-Regime Content Routing | P1+P3+P4 | 7 | 72% | 5.04 | DURABLE | 81 |
| 12 | UP-5 | GC Contrastive ELBO Training | P2 | 8 | 65% | 5.20 | DURABLE | 84 |
| 13 | UP-13 | Stochastic Physics Augmentation | P1 | 7 | 70% | 4.90 | DURABLE | 78 |
| 14 | UP-8 | Spatial DCD Map + CNN Aggregator | P4 | 7 | 58% | 4.06 | PERMANENT | 79 |
| 15 | UP-9 | BIC Branch Complexity Matching | P3 | 6 | 65% | 3.90 | PERMANENT | 74 |
| 16 | UP-15 | DCD Ghost Curve (Hybrid) | P2+P3 | 7 | 55% | 3.85 | DURABLE | 76 |

---

## TOP 3 BY EV

### #1 — UP-11: Gate Entropy Adversarial Shield (EV 6.56)
Gate entropy is already computed by PBAD and discarded. Promoting it to a co-equal OR-logic channel costs zero model inference, ~40 lines of Python, and directly closes Weakness #3 (white-box PGD attack). The adversarial constraint — suppressing entropy requires globally consistent physics within 8/255 perturbation budget — is physically overconstrained and cannot be solved cheaply. This is the rarest upgrade type: zero-latency, zero-training, closes a known critical weakness, and is mechanistically adversarial-robust.

### #2 — UP-12: JPEG Quality-Conditioned Routing (EV 6.40)
Closes Weakness #1 — the primary real-world deployment gap. Social media platforms (Twitter/X, WhatsApp, Facebook) transcode all images to Q40-85 range. A detector that degrades to near-random on the dominant real-world input class is deployment-blocked. Q-conditioned routing adds <3ms overhead, requires no new model training (only calibration data collection), and is implementable as a preprocessing layer without touching any model architecture.

### #3 — UP-10: Dual-Branch PRN Residual Drift Monitor (EV 6.30)
The highest solve% candidate (90%) at a meaningful impact level. PRN destroys the absolute scale signal that is the earliest indicator of its own failure — this is documented in B4A11 as a second-order failure that cannot be seen by any existing monitoring. The CUSUM residual monitor is a free byproduct of running PRN that requires ~20 lines of Python and no model changes. Closes Weakness #4 for BOTH branches (current monitoring is GC-only). Detects drift 3-5× faster than existing KS-test.

---

## KNOWN WEAKNESS COVERAGE MAP

| Weakness | Covered by |
|---|---|
| W1: JPEG Q<40 degradation | UP-12 (primary), UP-16 (secondary via quality routing) |
| W2: Photorealistic render blind spot | UP-4 (primary: sensor noise channel), UP-3 (secondary: physics constraints), UP-14 (render_risk_flag output) |
| W3: White-box PGD adversarial attack | UP-11 (primary: entropy shield), UP-13 (secondary: stochastic augmentation) |
| W4: Calibration staleness / silent drift | UP-10 (primary: CUSUM+dual KS), UP-14 (SNCV agreement flag) |

All 4 known weaknesses have at least one primary coverage candidate. W2 and W4 have the weakest coverage — UP-4 and UP-10 are the highest-priority candidates for those weaknesses respectively.

---

*End of upgrade pool. 16 candidates. Next step: Phase 2 cold-gate scoring.*
