# Phase 3 — DCD Parts Decomposition + Candidate Routing
# Date: 2026-06-24 | Status: Active

---

## PART DECOMPOSITION

The ADD pipeline is decomposed into 6 functional parts. Each part maps to a discrete
processing step with well-defined inputs, outputs, and failure modes.

---

### P1 — Physics Compressor (PC)
**ADD Sections:** 2.2–2.7
**Function:** Extract depth (MiDaS), normals (Omnidata), lighting (DPT), reconstruct image
via physics_reconstructor, compute physics_loss = L1 + 0.1*perceptual.
**Input:** 512×512 normalized image
**Output:** physics_loss ∈ [0, ~0.3]
**Latency budget:** 90ms (with PBAD promoted: 92ms)
**Promoted baseline:** PBAD reconstructor replaces flat CNN decoder (Iteration 2).
**Failure modes:** estimator quality degrades on JPEG Q<40; photorealistic render blind spot
(consistent physics → low physics_loss even for fake).

**Candidates routed here:**
- UP-3: Physics Cross-Map Consistency Score (new feature: consistency_score alongside physics_loss)
- UP-4: Sensor Physics Compressor (new 4th channel: ISP noise + intrinsic shading)
- UP-7: Contrastive Sharpening of Estimator Heads (post-training fine-tune of estimator tails)
- UP-12: JPEG Quality-Conditioned Dual-Path Physics Branch (routing + bypass on Q<40)
- UP-13: Stochastic Physics Augmentation (K=3 augmentation at inference for adversarial hardening)
- UP-16: Physics-Regime Content Routing (MobileNetV3 regime classifier → per-regime PRN)

---

### P2 — Generator Compressor (GC)
**ADD Sections:** 3.2–3.5
**Function:** Lightweight convolutional VAE trained on 2M synthetic images; at inference:
encode image_256 → μ, log_σ² → z → recon; compute generator_loss = MSE(recon, image_256).
KL discarded at inference.
**Input:** 256×256 normalized image
**Output:** generator_loss ∈ [0, ~0.15]; μ, log_σ² as latent vectors
**Latency budget:** 40ms
**Failure modes:** OOD novel generators score low generator_loss (false-negative); MSE training
loss ignores high-frequency generator artifacts.

**Candidates routed here:**
- UP-1: GC Spectral-Perceptual Training Loss (training-only: MSE → FFT+LPIPS composite)
- UP-5: GC Contrastive ELBO Training (training-only: add real images as repulsors)
- UP-6: GC OOD Mahalanobis Gate (inference: Mahalanobis distance on μ for OOD detection)
- UP-15: DCD Ghost Curve — Hybrid (train family of 4 GC VAEs at 64/128/256/512 latent dims)

---

### P3 — DCD Score Computation
**ADD Sections:** 4.1–4.3
**Function:** Normalize physics_loss and generator_loss via PRN (Iteration 1 promoted);
compute DCD_score = norm_physics - norm_generator; apply threshold.
**Input:** physics_loss, generator_loss (scalars)
**Output:** DCD_score ∈ [-1, 1]; threshold-based verdict (REAL/FAKE)
**Latency budget:** <1ms
**Promoted baseline:** PRN normalization replaces min-max (Iteration 1).
**Failure modes:** PRN CDFs become stale under distribution shift; both branches near-zero on
renders → DCD near zero; KL information discarded.

**Candidates routed here:**
- UP-2: ELBO Log-Likelihood Ratio Scoring (reinstate KL at inference as second detection axis)
- UP-9: BIC Branch Complexity Matching (BIC-adjusted DCD score using active latent dims)
- UP-14: SNCV + Model Validity Certificate (self-normalizing crop variance + validity metadata)
- UP-15: DCD Ghost Curve — Hybrid (ghost_curve score feeds into DCD_score computation)
- UP-16: Physics-Regime Content Routing (per-regime PRN CDFs applied here)

---

### P4 — Multi-Scale Aggregation
**ADD Sections:** 5.2–5.4
**Function:** Run PC+GC at 3 scales + 8 crops = 11 DCD scores; aggregate via learned logistic
weights (12 parameters) into final_score = sigmoid(w @ scores + bias).
**Input:** original image
**Output:** final_score ∈ (0, 1) — raw P(fake) before calibration
**Latency budget:** 60ms additional (multi-scale passes)
**Promoted baseline:** Gate entropy from PBAD available as secondary feature.
**Failure modes:** flat crop strategy misses structured forgery patterns (face-swaps, partial
synthesis); aggregation weights learned on calibration set may overfit to training distribution.

**Candidates routed here:**
- UP-6: GC OOD Mahalanobis Gate (down-weight GC branch in aggregation when OOD flagged)
- UP-8: Spatial DCD Map + CNN Aggregator (16×16 patch grid → spatial score map → CNN head)
- UP-11: Gate Entropy Adversarial Shield (gate_entropy as 13th aggregation feature + OR-logic)
- UP-16: Physics-Regime Content Routing (content-conditioned gating weights in aggregation)

---

### P5 — Confidence Calibration + Output
**ADD Sections:** 6.1–6.4
**Function:** Map final_score to P(fake) via isotonic regression; compute bootstrap CI (200
models); emit output schema JSON.
**Input:** final_score ∈ (0, 1)
**Output:** P_fake, [lower, upper] CI, verdict, raw scores
**Latency budget:** <2ms
**Failure modes:** isotonic regression calibrated on static set; CI may be too narrow if
distribution shifts; no signal in output when GC is OOD.

**Candidates routed here:**
- UP-11: Gate Entropy Adversarial Shield (own isotonic calibration for entropy channel; OR-logic
verdict; entropy CI widening on uncertain REAL)
- UP-14: SNCV + Model Validity Certificate (append validity certificate to output schema)

---

### P6 — Online Adaptation + Drift Monitoring
**ADD Sections:** 7.1–7.5
**Function:** KS-test drift detection on DCD_score rolling window; trigger LoRA fine-tune of GC
encoder when p < 0.01; validate AUC delta; stack adapters via MoE gating.
**Input:** streaming DCD scores from recent 500 images
**Output:** adaptation trigger, LoRA adapter acceptance/rejection
**Latency budget:** near-zero at inference (monitoring is async)
**Failure modes:** KS test only monitors GC branch (PC branch drift invisible); CUSUM not applied;
PRN CDFs are corrupted once shift occurs (cannot detect their own staleness).

**Candidates routed here:**
- UP-10: Dual-Branch PRN Residual Drift Monitor (CUSUM + KS on both branches; PRN residual
channel)

---

## ROUTING SUMMARY TABLE

| Candidate | Primary Part | Secondary Part(s) |
|-----------|-------------|-------------------|
| UP-1  | P2          | —                 |
| UP-2  | P3          | —                 |
| UP-3  | P1          | P4 (12th feature) |
| UP-4  | P1          | P4 (new features) |
| UP-5  | P2          | —                 |
| UP-6  | P2          | P4                |
| UP-7  | P1          | —                 |
| UP-8  | P4          | —                 |
| UP-9  | P3          | —                 |
| UP-10 | P6          | P3 (residual)     |
| UP-11 | P4          | P5                |
| UP-12 | P1          | P3                |
| UP-13 | P1          | —                 |
| UP-14 | P3          | P5                |
| UP-15 | P2          | P3                |
| UP-16 | P1          | P3, P4            |

---

## DEPENDENCY NOTES

- UP-11 depends on PBAD (Iteration 2, already promoted) — gate_entropy is a PBAD output.
- UP-2 depends on GC KL being retained at inference — requires no architecture change (KL is
  computed in training forward pass already).
- UP-10 depends on PRN (Iteration 1, already promoted) — CUSUM operates on PRN residuals.
- UP-6 feeds UP-11 indirectly: when OOD flagged, down-weighting GC amplifies the gate_entropy
  channel's relative influence.
- UP-16 and UP-12 share the quality-routing infrastructure — both can be implemented as a
  unified input-conditioning layer (Hybrid 2 design).
- UP-15 requires training 3 additional GC VAEs at reduced capacity — training dependency, not
  inference dependency.
- UP-3 feeds UP-4 indirectly: shading_consistency in UP-4 extends the Lambertian check in UP-3.
