# SOTA Gap Map — Where DCD Is Designed to Fit
# Date: 2026-06-24

---

## SOTA Baselines (verified)

| Method | Core Mechanism | Cross-Gen AUC | JPEG-Q40 AUC | Latency | Calibrated P(fake) |
|--------|---------------|---------------|--------------|---------|-------------------|
| Artifact-CNN (ResNet50) | Binary classifier, trained on specific generators | 55–65% | ~50% | ~20ms | No |
| UniversalFakeDetect (Ojha 2023) | CLIP ViT-L/14 linear probe | 75–85% | ~68% | ~40ms | No |
| DIRE (Wang 2023) | Diffusion reconstruction error (single compressor) | ~80% (diffusion-focused) | ~70% | ~2000ms | No |
| LSDA (2024) | Large-scale diffusion-aware training | 78–84% | ~72% | ~100ms | No |

---

## Gap Analysis

### GAP-1: Cross-Generator Generalization

**Problem:** Artifact-CNN and DIRE are architecture-specific. Train on GAN → test on diffusion: AUC collapses. Train on diffusion → test on GAN: AUC collapses. CLIP-based detectors generalize better but only because CLIP's training distribution implicitly covers many generator styles, not because of a principled structural invariant.

**Why DCD addresses it:** The physics vs. generator structural split is generator-agnostic by construction. Every neural generator — GAN, diffusion, autoregressive, flow — uses global context to produce pixels. Physical reality uses local causation. This structural difference does not depend on the specific generator architecture and cannot be removed by training a better generator without simulating physics.

---

### GAP-2: Compression Robustness

**Problem:** JPEG compression, resizing, and re-encoding degrade the high-frequency artifacts that most detectors rely on. Artifact-CNN and DIRE both drop ~12–15% AUC at JPEG Q40. CLIP-based detection is more robust but still drops ~8%.

**Why DCD addresses it:** DCD measures reconstruction loss under two compression models, not the presence of specific pixel-level artifacts. Low-level JPEG artifacts affect both compressors roughly equally and thus cancel in the DCD score (physics_loss and generator_loss both increase slightly, but the gap between them is preserved). The multi-scale design further helps by letting lower-resolution scales carry the signal when fine detail is degraded.

---

### GAP-3: Adversarial Robustness

**Problem:** No published method has a meaningful adversarial AUC at PGD ε=8/255. Single-signal detectors (DIRE uses one compressor, CLIP uses one model) have a single gradient direction to attack.

**Why DCD partially addresses it:** DCD requires an adversary to simultaneously fool TWO orthogonal models — the physics compressor (grounded in physical scene geometry) and the generator compressor (grounded in neural latent structure). Attacking one signal tends to expose the other. The Physics Compressor is also frozen and uses pretrained models not differentiable through the same attack path. Full adversarial robustness is not claimed in Phase 1, but the dual-signal structure raises the attack cost.

---

### GAP-5: Real-Time KYC Throughput

**Problem:** DIRE runs at ~2000ms per image — unusable for KYC, content moderation, or any real-time pipeline. CLIP-based detection is fast but has accuracy limitations. No method hits both <200ms latency AND >85% cross-generator AUC.

**Why DCD addresses it:** Single-scale DCD targets ~150ms by using lightweight models (MiDaS, small VAE) and avoiding the full diffusion denoising loop that makes DIRE slow. DIRE's bottleneck is running full diffusion inference; DCD's physics compressor uses direct feedforward estimation models, not iterative sampling.

---

### GAP-7: Calibrated Confidence for Legal Use

**Problem:** Every published detector outputs a binary label or an uncalibrated score. For legal/forensic use (e.g., deepfake evidence, KYC fraud), a calibrated P(fake) with a confidence interval is required. No published baseline provides this.

**Why DCD addresses it:** Phase 5 adds isotonic regression calibration and 200-model bootstrap confidence intervals. The output schema explicitly includes P(fake), lower bound, and upper bound. This is a deployment-layer addition on top of the detection score, not a change to the core mechanism.

---

## DCD's Unique Structural Position

DCD is the only method (as of 2026-06-24) that:
1. Uses a DUAL compressor race (physics vs. generator) as the primary detection mechanism — not a single reconstruction error.
2. Grounds detection in a physical causation vs. global neural context invariant — not learned artifact patterns.
3. Provides online adaptation (LoRA) of the generator-side compressor while the physics-side is permanently frozen.
4. Produces calibrated P(fake) with confidence intervals as a first-class output.

Closest prior art is DIRE, which uses a single diffusion compressor to measure reconstruction error. DCD extends this to a contrastive pair: the key insight DIRE misses is that measuring one compressor's error is weaker than measuring which of two orthogonal compressors wins the compression race.
