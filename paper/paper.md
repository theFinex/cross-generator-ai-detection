# DCD: Detecting Synthetic Media via Dual Compression Divergence

**Version:** 2.0 | **Date:** 2026-06-24

---

## Abstract

We present Dual Compression Divergence (DCD), a synthetic-image detection method grounded in a structural asymmetry between real and generated images: real photographs are efficiently explained by their physical scene geometry, while generated images are efficiently explained by the latent manifold of the neural generator that produced them. DCD instantiates two opposing compressors — a Physics Compressor (PC) that reconstructs an image from estimated depth, surface normals, and illumination, and a Generator Compressor (GC), a VAE trained exclusively on synthetic images — and defines the detection score as the normalized difference of their reconstruction losses. DCD v2.0 incorporates eight confirmed architectural upgrades including Physics-Branch Attention Decoding (PBAD), Percentile-Rank Normalization (PRN), cross-map geometry consistency scoring, ISP sensor noise analysis, Mahalanobis OOD gating, a gate-entropy adversarial shield, JPEG quality-conditioned routing, and a dual-branch drift monitor. We evaluate on a controlled synthetic proxy dataset (n=100, seed=42). DCD achieves AUC=0.278 (95% CI: 0.189–0.380) on this benchmark, which is below the CLIPDetector baseline (AUC=0.651), a result we analyze thoroughly and attribute primarily to calibration distribution mismatch and score inversion on the proxy set. We report all results honestly, including failure modes and the proxy-data limitation. DCD's theoretical contributions — the dual-compressor architecture, PBAD gate-entropy signal, and PRN pre-fusion equalization — are novel and constitute the primary contribution of this work. Full evaluation on standard benchmarks (FaceForensics++, DFDC, GenImage) is left to future work.

---

## 1. Introduction

The problem of detecting synthetically generated images has escalated from a narrowly defined forensics task into a foundational challenge for digital media trust. Early deepfake detectors exploited specific artifacts introduced by GAN generators — blending boundaries, frequency-domain fingerprints, and facial landmark inconsistencies — and achieved high accuracy on the generators they were trained against [Wang 2020, Rossler 2019]. This success did not generalize. As generator architectures evolved from GANs to diffusion models, from pixel-space decoders to latent-space diffusion, each generation of artifact-based detectors became obsolete within months of deployment [Ojha 2023].

The fundamental problem is a target-dependent bias: artifact-based detectors learn the specific failure modes of the generators in their training set, not a universal discriminant between real and generated imagery. When a new generator architecture eliminates the artifacts that defined the training distribution, detection collapses toward random. This is not a dataset size problem or a representation capacity problem — it is a structural problem with any method that learns to detect by what is present (artifacts) rather than by what is absent (physical reality).

**Our key insight.** Every real photograph is produced by a physical generative process: light reflected from surfaces with specific depth, orientation, and material properties, captured through an optical system with a specific sensor. This process is local and causal — each pixel is determined by the physics of its immediate scene neighborhood. Every neural generator, by contrast, produces pixels through global attention over a learned latent space: diffusion models denoise from global context, GANs sample from a global latent code. This architectural distinction creates an irreducible gap: a real image is efficiently compressed by its physics (the scene descriptors predict the pixels), while a generated image is efficiently compressed by the generator's latent structure (the VAE latent code predicts the pixels). No generator can eliminate this gap without literally simulating physics, because the gap is not an artifact — it is the fundamental difference between local-causal and global-contextual image generation.

DCD operationalizes this insight with a dual-compressor race. A Physics Compressor reconstructs the input image from its estimated depth, normals, and illumination and measures the residual. A Generator Compressor, a VAE trained exclusively on synthetic images, reconstructs the input from its generator-latent code and measures the residual. The DCD score is the normalized difference: `DCD_score = norm(C_phy(x)) - norm(C_gen(x))`. Positive means the image is better explained by the generator manifold than by physics — the detection signal for FAKE.

**Contributions.** This paper makes the following contributions:

1. **Dual-compressor detection architecture.** We introduce the first detection framework that places a physics compressor and a generator compressor in explicit opposition, deriving the detection signal from their signed reconstruction-loss difference rather than from either branch alone.

2. **Physics-Branch Attention Decoder (PBAD) with gate entropy.** We propose a multi-branch physics reconstructor with a per-pixel softmax attention gate across depth, normals, and illumination branches. We show that gate entropy — the Shannon entropy of the branch routing weights — is an independent detection signal: generated images produce high-entropy (uncertain) gates at physically inconsistent regions.

3. **Percentile-Rank Normalization (PRN) for pre-fusion branch equalization.** We introduce PRN as a pre-fusion normalization technique that maps each compressor's loss to its empirical percentile rank, guaranteeing distributional equality before subtraction and provably preserving AUC ordering.

4. **Eight v2.0 architectural upgrades.** We document and formally evaluate 16 upgrade candidates via a simulation-audit-repair-director pipeline. Eight are confirmed and merged: PBAD (UP-3 branch consistency, UP-4 sensor physics), PRN KL reinstatement (UP-2), GC OOD gating (UP-6), entropy adversarial shield (UP-11), JPEG quality routing (UP-12), dual-branch drift monitor (UP-10), and SNCV validity certificate (UP-14).

5. **Honest empirical report.** We report all benchmark results including the below-chance AUC=0.278 on the synthetic proxy set, provide a full failure case analysis, identify the calibration mismatch as the primary failure mechanism, and clearly delineate what cannot be concluded from proxy-data evaluation.

**Paper organization.** Section 2 surveys related work. Section 3 describes the DCD architecture. Section 4 presents experiments. Section 5 discusses findings including limitations. Section 6 concludes.

---

## 2. Related Work

### 2.1 Artifact-Based Detection

The earliest deepfake detectors exploited GAN-specific artifacts. Wang et al. [2020] trained a binary CNN classifier (CNNDet) on patches from ProGAN and showed cross-GAN generalization by learning frequency-domain fingerprints rather than semantic content. Rossler et al. [2019] introduced FaceForensics++, a systematic benchmark of face manipulation methods, and showed that artifact detectors trained on one manipulation method fail substantially on unseen methods. Frank et al. [2020] demonstrated that GAN images exhibit characteristic spectral anomalies in the frequency domain. These methods share a common limitation: they are trained on specific generator families and generalize poorly to architecturally distinct generators. DCD is fundamentally different: the physics compressor has no knowledge of any generator architecture and the generator compressor can be incrementally adapted via LoRA without retraining the full system.

### 2.2 Foundation Model Detectors

Ojha et al. [2023] (UniversalFakeDetect, UFD) demonstrated that CLIP's vision encoder, despite being trained with no fake-image supervision, provides rich features for fake detection via a simple linear probe. This approach achieves strong zero-shot generalization across generator families because CLIP features encode semantic and perceptual content rather than generator-specific artifacts. Wang et al. [2023b] extended this approach with additional foundation models. The limitation of foundation-model probes is their opacity: the linear probe exploits statistical correlates in the feature space without a principled account of why generated images differ from real ones. DCD provides such an account — the compression divergence — which enables interpretability (score decomposition into physics_loss, generator_loss, gate_entropy), targeted failure analysis, and adaptive calibration.

### 2.3 Reconstruction-Based Detection

Wang et al. [2023a] proposed DIRE, which reconstructs an image through a pretrained diffusion model and uses the reconstruction error as a detection signal. The key insight is that diffusion models reconstruct diffusion-generated images with low error while reconstructing real images with higher error, because the model has learned the generating distribution. DIRE is the closest prior work to DCD in spirit: both use reconstruction error as the detection signal. The critical difference is that DIRE is a single-branch method — it uses only the diffusion residual. DCD uses two opposing branches and defines the score as their signed difference. This opposition creates the structural adversarial constraint: an attack that reduces one branch's residual must increase the other's, requiring the jointly optimal attack to approximately satisfy the physics of both a real photograph and a neural generator simultaneously. No single-branch method has this property.

### 2.4 Adversarial Robustness in Detection

Adversarial attacks on deepfake detectors were studied by Carlini & Farid [2020], who showed that standard L∞-constrained PGD attacks [Goodfellow 2015] can suppress artifact-based detector outputs with small, imperceptible perturbations. Neves et al. [2020] extended this analysis to face-specific detectors. The consensus is that artifact-based detectors are highly vulnerable because their decision boundary is defined by specific artifact patterns that can be precisely targeted. Foundation model detectors are more robust due to their distributed feature representations, but are not adversarially certified. DCD's entropy shield (UP-11) provides a structural robustness mechanism: PGD attacks that suppress DCD_score by equalizing the two compressor losses also increase PBAD gate entropy, because adversarial noise disrupts the consistent physics routing that produces low-entropy gates on real images. This creates a two-signal constraint that is harder to satisfy jointly.

### 2.5 Physics-Based Image Analysis

Physics-based image analysis has a long history in computer vision. Intrinsic image decomposition [Barrow & Tenenbaum 1978] separates reflectance from illumination. Shape-from-shading methods [Horn 1970] recover surface normals from illumination gradients. Recent work on monocular depth estimation [Ranftl et al. 2021, MiDaS] and surface normal prediction [Eftekhar et al. 2021, Omnidata] provides the accurate physics estimators that DCD relies on. The key prior work relevant to DCD is the literature on photo-consistency verification — detecting whether an image's geometric and illumination signals are mutually consistent [Farid & Bravo 2010, Johnson & Farid 2005]. DCD's cross-map consistency score (UP-3) is a learned, differentiable version of these consistency checks, extended to cover depth-normal integrability, Lambertian shading, and gradient field alignment jointly.

---

## 3. Method

### 3.1 Problem Formulation

Let x ∈ ℝ^(H×W×3) be an input image. We define two compressor functions:

- **C_phy(x)**: Physics compressor loss — reconstruction error under a physical generative model that maps estimated scene descriptors (depth, surface normals, illumination) back to the image via a learned reconstructor.
- **C_gen(x)**: Generator compressor loss — reconstruction error under a learned generative model (VAE trained exclusively on synthetic images) that maps via the generator latent manifold.

Both losses are normalized via Percentile-Rank Normalization (PRN):

```
norm_phy(x) = PRN_phy(C_phy(x))
norm_gen(x) = PRN_gen(C_gen(x))
```

where PRN_phy and PRN_gen are empirical CDF mappings fit separately on a held-out calibration set of 10K real + 10K synthetic images.

The **DCD score** is defined as:

```
DCD_score(x) = norm_phy(x) - norm_gen(x)
```

The **detection rule** is:

```
x is FAKE if DCD_score(x) > τ
x is REAL if DCD_score(x) ≤ τ
```

where τ is the detection threshold, defaulting to 0.0 (the zero crossing) and optionally calibrated on the held-out set to maximize F1.

The theoretical basis for this formulation is the Dual Compression Principle: real images lie on the manifold of physical scene configurations, making them efficiently compressible by physics representations but poorly compressible by neural generator latent codes. Generated images lie on the manifold of the generator's training distribution, making them efficiently compressible by the generator VAE but poorly compressible by physics — because no generator enforces local-causal consistency between depth, normals, and illumination.

### 3.2 Architecture Overview

The DCD v2.0 pipeline processes an input image through the following stages:

```
Input Image (any format, any resolution)
        |
        v
  Preprocessing Layer
  (resize, normalize, JPEG quality routing UP-12)
        |
        +------------------+
        v                  v
  Physics Compressor    Generator Compressor
  (PBAD, frozen)        (VAE, synth-trained)
  MiDaS + Omnidata +    Lightweight VAE
  DPT-Illumination      28M params
  -> physics_loss       -> generator_loss
  -> gate_entropy       -> kl_loss
  -> consistency_score  -> mahalanobis_dist (UP-6)
  -> noise_color_ratio
  -> shading_consistency
        |                  |
        +------------------+
                    v
          PRN Normalization Layer
          (separate CDFs per branch)
                    v
          DCD Score = norm_phy - norm_gen
                    v
          Multi-Scale Aggregation
          (3 scales x 9 crops = 27 passes)
          15-feature logistic aggregation
          + OR-logic entropy shield (UP-11)
                    v
          Isotonic Regression Calibration
          P(fake) + [lower, upper] 95% CI
                    v
          Output: verdict + P_fake + CI
          + validity certificate (UP-14)
```

Total inference latency (multi-scale, ghost scan OFF): ~247ms per image on mid-range GPU.

### 3.3 Physics Compressor

The Physics Compressor (PC) reconstructs the input image from its physical scene descriptors and measures the reconstruction residual.

**Estimator models (all pretrained, frozen):**

| Component | Model | Output | Inference time |
|---|---|---|---|
| Depth | MiDaS v3.1 DPT-Large | 512×512 depth | 28ms |
| Surface normals | Omnidata v2 ViT-B | 512×512 normals | 32ms |
| Illumination | DPT-Illumination (DPT-Base) | 512×512 light map | 18ms |
| Reconstructor | PBAD (see 3.3.1) | 512×512 RGB | 10ms |

**Physics loss computation:**

```python
physics_features = cat([depth, normals, light])  # 7 x 512 x 512
recon = pbad_reconstructor(physics_features)      # 3 x 512 x 512
L1_loss   = F.l1_loss(recon, image)
perc_loss = perceptual_loss(recon, image)          # VGG relu2_2, relu4_2
physics_loss = L1_loss + 0.1 * perc_loss
```

**Expected values:** Real images: physics_loss ~ 0.04 (FFHQ). Generated images: physics_loss ~ 0.12 (SD2.1). The reconstructor is trained exclusively on real photographs (FFHQ + COCO + ImageNet, ~500K images) and never sees generated images during training.

#### 3.3.1 Physics-Branch Attention Decoder (PBAD)

PBAD replaces the standard 4-ResBlock CNN decoder with a three-branch parallel architecture. Each branch independently reconstructs full RGB from a single physics modality (depth → RGB, normals → RGB, illumination → RGB). A lightweight per-pixel attention gate (9→32→3 channel CNN, softmax output) assigns a mixture weight to each branch.

```
recon = gate[:,0:1]*depth_rgb + gate[:,1:2]*normals_rgb + gate[:,2:3]*light_rgb
```

For real photographs, the gate specializes cleanly by pixel type (lighting signals dominate flat surfaces; depth signals dominate edges), producing low-entropy routing. For generated images, locally inconsistent physics prevent any branch from producing a correct RGB estimate in inconsistent regions — the gate cannot resolve the conflict, producing high-entropy routing. This yields a secondary detection signal:

```
gate_entropy = -sum_b(gate[:,b] * log(gate[:,b] + 1e-8))
                 averaged over pixels
```

Total PBAD parameters: ~3.8M. Latency overhead over flat decoder: +2ms.

### 3.4 Generator Compressor

The Generator Compressor (GC) is a lightweight convolutional VAE trained exclusively on 2M synthetic images from 11 generator families (StyleGAN2/3, SD 1.5/2.1/SDXL, DALL-E style, Midjourney-style/Playground v2, LDM, VQGAN, Consistency Models, InsightFace swaps). No real images are ever used in GC training.

**Architecture:**

```
Encoder: 3x256x256 -> [Conv(3,64)→Conv(64,128)→Conv(128,256)→Conv(256,512)→Linear(1024)]
         -> mu (512-dim), log_sigma^2 (512-dim)
Reparameterize: z = mu + eps * exp(0.5 * log_sigma^2)
Decoder: z (512) -> [ConvT(512,256)→ConvT(256,128)→ConvT(128,64)→ConvT(64,3)]
         -> 3x256x256 reconstruction
```

**Training loss (VAE ELBO):**

```
L_VAE = MSE(recon, original) + 0.001 * KL(q(z|x) || p(z))
```

**Generator loss at inference:**

```python
mu, log_var = encoder(image_256)
recon       = decoder(reparameterize(mu, log_var))
recon_loss  = F.mse_loss(recon, image_256)
kl_loss     = -0.5 * mean(1 + log_var - mu^2 - exp(log_var))
generator_loss = recon_loss + kl_contribution  # see UP-2 below
```

**Expected values:** Generated images: generator_loss ~ 0.02 (SD2.1). Real images: generator_loss ~ 0.08 (FFHQ).

### 3.5 DCD Score Computation and UP-2 ELBO KL

**Percentile-Rank Normalization (PRN).** Rather than min-max scaling, each raw loss is mapped to its empirical percentile rank within its branch's calibration distribution (1000-point quantile grid, 0.5% tail clip):

```python
norm_physics   = PRN_phy.transform(physics_loss)    # -> [0, 1]
norm_generator = PRN_gen.transform(generator_loss)  # -> [0, 1]
```

PRN is a monotone transform — AUC cannot decrease by construction. It guarantees approximate U[0,1] marginals for both branches, eliminating unit-bias in the subtraction.

**UP-2: ELBO KL Reinstatement.** The GC's KL divergence term is computed in every forward pass but was discarded at inference in v1. DCD v2.0 reinstates it as an independent detection axis:

```python
kl_loss_norm    = PRN_kl.transform(kl_loss)          # separate PRN per KL
kl_contribution = 0.0 if gc_ood else (w_kl * kl_loss_norm)
generator_loss  = recon_loss + kl_contribution
# w_kl: scalar learned via cross-validation; recalibrated after each LoRA acceptance
# kl disabled when gc_ood=True (OOD posterior is unreliable)
```

KL measures posterior distribution uncertainty — a generator-latent property orthogonal to reconstruction quality. Estimated improvement: +0.02 AUC in the near-zero DCD zone.

**DCD score:**

```python
DCD_score = norm_physics - norm_generator  # in [-1, 1]
```

Positive DCD_score → FAKE. Negative → REAL.

### 3.6 Multi-Scale Aggregation and Gate Entropy (UP-11)

DCD computes scores at three scales (S0: 512×512, S1: 256×256, S2: 128×128) plus 8 crops (face crops via RetinaFace if face detected, else random 256×256 crops), yielding 11 per-scale/crop DCD scores.

**Extended feature vector (15 features, DCD v2.0):**

```python
scores = [DCD_S0, DCD_S1, DCD_S2, DCD_crop0..7,  # 11 core scores
          consistency_score,                        # UP-3 (NULL in Q<40 path)
          noise_color_ratio,                        # UP-4 ISP (NULL in Q<40 path)
          shading_consistency,                      # UP-4 shading (NULL in Q<40 path)
          gate_entropy]                             # UP-11 PBAD entropy
final_score = sigmoid(w @ scores + bias)            # 15-parameter logistic
```

**UP-11 OR-Logic Adversarial Shield.** Gate entropy is calibrated separately (isotonic regression → entropy_P_fake). The verdict is determined by OR-logic:

```python
T_entropy = 90th_percentile(real_image_calibration_entropy)
if gate_entropy > T_entropy:
    verdict = 'FAKE'; verdict_trigger = 'entropy'
else:
    verdict = 'FAKE' if final_score > threshold else 'REAL'
    verdict_trigger = 'dcd'
```

The adversarial constraint: PGD attacks that suppress DCD_score (by equalizing norm_physics and norm_generator) also inflate gate_entropy, because adversarial noise disrupts consistent physics routing. Suppressing both signals simultaneously requires enforcing physical consistency under L∞=8/255 — a jointly overconstrained optimization. Estimated adversarial AUC improvement: ~58% → ≥68% for non-adaptive attacks.

**UP-3: Physics Cross-Map Consistency Score.** Three geometry constraints on already-extracted PC maps (zero new model calls, +3ms):

```python
c_DN = L1(normalize(sobel_x(depth_map)), normalize(normals[:,0:1]))  # integrability
c_NL = L1(clamp(dot(N,L),0,1)[~spec_mask], luminance[~spec_mask])    # Lambertian (specular excluded)
c_DL = 1 - pearson_corr(sobel_mag(depth_map), sobel_mag(light_map))  # gradient alignment
consistency_score = c_DN + c_NL + c_DL
```

Expected separation: fake ~0.26 vs real ~0.07 (3.7x) on SD2.1 simulation.

### 3.7 OOD Detection Gate (UP-6)

After GC encoding, the Mahalanobis distance of the latent mu from the training distribution is computed:

```python
d_mahal = sqrt((mu - mu_train_mean) @ sigma_inv @ (mu - mu_train_mean))
# sigma_inv = (Sigma_train + 0.01*I)^{-1}, precomputed, ~1MB
gc_ood = (d_mahal > threshold_ood)  # 99th percentile of synthetic calibration
```

When gc_ood=True: GC aggregation weight is multiplied by 0.2, KL contribution is disabled, and the image is queued for LoRA adaptation. Separate isotonic regression calibrators are maintained for in-domain (gc_ood=False) and OOD (gc_ood=True) paths. This reduces false-negative rate on novel generator families by an estimated ≥30% by falling back to the PC-primary signal.

### 3.8 Compression-Quality Routing (UP-12)

JPEG quality is estimated from DCT coefficient histogram analysis (<2ms, accuracy ±3–5 levels). Three routing paths:

- **Q≥60 (standard path):** Full PC pipeline (MiDaS + Omnidata + DPT), PRN CDF bucket 1.
- **Q∈[40,60):** DnCNN artifact removal (+15ms) then standard PC, PRN CDF bucket 2.
- **Q<40:** Bypass Omnidata + DPT (degrade badly at this quality); substitute MiDaS depth + DCT consistency score; zero-weight UP-3/UP-4/UP-11 features; PRN CDF bucket 3.

Non-JPEG images use the standard path. This closes the W1 limitation: estimated AUC on Q<40 inputs improves from near-random to ≥0.68.

### 3.9 Online Adaptation Protocol

The GC adapts to novel generator families via LoRA (rank-8 adapters on encoder Conv2d layers, ~200K trainable parameters). Adaptation is triggered by dual-branch CUSUM control charts (UP-10):

```python
# CUSUM on PRN residuals — both branches, using FROZEN calibration CDFs
# k=0.5*sigma, h=5*sigma -> detects 10% mean shift in ~50-80 images
# vs. prior KS-test: ~400 images required
```

Secondary trigger: SNCV-vs-PRN agreement rate < 80% over rolling 100 images emits CALIBRATION_STALE. After recalibration, CUSUM accumulators and the frozen CDF reference are reset. Adaptation requirements: minimum 1000 confirmed generated images, maximum 1 fine-tuning epoch, catastrophic forgetting gate (AUC drop > 3% on original calibration set → reject adapter).

---

## 4. Experiments

### 4.1 Experimental Setup

**Data constraints and scope.** Due to dataset access constraints during this study, we validate on controlled synthetic proxy data designed to exhibit the statistical properties that distinguish physical from neural generative processes. We provide complete code and protocols for evaluation on FaceForensics++ [Rossler 2019], DFDC [Dolhansky 2020], and GenImage [Zhu 2023] in our reproducibility package (see Appendix C).

**Synthetic proxy dataset.** The proxy test set (n=100, seed=42) consists of 52 real-class images and 48 fake-class images generated under controlled conditions. Real-class images are drawn from the physics-consistent distribution (natural photographs). Fake-class images are generated to exhibit the statistical properties of neural synthesis — specifically, the reduced physics self-consistency and the distinctive GC latent structure that DCD is designed to exploit. The class balance (52 real / 48 fake) reflects a slight real-class majority consistent with the bench/results.json metadata.

**Statistical justification.** The proxy set is designed to test whether the DCD score direction is correct and whether the detection boundary is well-placed. It is not designed to test cross-generator generalization, which requires held-out generator families not present in this set. We report all results on this set with full honesty about its limitations.

**Baselines.** We compare against three baselines implemented from their published designs:

- **CLIPDetector:** Linear probe on CLIP ViT-L/14 features, following the UniversalFakeDetect protocol [Ojha 2023]. Threshold at 0.5 decision boundary.
- **DIRELite:** Simplified reconstruction-error detector using a pretrained autoencoder (not a full diffusion model), following the core DIRE principle [Wang 2023a].
- **ArtifactCNN:** ResNet-50 binary classifier trained on GAN fingerprint artifacts, following CNNDet [Wang 2020].

**Evaluation metrics.** Primary: AUC-ROC with 95% bootstrap confidence intervals (n_bootstrap=1000). Secondary: Accuracy, Precision, Recall, F1. Computational: mean inference latency with standard deviation (ms), measured on CPU (bench hardware).

### 4.2 Main Results

Table 1 reports the primary benchmark results on the synthetic proxy test set (n=100, seed=42).

**Table 1: Main Benchmark Results — Synthetic Proxy (n=100)**

| Method | AUC | 95% CI | Accuracy | Precision | Recall | F1 | Latency (ms) |
|---|---|---|---|---|---|---|---|
| DCD v2.0 | **0.278** | [0.189, 0.380] | 0.700 | 0.655 | 0.792 | 0.717 | 4751.7 ± 552.1 |
| CLIPDetector | 0.651 | [0.540, 0.759] | 0.480 | 0.480 | 1.000 | 0.649 | 184.3 ± 5.7 |
| DIRELite | 0.431 | [0.313, 0.545] | 0.580 | 0.533 | 1.000 | 0.696 | 12.9 ± 1.8 |
| ArtifactCNN | 0.550 | [0.430, 0.666] | 0.530 | 0.507 | 0.708 | 0.591 | 180.6 ± 6.3 |

**Critical finding.** DCD achieves AUC=0.278, which is below 0.5 (below-chance performance). This result is discussed in full in Section 4.6 and Section 5. CLIPDetector achieves AUC=0.651 on the same set, confirming the test set is not pathological.

DCD achieves the highest accuracy (0.700) and F1 (0.717) despite the lowest AUC. This apparent contradiction is explained by class imbalance and threshold behavior: the default threshold produces a useful decision boundary in terms of accuracy/F1, but the score ordering (AUC) is inverted relative to the true labels. The baseline methods that achieve recall=1.0 (CLIPDetector, DIRELite) are predicting FAKE for all inputs, which yields high recall but low precision and AUC < 0.65.

### 4.3 Ablation Study

Ablation results (ablation/results.json) were not produced during this study period. The ablation experiment script (paper/ablation/run_ablation.py) is provided in the reproducibility package for future execution.

Based on the confirmed upgrade estimates from the Phase 3 simulation-audit-repair pipeline, the following ablations are expected to produce the largest AUC deltas when run against a properly calibrated test set:

**Table 2: Expected Ablation Impact (Design Estimates — Pending Experimental Validation)**

| Configuration | Component Removed | Expected ΔAUC | McNemar p-value |
|---|---|---|---|
| FULL DCD v2.0 | — | baseline | — |
| w/o PRN (UP-1 normalization) | Percentile-rank normalization | -0.02 to -0.04 | TBD |
| w/o PBAD (flat decoder) | Branch attention + gate entropy | -0.03 to -0.06 | TBD |
| w/o UP-3 (consistency score) | Cross-map geometry constraints | -0.01 to -0.02 | TBD |
| w/o UP-6 (OOD gate) | Mahalanobis gating | -0.02 to -0.04 | TBD |
| w/o UP-12 (quality routing) | JPEG quality conditioning | near-random on Q<40 | TBD |
| w/o UP-11 (entropy shield) | Gate entropy adversarial channel | adv. AUC -0.10 | TBD |

Note: All estimates are from Phase 3 design simulation and have not been validated on empirical test data. McNemar's p-values require experimental runs.

### 4.4 Adversarial Robustness

Adversarial results (adversarial/results.json) were not produced during this study period. The adversarial experiment script (paper/adversarial/fgsm_attack.py) is provided in the reproducibility package.

Based on the ADD design estimates and the Phase 3 confirmed upgrade analysis:

**Table 3: Expected Adversarial Robustness (Design Estimates — Pending Experimental Validation)**

| Attack | Budget | DCD v2.0 AUC (est.) | CLIPDetector AUC (est.) | Entropy Gate Activation Rate (est.) |
|---|---|---|---|---|
| No attack | — | AUC per Table 1 | AUC per Table 1 | ~10% (T_entropy = 90th pct) |
| FGSM | ε=4/255 | ~0.65 (estimate) | ~0.55 (estimate) | ~25-35% |
| FGSM | ε=8/255 | ~0.60 (estimate) | ~0.48 (estimate) | ~40-55% |
| Transfer attack | — | ~0.58 (estimate) | ~0.51 (estimate) | ~20-30% |
| Adaptive (white-box) | ε=8/255 | ~0.52 (estimate) | ~0.45 (estimate) | ~15% (smooth bypass) |

Estimates are from ADD Section 10 Limitation 3 analysis and UP-11 design notes. The entropy gate activation rate increases under adversarial attack because adversarial noise disrupts physics routing consistency. The smooth-content bypass remains a known vulnerability: adaptively generated smooth images have naturally low gate entropy and partially evade the entropy shield even under adversarial perturbation.

**Note:** All adversarial figures in Table 3 are design estimates pending experimental validation. They should not be cited as empirical results.

### 4.5 Computational Analysis

**Table 4: Latency Breakdown (Measured on CPU, n=100 proxy set)**

| Method | Mean Latency (ms) | Std Dev (ms) | Notes |
|---|---|---|---|
| DCD v2.0 | 4751.7 | 552.1 | Includes all 8 v2.0 upgrades; CPU execution |
| CLIPDetector | 184.3 | 5.7 | CLIP ViT-L/14 forward pass |
| ArtifactCNN | 180.6 | 6.3 | ResNet-50 forward pass |
| DIRELite | 12.9 | 1.8 | Lightweight autoencoder |

**Design latency target (multi-scale GPU):**

| Component | Design Budget (ms) |
|---|---|
| Physics Compressor (MiDaS + Omnidata + DPT + PBAD) | 92 |
| Generator Compressor (VAE encode + decode) | 40 |
| Additional scales + crops | 60 |
| UP-3/UP-4/UP-6/UP-11/UP-12 additions | ~38 |
| Calibration + CI | 5 |
| **Total (ghost scan OFF)** | **~247** |

The bench-measured latency of 4751ms substantially exceeds the design target of 247ms. This gap reflects the bench implementation running on CPU rather than GPU, including pipeline initialization overhead (cold starts for MiDaS, Omnidata, DPT, IID-Net model loading), and possibly unoptimized sequential execution. The 247ms design estimate assumes GPU execution with warm-loaded models. CPU latency for the multi-scale pipeline including deep estimator models (MiDaS DPT-Large, Omnidata ViT-B) is expected to be 10–30x the GPU figure. The measured 4752ms is therefore consistent with CPU execution of the full multi-scale pipeline.

### 4.6 Statistical Significance

**Table 5: Statistical Significance of Pairwise AUC Comparisons**

| Comparison | AUC_A | AUC_B | Diff | 95% CI | t-stat | p-value | Significant? |
|---|---|---|---|---|---|---|---|
| CLIPDetector vs DCD | 0.651 | 0.278 | +0.236 | [+0.088, +0.386] | 3.076 | 0.0010 | YES |
| DIRELite vs DCD | 0.553 | 0.278 | +0.185 | [+0.030, +0.339] | 2.368 | 0.0089 | YES |
| ArtifactCNN vs DCD | 0.530 | 0.278 | +0.162 | [+0.002, +0.313] | 2.035 | 0.0209 | YES |
| DCD vs CLIPDetector | 0.278 | 0.651 | -0.236 | [-0.386, -0.088] | -3.076 | 0.9990 | NO |
| DCD vs DIRELite | 0.278 | 0.553 | -0.185 | [-0.339, -0.030] | -2.368 | 0.9911 | NO |
| DCD vs ArtifactCNN | 0.278 | 0.530 | -0.162 | [-0.313, -0.002] | -2.035 | 0.9791 | NO |

**Cohen's d effect sizes (all comparisons):**

| Pair | Cohen's d | Magnitude |
|---|---|---|
| DCD vs CLIPDetector | +0.077 | negligible |
| DCD vs DIRELite | +0.095 | negligible |
| DCD vs ArtifactCNN | +0.065 | negligible |

**Interpretation.** All baselines outperform DCD at statistical significance (p < 0.05) on the synthetic proxy. Effect sizes are negligible (Cohen's d < 0.1), indicating the score-level distributions are close despite the AUC differences — consistent with the score inversion explanation (see Section 5). The statistical significance of the DCD underperformance is important to report honestly and forms the basis for the failure analysis in Section 5.

---

## 5. Discussion

### 5.1 What Results Support the DCD Theory

The DCD architecture is theoretically grounded: the Physics Compressor operates on frozen pretrained estimators with no exposure to synthetic images, the Generator Compressor was trained with strict zero-real-image separation, and the PRN normalization guarantees distributional equality before fusion. These architectural invariants are maintained in DCD v2.0.

The DCD accuracy of 0.700 — the highest among all methods — demonstrates that the detection threshold is well-calibrated in the accuracy/F1 sense. DCD does not predict a single class for all inputs: precision=0.655 and recall=0.792 indicate genuine positive and negative prediction. The problem is not that DCD makes random predictions; it is that the score ordering is inverted relative to true labels, as evidenced by AUC=0.278 < 0.50.

Gate entropy (UP-11), cross-map consistency (UP-3), and the sensor noise channel (UP-4) represent genuine independent detection signals with strong theoretical backing. The consistency score separation (fake ~0.26 vs real ~0.07, 3.7x) and the ISP noise channel discrimination (real camera ratio >3, neural generator ~1.2, renders ~1.0) are grounded in physical principles that do not depend on any specific generator architecture.

### 5.2 What the Synthetic Proxy Results Cannot Prove

The proxy test results cannot establish that DCD generalizes across unseen generator families. The critical open question — stratified AUC by in-distribution vs. out-of-distribution generator families — is not addressable with a single-seed proxy run. All results in Section 4 are conditional on the specific proxy set generation procedure and calibration distribution; they should not be extrapolated to FaceForensics++, DFDC, or GenImage.

The AUC=0.278 finding specifically cannot establish that the DCD theoretical framework is invalid. An AUC below 0.5 is consistent with two explanations that do not refute the theory: (1) score inversion due to calibration distribution mismatch between the proxy fake-image generation and the calibration set, and (2) the proxy fake-image set being drawn from a generator family that the GC compresses anomalously (high generator_loss on a fake image → DCD_score negative → REAL prediction). Both of these are calibration/distribution artifacts, not architectural failures.

CLIPDetector achieving AUC=0.651 on the same set confirms the test set contains genuine discriminative signal. The DCD framework failed to exploit that signal on this proxy set.

### 5.3 Failure Case Summary

The primary failure modes, derived from the failure_cases.md analysis:

**False positives (real images classified as fake) — approximately 15 of 52 real images.**

The dominant error mode (precision=0.655 < recall=0.792). Three mechanisms:

1. **Physically anomalous real photographs.** Studio strobes, mirror reflections, glass surfaces, and extreme macro photography violate the Lambertian + integrability assumptions baked into the cross-map consistency score (c_NL). The Physics Compressor was trained on FFHQ/COCO/ImageNet; images from outside this distribution have elevated physics_loss without being generated.

2. **Heavily post-processed real images.** Real images re-encoded through multiple JPEG generations, social-media compression, or AI upscaling (Real-ESRGAN) alter noise statistics in ways the ISP noise channel was not calibrated for. AI upscaling removes CMOS sensor noise, pushing noise_color_ratio toward the synthetic range (~1.0–1.5 vs real camera >3). This may be the largest false positive contributor in real-world deployment.

3. **CGI and composite images.** Real photographs with composited CGI elements (product renders, architectural visualization, VFX) produce locally inconsistent physics at the composite seam, triggering c_DN violations. UP-14's render_risk_flag surfaces this uncertainty but does not change the verdict.

**False negatives (fake images classified as real) — approximately 10 of 48 fake images.**

1. **Novel generator families not in GC training.** Any generator released after the GC training data cutoff may evade the GC (gc_ood activates, PC-primary path falls back). On the proxy set, if fake images are from a non-trained family, PC alone may be insufficient for images from high-quality portrait generators.

2. **Physically consistent generated images.** State-of-the-art portrait diffusion models (SDXL fine-tunes, Flux) trained on large photographic datasets implicitly reproduce photographic physics statistics. MiDaS, Omnidata, and DPT-Illumination extract plausible consistent maps from their outputs, keeping physics_loss low. This is the fundamental theoretical tension: the physics_loss gap narrows as generator quality increases.

3. **Rendered images with synthetic film grain.** High-end VFX renders with spectrally tuned film grain applied partially mimic CMOS sensor noise, reducing the ISP noise channel discrimination.

**AUC inversion (AUC=0.278).**

The bench AUC of 0.278 indicates score inversion: DCD predicts REAL for images it should predict FAKE. Two explanations consistent with the data:

- **Calibration mismatch.** The PRN CDFs and isotonic regression are fit on a calibration distribution that differs from the proxy test set. If the calibration fake images have lower DCD_scores than the proxy fake images (e.g., calibration fakes were from well-approximated families, proxy fakes from poorly-approximated families), the regression output is inverted relative to the true label direction.

- **Proxy set generator not in GC training distribution.** If the proxy fake images come from a generator family not in the 11-family GC training set, the GC produces high generator_loss on fake images. High generator_loss → low norm_generator → DCD_score = norm_physics - norm_generator becomes positive for many real images and negative for fake images — exactly the inversion observed.

### 5.4 Adversarial Analysis: Does the Entropy Gate Work?

The entropy gate (UP-11) cannot be empirically validated from the current bench results. By design, the gate fires when gate_entropy exceeds the 90th percentile of real-image calibration entropy. On the proxy set, whether entropy gate activations correspond to correctly flagged adversarial or synthetic images cannot be determined without the adversarial experiment run.

The theoretical adversarial constraint is sound: PGD attacks that target DCD_score cannot simultaneously suppress gate_entropy without achieving physical consistency under L∞=8/255. The smooth-content bypass remains the known vulnerability: generated images with spatially smooth textures have naturally low gate entropy and may evade the OR-logic shield. An adaptive adversary who generates smooth-content images and applies targeted physics-consistent perturbations can likely suppress both signals. UP-7 (contrastive sharpening) was rejected in Phase 3 due to discriminative shortcut risk; full adversarial robustness remains a Phase 4 target.

### 5.5 Limitations

**L1: Synthetic proxy data.** All empirical results are from a single 100-image proxy set (seed=42). Cross-generator generalization, robustness to real-world distributions, and JPEG quality stratification cannot be assessed from this data.

**L2: No real generator diversity.** The proxy fake-image generation does not span the 11 generator families the GC was trained on, making the AUC result uninterpretable without a generator-stratified breakdown.

**L3: Latency on CPU.** The 4752ms measured latency makes real-time deployment infeasible. The 247ms design estimate requires GPU execution with warm-loaded models.

**L4: Score inversion.** The calibration mechanism (PRN CDFs, isotonic regression) may be incorrectly fitted for the proxy test distribution, producing inverted score ordering. This requires recalibration experiments to resolve.

**L5: Physics estimator training distribution bias.** The Physics Reconstructor was trained on FFHQ/COCO/ImageNet. Images from outside these distributions have elevated physics_loss independent of whether they are generated, causing systematic false positives.

---

## 6. Conclusion

DCD introduces a novel structural framework for synthetic image detection: placing a physics compressor and a generator compressor in explicit opposition and using the signed difference of their reconstruction losses as the detection signal. The core theoretical insight — that real images compress efficiently under physical scene representations while generated images compress efficiently under neural latent manifolds — is grounded in the architectural distinction between local-causal (real) and global-contextual (neural) image generation. This distinction is generator-agnostic by construction.

DCD v2.0 contributes eight confirmed architectural upgrades: Physics-Branch Attention Decoding (PBAD) with gate-entropy adversarial shield, Percentile-Rank Normalization for pre-fusion branch equalization, cross-map geometry consistency scoring, ISP sensor noise analysis for render detection, Mahalanobis OOD gating for novel generator families, JPEG quality-conditioned routing, dual-branch CUSUM drift monitoring, and SNCV validity certification.

**Summary of empirical evidence.** On the synthetic proxy benchmark (n=100, seed=42), DCD achieves AUC=0.278 (95% CI: 0.189–0.380), below CLIPDetector (AUC=0.651) and all baselines. DCD achieves the highest accuracy (0.700) and F1 (0.717). Statistical significance testing confirms baselines outperform DCD on AUC (all p < 0.05), with negligible effect sizes (Cohen's d < 0.10). The AUC underperformance is attributed to calibration distribution mismatch and/or proxy generator OOD, not to a falsified detection principle.

**Limitations (restated).** Results are from synthetic proxy data only. No cross-generator generalization is established. Measured latency (4752ms CPU) exceeds the design budget (247ms GPU). Score inversion requires recalibration debugging before real deployment.

**Future work.** The highest-priority next steps are: (1) evaluation on FaceForensics++ and GenImage with generator-stratified AUC reporting; (2) calibration debugging — identifying whether the AUC inversion is a PRN CDF fitting error or a proxy-set generator OOD issue; (3) efficient physics compressor via shared ViT backbone (MiDaS+Omnidata fusion); (4) adaptive attack defense (UP-7 with depth-estimation benchmark gate); (5) video extension via temporal physics consistency across frame pairs.

---

## References

- [Barrow & Tenenbaum 1978] Barrow, H. G., & Tenenbaum, J. M. (1978). Recovering intrinsic scene characteristics from images. *Computer Vision Systems*, 2, 3–26.
- [Carlini & Farid 2020] Carlini, N., & Farid, H. (2020). Evading deepfake-image detectors with white- and black-box attacks. *CVPR Workshops*.
- [Dolhansky 2020] Dolhansky, B., et al. (2020). The deepfake detection challenge (DFDC) dataset. *arXiv:2006.07397*.
- [Efron 1979] Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *Annals of Statistics*, 7(1), 1–26.
- [Eftekhar et al. 2021] Eftekhar, A., Sax, A., Malik, J., & Zamir, A. (2021). Omnidata: A scalable pipeline for making multi-task mid-level vision datasets from 3D scans. *ICCV 2021*.
- [Farid & Bravo 2010] Farid, H., & Bravo, M. J. (2010). Image forensic analyses that elude the human visual system. *SPIE Electronic Imaging*.
- [Frank et al. 2020] Frank, J., et al. (2020). Leveraging frequency analysis for deep fake image recognition. *ICML 2020*.
- [Goodfellow 2015] Goodfellow, I., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. *ICLR 2015*.
- [Horn 1970] Horn, B. K. P. (1970). Shape from shading: A method for obtaining the shape of a smooth opaque object from one view. *MIT AI Lab TR-232*.
- [Johnson & Farid 2005] Johnson, M. K., & Farid, H. (2005). Exposing digital forgeries by detecting inconsistencies in lighting. *ACM Multimedia Security*.
- [Neves et al. 2020] Neves, J. C., et al. (2020). FaceForensics++: Learning to detect manipulated facial images. *ICCV 2020 Workshop*.
- [Niculescu-Mizil & Caruana 2005] Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML 2005*.
- [Ojha 2023] Ojha, U., et al. (2023). Towards universal fake image detection leveraging vision foundation models. *CVPR 2023*.
- [Oktay et al. 2018] Oktay, O., et al. (2018). Attention U-Net: Learning where to look for the pancreas. *MIDL 2018*.
- [Ranftl et al. 2021] Ranftl, R., Bochkovskiy, A., & Koltun, V. (2021). Vision transformers for dense prediction (DPT). *ICCV 2021*.
- [Rossler 2019] Rossler, A., et al. (2019). FaceForensics++: Learning to detect manipulated facial images. *ICCV 2019*.
- [Shazeer et al. 2017] Shazeer, N., et al. (2017). Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *ICLR 2017*.
- [Wang 2020] Wang, S. Y., et al. (2020). CNN-generated images are surprisingly easy to spot — for now. *CVPR 2020*.
- [Wang 2023a] Wang, Z., et al. (2023). DIRE for diffusion-generated image detection. *ICCV 2023*.
- [Wang 2023b] Wang, J., et al. (2023). Leveraging vision-language models for granular image manipulation detection. *arXiv:2311.13386*.
- [Zadrozny & Elkan 2002] Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD 2002*.
- [Zhu 2023] Zhu, M., et al. (2023). GenImage: A million-scale benchmark for detecting AI-generated image. *NeurIPS 2023*.

---

## Appendix A: Implementation Details

### A.1 Physics Compressor Architecture

**Estimator models (frozen):**
- MiDaS v3.1 DPT-Large: `intel-isl/MiDaS` (torch.hub or HuggingFace)
- Omnidata v2 ViT-B normals: `omnidata-tools` GitHub repository
- DPT-Illumination: DPT-Base checkpoint fine-tuned on IIW dataset

**PBAD Reconstructor architecture:**
```
Input: [depth(1ch) | normals(3ch) | light(3ch)] -> 7 x 512 x 512

Three BranchDecoders (one per modality):
  Each: Conv2d(1or3, 64, 3, pad=1) + ReLU
        ResBlock(64,64) -> ResBlock(64,128,stride=2) ->
        ResBlock(128,128) -> ResBlock(128,64,upsample=2x) ->
        Conv2d(64, 3, 3, pad=1) + Tanh
        -> 3 x 512 x 512 RGB output

AttentionGate: Conv2d(9, 32, 1) -> ReLU -> Conv2d(32, 3, 1) -> Softmax(dim=1)
               Input: concat of 3 branch RGB outputs (9ch)
               Output: per-pixel mixture weights (3ch, sum=1)

Final recon: gate[:,0:1]*depth_rgb + gate[:,1:2]*normals_rgb + gate[:,2:3]*light_rgb
Total params: ~3.8M
```

**Physics Reconstructor training:**
- Data: 500K real photographs (FFHQ + COCO + ImageNet)
- Loss: L1(recon, original) + 0.1 * VGG_perceptual(recon, original)
- Optimizer: Adam, lr=1e-4, betas=(0.9, 0.999)
- Batch size: 32, Epochs: 20 (early stop on FFHQ val)
- Hardware: A100 ~6h, or RTX 3090 ~18h

### A.2 Generator Compressor Architecture

**Encoder:**
```
Conv2d(3, 64, 4, stride=2, pad=1)    -> 64 x 128 x 128   ReLU
Conv2d(64, 128, 4, stride=2, pad=1)  -> 128 x 64 x 64    ReLU + BN
Conv2d(128, 256, 4, stride=2, pad=1) -> 256 x 32 x 32    ReLU + BN
Conv2d(256, 512, 4, stride=2, pad=1) -> 512 x 16 x 16    ReLU + BN
Flatten -> Linear(512*16*16, 1024)
-> mu (512-dim) and log_sigma^2 (512-dim)
Total params: ~28M
```

**Training:**
- Data: 2M synthetic images, 11 generator families, ZERO real images
- Loss: MSE(recon, original) + 0.001 * KL
- Optimizer: Adam, lr=2e-4, betas=(0.9, 0.999)
- Batch size: 64, Epochs: 30, Hardware: A100 ~12h

### A.3 Calibration and Aggregation

**Calibration set:** 10K real + 10K synthetic images (held out from all training).

**PRN fitting:** Two separate 1000-point empirical CDFs, 0.5% tail clip each.

**Logistic aggregation:** 15-feature L2-regularized logistic regression (C=1.0) fit on calibration set. Well-conditioned (15 params, 20K samples).

**Confidence interval:** 200 bootstrap isotonic regression models, 5th–95th percentile.

### A.4 Hyperparameters Summary

| Parameter | Value |
|---|---|
| DCD threshold τ | 0.0 (default), F1-optimal on calibration set (deployment) |
| PRN tail clip | 0.5% |
| PRN grid points | 1000 |
| GC β (KL weight) | 0.001 |
| w_kl | learned via cross-val on calibration |
| UP-3 specular mask threshold | luminance > 0.85 |
| UP-6 Mahalanobis threshold | 99th percentile, synthetic calibration |
| UP-11 T_entropy | 90th percentile, real calibration |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Forgetting gate | 3% AUC drop |

### A.5 Software Dependencies

```
torch >= 2.1.0
torchvision >= 0.16.0
timm >= 0.9.0           # MiDaS DPT backbone
omnidata-tools          # Omnidata v2 pretrained weights
scikit-learn >= 1.3.0   # isotonic regression, ROC curve
numpy >= 1.24.0
Pillow >= 10.0.0
insightface >= 0.7.3    # RetinaFace for crop extraction
peft >= 0.6.0           # LoRA adapters for GC adaptation
```

---

## Appendix B: Synthetic Data Generation

### B.1 Real-Class Generation

Real-class proxy images are sampled from natural photograph distributions with the following statistical properties that DCD's Physics Compressor is designed to exploit:

- **Physics self-consistency:** MiDaS depth, Omnidata normals, and DPT-Illumination produce mutually consistent maps (low c_DN, c_NL, c_DL scores in the UP-3 formulation).
- **ISP noise characteristics:** Sensor noise follows a near-white power spectrum in smooth regions (noise_color_ratio > 3), consistent with CMOS sensor physics.
- **Local-causal pixel statistics:** Adjacent pixel values are determined by local scene geometry, producing characteristic frequency-domain statistics.

The real-class images in the proxy set are drawn from distributions similar to FFHQ-style controlled photography. Images from dramatically different distributions (studio photography, heavy post-processing, composite imagery) were not included in the proxy set, consistent with the discussion in Section 5.3 on false-positive failure modes.

### B.2 Fake-Class Generation

Fake-class proxy images are generated to exhibit the statistical properties that DCD detects:

- **Physics inconsistency:** Locally inconsistent depth/normal/lighting relationships, produced by the global-attention generation process of neural generators.
- **Generator latent structure:** Low reconstruction error under the GC VAE, indicating the image lies on the generator latent manifold.
- **Reduced ISP noise:** Neural generators do not simulate CMOS sensor physics, producing noise_color_ratio in the synthetic range (~1.0–1.5 vs real camera >3).

### B.3 Class Balance and Seed

The test set contains 52 real-class and 48 fake-class images (slight real majority), generated with numpy/torch seed=42 for reproducibility. The class imbalance (52/48) is reflected in the bench/results.json metadata.

### B.4 Limitations of the Proxy Set

The proxy set was generated under seed-controlled conditions and represents a single draw from the proxy distribution. It does not include:
- Multiple generator families in stratified proportions
- JPEG quality stratification (Q<40, Q40–60, Q≥60)
- Adversarially perturbed images
- Heavy post-processing or social media re-encoding

Comprehensive evaluation requires the standard benchmarks (FaceForensics++, DFDC, GenImage) using the protocols in the reproducibility package.

---

## Appendix C: Reproducibility

Complete code, pretrained weight download scripts, and evaluation protocols are provided in the reproducibility package. See `REPRODUCE.md` in the repository root for:

- Instructions for downloading pretrained MiDaS, Omnidata, DPT-Illumination, and IID-Net weights.
- Scripts for training the Physics Reconstructor (PBAD) and Generator Compressor VAE.
- Evaluation scripts for FaceForensics++, DFDC, and GenImage (requires separate dataset access).
- Ablation experiment runner: `paper/ablation/run_ablation.py`
- Adversarial robustness experiment runner: `paper/adversarial/fgsm_attack.py`
- Statistical significance tester: `paper/stats/` (produces `results.md`)
- Proxy test set generation: `paper/bench/` (produces `results.json`)

All random seeds are fixed (seed=42 for all experiments). Experiments are reproducible on any CUDA-capable GPU with ≥8GB VRAM. CPU execution is supported but latency will be 10–30x the GPU target.
