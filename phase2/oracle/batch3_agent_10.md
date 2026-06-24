# Oracle Report — Batch 3, Agent 10: PARADIGM CHALLENGER
# IDs: B3A10-1 through B3A10-6
# Date: 2026-06-24
# Role: Challenge hidden implementation assumptions of DCD

---

## B3A10-1 — A1: Reconstruction Loss as Proxy for "Explains an Image"
**Impact: 8/10**

**Assumption challenged:** L1 + perceptual loss correctly measures how well the physics compressor explains an image.

**What it implies if wrong:**
Pixel-space reconstruction loss conflates two failure modes that have opposite detection value. Mode A: the physics estimators produce wrong features (depth/normals/lighting are hallucinated or noisy) — the reconstructor then faithfully reconstructs FROM those wrong features, yielding low reconstruction loss but catching nothing. Mode B: the estimators are correct but the reconstructor fails to decode — this yields high loss but for the wrong reason (reconstructor capacity, not physics inconsistency). The current loss cannot distinguish these. A generated image with consistent-looking but physically wrong local texture (e.g., a face with plausible-looking but physically impossible subsurface scattering) could pass with low physics_loss not because physics is consistent but because the reconstructor has learned to fill in the gaps.

**Specific upgrade — B3A10-1-FIX:**
Replace or augment physics_loss with a **physics-feature self-consistency score** computed entirely in feature space before reconstruction. Concretely: after extracting depth D, normals N, and lighting L, compute three cross-branch consistency checks:
1. `consistency_DN`: dot product of normal N with the gradient of depth D (real surfaces satisfy the integrability constraint — normals should be proportional to the depth gradient)
2. `consistency_NL`: rendered shading from N under L vs. observed luminance (Lambertian check)
3. `consistency_DL`: shadow feasibility — shadow regions identified by DPT-Illumination should align with depth-based occlusion from MiDaS

These three scalars form a `physics_consistency_vector`. Their mean is a **latent-space physics consistency score** that requires zero reconstruction. Generated images violate these geometric identities at statistically higher rates than real photographs. This replaces or supplements physics_loss at low computational cost (vector dot products, no decoder forward pass needed for the consistency signal). Reconstruction loss is retained for its existing role but demoted to a secondary signal.

---

## B3A10-2 — A2: Single Physics Compressor Handles All Image Types
**Impact: 8/10**

**Assumption challenged:** One MiDaS + Omnidata + DPT pipeline applies uniformly to faces, landscapes, product photos, abstract art, and text images.

**What it implies if wrong:**
Physics estimators are trained on specific data distributions. MiDaS is strong on outdoor/indoor scenes with clear depth cues. Omnidata normals are calibrated for smooth object surfaces. DPT-Illumination assumes a dominant directional light source. A portrait against a white studio background has no depth parallax cues — MiDaS output will be flat/noisy. A product photo on a reflective surface violates Lambertian assumptions in DPT-Illumination. A macro shot of fabric has normals that are below the estimator's spatial frequency response. In each of these cases, the physics estimators fail on REAL images, inflating physics_loss for real images and compressing the DCD score toward zero — producing false positives (real images scored as fake). More critically, a GAN trained on the same narrow subdomain (e.g., product photos) will also confuse the physics estimators, but in a different way that may accidentally reduce physics_loss, mimicking a real image signature.

**Specific upgrade — B3A10-2-FIX:**
Add a **routing classifier** (lightweight ResNet-18, ~5ms) that categorizes each image into one of 4 physics regimes: (A) face/portrait, (B) outdoor scene, (C) indoor/studio, (D) object/product. Each regime gets its own **calibration statistics** for physics_loss (separate cal_min, cal_max, or PRN CDFs). The normalizer is regime-conditioned: `norm_physics = normalizer_regime[r].physics(physics_loss)`. This does not require training separate estimators — only separate normalization curves per regime. The regime classifier is trained on a 50K image subset labeled by scene type (ImageNet scene categories suffice). Cost: +5ms routing + 4x calibration storage. Expected benefit: reduction in false positive rate on non-face domains, where current calibration is calibrated primarily on face datasets (FFHQ dominates the 500K training set).

---

## B3A10-3 — A3: GC VAE Generalizes to Novel Generator Architectures
**Impact: 9/10**

**Assumption challenged:** A VAE trained on 2M images from 11 known generator families will generalize to new generator architectures as OOD inputs.

**What it implies if wrong:**
This is the most structurally dangerous assumption. A VAE trained to minimize MSE reconstruction on a distribution learns the MEAN of that distribution — it builds a latent manifold that is the centroid of all 11 training generators. A novel generator (e.g., a flow-matching architecture like Stable Diffusion 3, a consistency distillation model, or a next-token-prediction image model like LlamaGen) produces images that live in a different region of the latent manifold. The VAE's encoder cannot efficiently encode them — not because they are "fake in a detectable way" but simply because they are OOD from the training distribution. This means generator_loss will be HIGH for the novel generator, not low. The DCD score will therefore be NEGATIVE (real prediction) for a generated image — a systematic false negative on every new generator architecture released after the training cutoff.

This is not a marginal concern. The GAN-to-diffusion transition already demonstrated this: a detector trained on GANs fails on diffusion models. The same transition is happening continuously. The LoRA online adaptation mitigates this only after 1000 labeled examples are collected — meaning there is a structural detection gap for every new generator from day zero until the adaptation fires.

**Specific upgrade — B3A10-3-FIX:**
Invert the GC's role for unknown architectures via an **OOD detector gate**. Before the GC branch scores the image, run a lightweight OOD test: compute the Mahalanobis distance from the encoded mu to the training distribution's class-conditional Gaussian (stored as a covariance matrix per generator family in the training set). If Mahalanobis distance exceeds a threshold (set at 99th percentile of training distribution), flag the image as `gc_ood=True`. For OOD images, the GC branch is DOWN-WEIGHTED in the multi-scale aggregation (its weight in `w @ scores` is multiplied by 0.2). Detection then falls back primarily to the PC branch, which is frozen and architecture-agnostic. This converts the systematic false negative into a high-uncertainty verdict (wide CI) rather than a confident wrong answer. Separately, `gc_ood=True` images are automatically queued for the LoRA adaptation pipeline, accelerating the coverage timeline.

---

## B3A10-4 — A4: DCD Score Is Reliable When Both Losses Are High
**Impact: 7/10**

**Assumption challenged:** When both physics_loss and generator_loss are high, the DCD score (their normalized difference) carries signal.

**What it implies if wrong:**
When both compressors fail (both losses in the upper quartile of their respective distributions), the DCD score is the difference of two noisy high-variance measurements. The signal-to-noise ratio collapses. A real image that is highly ambiguous to the physics compressor (e.g., a phone photo of a painting — physically inconsistent because it's photographing a flat 2D artifact that simulates 3D) and ambiguous to the GC (not matching any training generator family) will produce a score near zero with wide bootstrap CI. More problematically, the isotonic regression calibration will map this near-zero score to P(fake) ≈ 0.5 — not a low-confidence answer but a structurally uninformative one dressed up as moderate confidence.

**Specific upgrade — B3A10-4-FIX:**
Add a **joint-high suppression gate** to the output schema. Compute `loss_regime = (norm_physics > 0.7) AND (norm_generator > 0.7)`. When this flag is set, override the CI lower bound to 0.35 and upper bound to 0.65 regardless of isotonic regression output, and set a new output field `verdict_quality: "LOW"` (vs. the default `"HIGH"`). This is not a detection change — the score is still passed through — but it prevents false confidence reporting on the ambiguous quadrant. Additionally, gate entropy from PBAD (the `branch_diagnostics()` signal already built in) should be used as a tiebreaker in the joint-high regime: high gate entropy in the joint-high regime is a stronger fake indicator than the DCD score itself, because entropy measures internal physics inconsistency rather than the compressor race outcome.

---

## B3A10-5 — A5: Physics Compressor and Generator Compressor Are Orthogonal
**Impact: 9/10**

**Assumption challenged:** The two compressor branches measure independent signals, making their difference a clean discriminator.

**What it implies if wrong:**
If the two branches share representations, their losses will be correlated — and the DCD score (their difference) will have higher variance and lower range than expected. Concretely: both the PC and the GC use deep convolutional features internally. MiDaS and Omnidata are ViT-based — they encode semantic and textural information as part of their depth/normal estimation. The GC VAE encoder also captures texture and semantic content. For images where texture is the dominant cue (close-up portraits, product shots), both branches may respond to the same underlying signal. This means physics_loss and generator_loss will move together for some image types, and their difference will be near zero not because the image is ambiguous but because both branches are measuring the same thing.

The PRN normalization (already promoted) partially mitigates this by equalizing each branch's range independently. But it does not address co-movement — if physics_loss goes up by 0.1 when the image is blurry, and generator_loss also goes up by 0.08, the normalized difference is still near zero.

**Specific upgrade — B3A10-5-FIX:**
Add a **branch decorrelation audit** step during calibration. On the 20K calibration set, compute the Pearson correlation between physics_loss and generator_loss across all image types, segmented by regime (face/scene/product). Report this as `branch_correlation_by_regime`. If correlation exceeds 0.5 for any regime (indicating the branches are not orthogonal for that regime), apply a **decorrelation correction** to the DCD score for that regime: project the (norm_physics, norm_generator) vector onto the principal axis of their difference distribution (the direction of maximum discriminability), rather than using a simple subtraction. This is a 2D linear projection learned on the calibration set per regime — 2 parameters per regime, no overfitting risk. The effect is equivalent to whitening the two-branch space before computing the score.

---

## B3A10-6 — A6: Multi-Scale Learned Weights Are Stable
**Impact: 7/10**

**Assumption challenged:** 11-dimensional logistic regression weights learned on the 20K calibration set generalize to deployment and do not overfit to the specific generator families in calibration.

**What it implies if wrong:**
The 11 scale/crop weights are fit on the calibration set which contains specific generator families (StyleGAN, SD, SDXL, etc.). If face crops systematically score higher for StyleGAN (which is face-focused) and scene crops score higher for SD (which is scene-diverse), the learned weights will implicitly encode generator-family priors. When a new generator (e.g., a video-frame extractor or a specialized architecture) arrives, its scale/crop score pattern may differ from all calibration generators. The logistic weights may amplify the wrong scales. Worse: the 11-weight vector can be decomposed as w = w_signal + w_generator_bias; the generator_bias component inflates certain crop scores for specific generator patterns, mimicking a detection signal that is actually a generator-family artifact.

**Specific upgrade — B3A10-6-FIX:**
Replace the single 11-weight logistic aggregator with **adversarially-regularized aggregation**. During the weight learning phase, hold out one generator family at a time (leave-one-generator-out cross-validation across the 11 families). For each holdout, compute the weight vector that maximizes AUC on the other 10 families. The final deployed weight vector is the **min-norm consensus**: the projection of the average weight vector onto the subspace where all 11 holdout-group AUCs remain above a floor (e.g., 0.80). This prevents any single generator family from dominating the weight vector. Computationally cheap — 11 logistic regression fits on 20K examples each, <1 minute total. Additionally, add L2/Lasso regularization to the weight fit (the current design notes L2 regularization but does not specify a coefficient) — set lambda via 5-fold CV on the calibration set to prevent the 12-parameter model from overfitting to generator-specific crop patterns.

---

## MOST PARADIGM-SHIFTING INSIGHT

**B3A10-3 (A3 — GC Generalization) + B3A10-5 (A5 — Branch Orthogonality) combined.**

The most structurally important challenge is this: **the DCD architecture assumes the GC branch is a reliable "generator detector" that fails on real images. But for novel generator architectures (post-training-cutoff), the GC branch fails on BOTH real AND generated images — making it not just unreliable but actively harmful (it systematically votes REAL for novel fakes).** This is not an edge case. Every new generator release creates a window of systematic false negatives.

The paradigm shift: **the GC branch should be treated as a coverage-bounded specialist, not a universal detector.** The architecture should be redesigned so that when the GC branch is operating OOD (Mahalanobis gate fires), the system routes to a PC-primary mode where the physics consistency checks (B3A10-1-FIX: depth-normal integrability, shading consistency, shadow-occlusion alignment) carry the full detection weight. These physics checks are architecture-agnostic — no generator, no matter how novel, can produce an image that simultaneously satisfies the integrability constraint between depth gradients and surface normals, Lambertian shading consistency, and shadow-occlusion alignment — because these are constraints of the physical world, not learned from any training distribution.

**Implication for Phase 2:** The PC branch needs to be upgraded from a reconstruction-loss-only signal to a full physics-constraint-satisfaction evaluator. The three geometric consistency scalars (consistency_DN, consistency_NL, consistency_DL from B3A10-1-FIX) should be computed regardless of reconstruction, so the system has a generator-agnostic detection signal that cannot be OOD in the same way the GC can. This is the architectural change that converts DCD from "works until the next generator release" to "structurally robust against unknown generators."
