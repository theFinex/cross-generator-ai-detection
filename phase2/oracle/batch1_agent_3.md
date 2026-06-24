# Oracle Agent 3 — First Principles & Historian
# Batch 1 | IDs: B1A3-1 through B1A3-6
# Date: 2026-06-24

---

## MOST RADICAL FIRST-PRINCIPLES INSIGHT (Executive Summary)

DCD is not doing classification. It is doing **model selection under the Bayesian framework** — choosing between two generative hypotheses (H_phys: "this image was produced by physical reality" vs. H_gen: "this image was produced by a neural generator"). The current implementation computes proxy losses and subtracts them, which is a coarse approximation of the **log Bayes factor** ln[P(x | H_phys) / P(x | H_gen)]. The correct quantity is not a loss difference but a **likelihood ratio under the actual learned distributions**. This reframing unlocks model-selection theory (AIC, BIC, Bayesian evidence) as a direct improvement path — and reveals that the current normalization step is attempting to approximate what a proper log-likelihood computation would give automatically.

---

## B1A3-1: Log-Likelihood Ratio Scoring (Replaces Loss Subtraction)

**First Principles Basis:**
DCD_score = norm_physics - norm_generator is a proxy for:
  ln[P(x | H_phys)] - ln[P(x | H_gen)] = ln[P(x | H_phys) / P(x | H_gen)]

This is the **log Bayes factor** — the statistically optimal quantity for binary model selection when comparing two generative hypotheses. The current implementation:
- Uses L1 + perceptual for the physics branch (not a log-likelihood under any known distribution)
- Uses MSE for the generator branch (implicitly assumes Gaussian pixel distribution, which is known to be wrong for natural images)
- Applies post-hoc PRN normalization to compensate for the unit mismatch — which only works if the CDF shapes happen to align

**The Upgrade:**
Replace both loss terms with proper log-likelihood estimates under the respective learned distributions.

For the Generator Compressor (VAE), the ELBO already provides a tractable lower bound on log P(x | H_gen):
```
log P(x | H_gen) >= -L_recon(x) - KL(q(z|x) || p(z))   [ELBO]
```
The current implementation discards the KL term at inference (`generator_loss = recon_loss`). This is wrong from a model-selection perspective — the KL term measures how far the image's posterior is from the prior, which is a direct signal of how well the generator's learned prior explains the image.

For the Physics Compressor, the L1 loss corresponds to a Laplacian pixel likelihood. The perceptual term has no clean probabilistic interpretation. Replace with:
```
log P(x | H_phys) = -L_laplacian(recon, x) = -sum |recon_i - x_i| / scale
```
where `scale` is estimated from the residual distribution on the calibration set.

**New DCD Score:**
```python
log_p_phys = -physics_laplacian_nll(recon, image)   # negative log-likelihood
log_p_gen  = vae_elbo(image)                         # ELBO lower bound (negative)

DCD_score = log_p_gen - log_p_phys   # positive = fake (generator fits better)
```

Note sign convention: when log_p_gen > log_p_phys, the generator hypothesis is more likely — image is FAKE. This matches existing polarity with reversed sign convention.

**PRN normalization becomes optional** — both quantities are in the same units (nats), so no unit-mismatch correction is needed. PRN can still be applied for threshold stability but is no longer load-bearing.

**Why this is better than loss subtraction:**
- The KL term in the ELBO provides a free detection signal: generated images have posteriors close to the prior (the VAE was trained on them), real images have high-KL posteriors — this is a separate axis of discriminability that the current design throws away.
- Under the log-likelihood framing, the Neyman-Pearson lemma guarantees this is the **most powerful** test statistic for a given false-positive rate, subject to the model assumptions.

**Expected delta:** +0.03 to +0.06 AUC from KL recovery alone; +0.01 to +0.02 additional from replacing perceptual loss with calibrated Laplacian NLL.

**Implementation risk:** LOW. The ELBO is already computed during GC forward pass — KL is discarded at inference line 259. Re-enabling it requires one line change and re-calibrating the normalization constants.

---

## B1A3-2: Penalized Model Comparison via BIC (Complexity-Adjusted DCD Score)

**First Principles Basis:**
The current DCD score compares reconstruction quality but ignores **model complexity**. The physics compressor is a fixed-capacity decoder (~1.2M or ~3.8M params with PBAD). The generator compressor VAE has 28M parameters and a 512-dimensional latent space. A more complex model will always achieve lower reconstruction loss on in-distribution data — the score is systematically biased toward the generator compressor on images where both models are roughly equally good (the near-zero DCD zone that causes missed detections).

The Bayesian Information Criterion corrects for this:
```
BIC = -2 * log_likelihood + k * ln(n)
```
where k = effective degrees of freedom used to compress the image, n = number of pixels.

For the GC branch, `k_gen` = effective dimensionality of the latent representation = the sum of (1 - KL_i / log(sigma_prior)), i.e., the number of latent dimensions actually used (not collapsed to the prior). This is directly computable from the per-dimension KL terms.

For the PC branch, `k_phys` = number of channels × spatial resolution of the bottleneck representation (7 channels × 512×512 = ~1.8M for the raw physics features; effectively compressed by the depth estimator's spatial smoothness).

**BIC-adjusted DCD:**
```python
k_gen  = active_latent_dims(mu, log_var)   # sum of bits per latent dim used
k_phys = physics_feature_complexity(depth, normals, light)  # spatial entropy

n = H * W   # pixel count

BIC_gen  = -2 * log_p_gen  + k_gen  * ln(n)
BIC_phys = -2 * log_p_phys + k_phys * ln(n)

DCD_BIC = BIC_phys - BIC_gen   # positive = fake (generator's penalized fit is still better)
```

**Key insight:** Generated images that fool the basic DCD score by having plausible physics (e.g., photorealistic renders, or high-quality diffusion outputs) will also have **low active latent dimensionality** in the GC — the GC compresses them efficiently using few latent dimensions. Real images require more active dimensions to encode their causal complexity. The BIC penalty term captures this.

**Expected delta:** +0.02 to +0.05 AUC specifically on the hard near-zero DCD zone (photorealistic renders, high-quality diffusion).

**Implementation risk:** LOW. `active_latent_dims` is a one-line sum over the per-dimension KL vector, already computed in the ELBO.

---

## B1A3-3: JPEG Ghost Analog — Re-Compression Residual Divergence

**Historian Basis:**
JPEG ghost analysis (Farid 2009, popularized by Krawetz) detects image splicing by observing that different image regions have different "native" JPEG quality levels. When you re-save at a sweep of quality levels Q=10..95 and compare the residual (|re-saved - original|), authentic regions produce a smooth U-shaped residual curve with a minimum at the original quality level. Spliced regions, saved at a different quality, show a minimum at a different Q — the "ghost."

**The Structural Analog for DCD:**
The JPEG ghost insight is: **every image has a native compressor, and the residual is minimized when you use the right one.** This is mathematically identical to the DCD core claim, but JPEG ghost exploits a measurable compressor sweep rather than a dual fixed compressor.

**Upgrade: DCD Ghost Analysis**
Instead of a single GC VAE, train a small family of GC models at different capacity points (latent dim 64, 128, 256, 512) and plot the generator_loss vs. latent_capacity curve. For generated images, this curve has a minimum at the capacity level that matches the generator's native compression ratio. For real images, the curve monotonically decreases (more capacity always helps — there is no "native" neural compression ratio).

```python
ghost_curve = [gc_vae[d].recon_loss(image) for d in [64, 128, 256, 512]]

# Fake: curve has interior minimum (minimum at native generator capacity)
# Real: curve is monotonically decreasing (no interior minimum)

has_interior_min = ghost_curve[1] < ghost_curve[0] and ghost_curve[1] < ghost_curve[2]
ghost_score = min(ghost_curve) / ghost_curve[-1]   # low = strong ghost (fake signal)
```

**Why this is powerful:**
- Generator-agnostic by construction: each generator architecture has a characteristic native compression capacity. The DCD ghost curve will find the minimum regardless of which generator family produced the image.
- The monotonicity test is a **nonparametric structural signal** — it does not depend on any calibration constants and does not require normalization. It is either True or False.
- Computationally cheap: the four GC VAEs share all but the final latent linear layers. Inference cost: ~4× the current GC cost = +60ms. Within multi-scale budget.

**Expected delta:** +0.04 to +0.08 AUC on cross-generator generalization, particularly on generators not seen during GC training.

**Implementation risk:** MEDIUM. Requires training 3 additional GC VAEs at reduced latent dimensions. Training cost: ~3× the current GC training run (~36h total on A100).

---

## B1A3-4: Double-JPEG Detection Logic Applied to Generator Fingerprints

**Historian Basis:**
Double-JPEG detection (Bianchi & Piva 2012, Amerini et al.) exploits the fact that re-saving a JPEG at the same quality level leaves a distinctive periodicity in the DCT coefficient histogram — the quantization tables either align (single save) or produce a characteristic mismatch pattern (double save). The key insight: **quantization table mismatch is a model-selection test** — you ask "which quantization table generated these DCT coefficients?" and the answer is detectable in the distribution of quantization residuals.

**The Structural Analog for DCD:**
Every neural generator has a characteristic "quantization table" in latent space — the covariance structure of its latent codes. StyleGAN's latent space is approximately Gaussian with specific per-layer covariance. Diffusion models produce latent codes clustered around the score function's trajectory. These are measurable spectral fingerprints.

**Upgrade: Latent Covariance Mismatch Score**
During GC inference, the encoder produces (mu, log_var). For images generated by the same family the GC was trained on, the aggregate covariance of mu vectors matches the GC's learned prior. For real images or out-of-distribution generators, there is a **covariance mismatch** analogous to the JPEG quantization table mismatch.

```python
mu, log_var = gc_encoder(image)

# Mahalanobis distance from GC's learned prior mean/covariance
# (computed on calibration set, stored as fixed covariance matrix)
latent_mahal = mahalanobis(mu.numpy(), prior_mean, prior_cov_inv)

# High Mahalanobis = image is far from the GC's training distribution
# For real images: high (GC never saw real images)
# For in-distribution fakes: low
# For out-of-distribution fakes: MEDIUM-HIGH (different generator family)
```

The Mahalanobis score is a **second detection axis** orthogonal to the reconstruction loss:
- Reconstruction loss detects the magnitude of compression failure.
- Mahalanobis score detects the TYPE of failure (wrong generator family vs. real image).

Combined DCD score:
```python
DCD_mahal = w1 * DCD_score + w2 * latent_mahal_normalized
```

For out-of-distribution generators (not in the GC training set), the Mahalanobis score provides the primary signal when reconstruction loss is ambiguous.

**Expected delta:** +0.05 to +0.12 AUC specifically on cross-generator detection (generators not in GC training). This directly addresses the weakest cross-generator scenario.

**Implementation risk:** LOW. Mahalanobis computation uses the already-computed mu vector. Prior covariance matrix (512×512) estimated on calibration set fake images. Memory cost: 2MB.

---

## B1A3-5: Physics Consistency Cross-Validation (Analog to Copy-Move Phase Correlation)

**Historian Basis:**
Copy-move detection via phase correlation (Fridrich et al.) finds duplicated image regions by computing the normalized cross-power spectrum of overlapping patches. The mathematical elegance: in the frequency domain, a shift becomes a phase ramp, and copy-moved regions produce sharp peaks in the phase correlation map that are impossible to produce by independent image regions.

**The Structural Analog for DCD:**
Copy-move works because copied regions share internal consistency that independent regions cannot. For physics-based detection, the analog is: **the depth map, normal map, and illumination map should be mutually consistent if derived from a real scene.** A diffusion model generates plausible-looking individual maps but cannot enforce their joint consistency.

**Upgrade: Inter-Map Physics Consistency Score**
Currently the PBAD attention gate detects PER-PIXEL inconsistencies by routing through separate branch decoders. This upgrade detects CROSS-MAP inconsistencies using a dedicated consistency predictor.

Given depth D, normals N, and lighting L from the PC estimators, compute pairwise consistency residuals using known physical constraints:
1. **Shape-from-shading consistency**: Given N and L, the predicted shading S = max(0, N · L). Compare predicted S against the actual image luminance at each pixel.
2. **Depth-normal consistency**: In a smooth surface, depth gradient ∂D/∂x should align with the horizontal component of N. Compute alignment residual.
3. **Shadow consistency**: High-curvature regions in N should correspond to lighting boundaries in L.

```python
# Cross-map consistency residuals
shading_pred  = torch.clamp(torch.sum(normals * lighting, dim=0), 0, 1)
shading_resid = F.l1_loss(shading_pred, image_luminance)

depth_grad_x  = torch.gradient(depth, dim=-1)[0]
normal_horiz  = normals[0]   # x-component
normal_align  = F.l1_loss(depth_grad_x / (depth_grad_x.norm() + 1e-8),
                           normal_horiz / (normal_horiz.norm() + 1e-8))

consistency_score = shading_resid + normal_align
```

For real images: physical constraints are satisfied; consistency_score is LOW.
For generated images: the estimators produce plausible-but-inconsistent maps; the physical constraints are violated; consistency_score is HIGH.

This score is **entirely separate from reconstruction quality** — it measures inter-map geometric consistency, not reconstruction fidelity. It provides a detection signal even for generated images that happen to reconstruct well (the photorealistic render blind spot from Limitation 2).

**Expected delta:**
- AUC on photorealistic renders: +0.08 to +0.15 (directly addresses the structural blind spot)
- AUC overall: +0.02 to +0.05

**Implementation risk:** MEDIUM. Requires no new models — only additional computation on the existing physics estimator outputs (~5ms overhead). The physical constraint computations are differentiable and can be integrated into the PC training loss as a regularizer.

---

## B1A3-6: Calibration as Sequential Bayesian Updating (Replaces Isotonic Regression + Bootstrap)

**First Principles Basis:**
The current calibration pipeline is a static snapshot:
1. Isotonic regression fit on 20K calibration images.
2. Bootstrap over 200 samples for confidence intervals.
3. Fixed thereafter — stale under distribution drift (Limitation 4).

The Bayesian alternative: treat calibration as **sequential belief updating**. Every newly labeled image is evidence that updates the calibration model, with uncertainty tracked via the posterior rather than bootstrap sampling.

**Upgrade: Gaussian Process Calibration**
Model the calibration mapping f: raw_score → P(fake) as a Gaussian Process with a monotone kernel (to preserve the ordering guarantee of isotonic regression).

```python
# GP calibration with monotone kernel (e.g., monotone-transformed RBF)
from gpytorch.models import ExactGP
from gpytorch.kernels import RBFKernel

class MonotoneCalibrationGP(ExactGP):
    # Warped GP with monotone warp function (integrated squared GP)
    # Posterior gives: mean P(fake | score) + predictive std (native CI)
    ...

# At inference:
p_fake_mean, p_fake_std = calibration_gp.predict(raw_score)
lower = p_fake_mean - 1.96 * p_fake_std
upper = p_fake_mean + 1.96 * p_fake_std
```

**Why this matters:**
1. **Native confidence intervals**: GP posterior predictive variance is a principled uncertainty estimate — no bootstrap needed.
2. **Online updating**: When new labeled images arrive, the GP posterior updates via rank-1 Cholesky updates in O(n) rather than refitting from scratch.
3. **Distribution drift detection**: The GP's predictive variance increases when a new score falls outside the training distribution — this is a free, automatic staleness detector. If p_fake_std > threshold on a batch of images, the calibration is signaling its own uncertainty. No KS-test needed.
4. **Inducing point approximation**: For scalability, use a sparse GP with M=200 inducing points. Inference cost: O(M²) = O(40K) operations per image — <1ms.

The GP calibration replaces both the isotonic regression (Section 6.2) and the 200-bootstrap CI (Section 6.3) with a single model that is online-updatable and self-auditing.

**Limitation 4 (calibration staleness) is directly addressed**: the GP's predictive variance monitors its own staleness. When variance spikes on recent images, it triggers recalibration automatically — no manual monitoring required.

**Expected delta:**
- Confidence interval quality (ECE — expected calibration error): -0.03 to -0.06 (better calibrated)
- Staleness detection: automatic vs. monthly-manual (operational improvement)
- AUC: neutral (calibration does not affect ranking, only probability estimates)

**Implementation risk:** MEDIUM. GPyTorch provides all required primitives. Sparse GP with 200 inducing points fits in <10MB. The main engineering cost is implementing the monotone kernel warp and the online update logic.

---

## Summary Table

| ID | Name | Mechanism | Primary Target | Expected AUC Delta | Risk |
|----|------|-----------|----------------|-------------------|------|
| B1A3-1 | Log-Likelihood Ratio Scoring | ELBO + KL recovery replaces loss subtraction | Overall accuracy | +0.04 to +0.08 | LOW |
| B1A3-2 | BIC-Adjusted DCD Score | Penalize model complexity via active latent dims | Near-zero DCD zone | +0.02 to +0.05 | LOW |
| B1A3-3 | JPEG Ghost Analog — DCD Ghost Curve | Multi-capacity GC sweep, interior minimum test | Cross-generator generalization | +0.04 to +0.08 | MEDIUM |
| B1A3-4 | Latent Covariance Mismatch (Double-JPEG Analog) | Mahalanobis distance from GC prior in latent space | Out-of-distribution generators | +0.05 to +0.12 | LOW |
| B1A3-5 | Physics Cross-Map Consistency | Shape-from-shading + depth-normal constraint residuals | Photorealistic render blind spot | +0.02 to +0.15 | MEDIUM |
| B1A3-6 | GP Calibration (Sequential Bayesian) | Sparse monotone GP replaces isotonic + bootstrap | Calibration quality + staleness | ECE -0.03 to -0.06 | MEDIUM |

---

## Most Radical Insight (Expanded)

The current DCD design treats physics_loss and generator_loss as opaque scalars and subtracts them. This is equivalent to assuming both distributions are uniform — which is why PRN was needed to fix the unit mismatch. But the entire normalization apparatus is compensating for a deeper mistake: **the score should be a log-likelihood ratio, not a loss difference.**

Once you recognize DCD as Bayesian model selection, three things fall out automatically:
1. The KL term in the ELBO is not a nuisance — it is a free second detection axis. Discarding it (current line 259) throws away information that is especially useful for hard cases.
2. The confidence interval is not a post-hoc bootstrap — it is the GP posterior predictive distribution, updated online.
3. The threshold is not tuned on the ROC curve — it corresponds to a prior ratio P(real) / P(fake), which can be set domain-specifically (e.g., for social media where 80% of flagged content is real, set a higher prior on real; for deepfake forensics where 90% is fake, set the opposite).

The Neyman-Pearson lemma guarantees that the log-likelihood ratio test is uniformly most powerful for this binary hypothesis problem. Every other test statistic (loss subtraction, normalized difference, perceptual distance) is a degraded approximation of this optimal quantity. Implementing B1A3-1 (ELBO-based scoring) directly moves DCD toward the theoretical optimum.
