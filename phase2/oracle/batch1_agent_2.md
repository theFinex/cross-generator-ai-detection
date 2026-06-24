# Oracle Batch 1 — Agent 2: Domain Expert & Cross-Domain Transplanter
# Date: 2026-06-24 | IDs: B1A2-1 through B1A2-6

---

## Framing

DCD's current implementation measures reconstruction error as a proxy for compression efficiency. This agent identifies what three expert communities know that the current design misses, then transplants six concrete upgrades.

---

## B1A2-1: Rate-Distortion Lagrangian Loss for the Generator Compressor

**Source domain:** Rate-distortion (R-D) theory — image compression research.

**The gap DCD has:**
`generator_loss` is currently pure distortion (MSE reconstruction error). Rate-distortion theory says compression efficiency = distortion D *at a given bit rate R*. Without measuring R, you cannot distinguish a good compressor from a compressor that merely blurs everything to low distortion with a trivial code. The VAE's KL term encodes rate implicitly, but DCD discards it at inference (`generator_loss = recon_loss` only — ADD Section 3.4 line: "At inference, only recon_loss is used"). This throws away half the signal.

**The fix:**
Replace the inference-time `generator_loss = recon_loss` with a proper rate-distortion objective:

```python
# R-D loss at inference (not just training)
R = 0.5 * torch.mean(mu.pow(2) + log_var.exp() - 1 - log_var)  # KL = bit-rate proxy
D = F.mse_loss(recon, image_256)                                 # distortion

# Lagrange multiplier λ trades off rate vs distortion
# λ=0.01 gives roughly equal weight at typical R/D magnitudes
generator_loss_rd = D + lambda_rd * R   # lambda_rd = 0.01
```

**Why this improves detection:**
- A VAE collapsing toward the prior (posterior collapse) produces near-zero KL (R → 0) and uniform high MSE. Current DCD assigns this image a *high* generator_loss — incorrectly classifying the collapsed-VAE fake as REAL because generator loss is high.
- With R-D loss: the collapsed VAE has R ≈ 0, D = high. The R-D loss is D + 0 = same high value. BUT — a genuine real image run through the same VAE also gets high D. The R-D formulation does not fix collapse directly.
- The real fix is using R-D to detect collapse as a meta-signal: if KL < ε_collapse (e.g. 0.1 nats) AND MSE is high, the VAE has collapsed on this image. Flag these as "GC unreliable" rather than "REAL". Fallback to PC-branch-only scoring.

**Collapse detection gate (new component):**
```python
KL_per_image = 0.5 * torch.sum(mu.pow(2) + log_var.exp() - 1 - log_var, dim=1)  # per sample
if KL_per_image.mean() < COLLAPSE_THRESHOLD:   # COLLAPSE_THRESHOLD = 0.1
    # GC branch unreliable — use PC branch only
    DCD_score = norm_physics   # positive = FAKE
    flags["gc_collapsed"] = True
```

**Implementation target:** `src/generator_compressor.py` — add `compute_rd_loss(mu, log_var, recon, image)` and `is_collapsed(mu, log_var)` methods.

**Expected delta:** Eliminates the VAE-collapse false-REAL failure mode. On images from generators that do trigger collapse (some GAN families with mode-dropping), this recovers ~5-10% AUC points that are currently lost.

---

## B1A2-2: Physics Estimator Reliability Mask — Textureless & Reflective Surface Detection

**Source domain:** Monocular depth estimation research (failure mode taxonomy of MiDaS/DPT).

**The gap DCD has:**
Phase 1 handoff lists "MiDaS degrades on JPEG Q<40 and <128px" but misses the *structural* failure modes that depth/normal estimators are known for in the CV literature:

1. **Textureless regions** (white walls, clear sky, smooth fabric): MiDaS cannot find correspondences or edges, producing smooth/flat depth that may be identical for both real and fake images. Physics_loss inflates for real images on these patches.
2. **Reflective/specular surfaces** (mirrors, wet pavement, phone screens, chrome): Omnidata surface normals break because the reflectance model assumes Lambertian surfaces. A mirror's "normal" as estimated by Omnidata points in the wrong direction.
3. **Extreme close-ups** (<20cm subject distance): MiDaS depth range collapses; the disparity map becomes nearly uniform regardless of content.

In all three cases, physics_loss inflates for *real* images in these regions, shrinking DCD_score toward zero and increasing false-REAL verdicts on legitimate photographs of mirrors, textiles, sky.

**The fix — Physics Reliability Mask (PRM):**
Compute a per-pixel reliability weight before the physics_loss aggregation:

```python
# Reliability signals (all computed cheaply from existing outputs)
texture_strength = sobel_gradient_magnitude(image)     # 1×H×W, range [0,1]
specularity_mask = detect_specular(image)              # 1×H×W — highlight saturation heuristic
depth_variance   = local_variance(depth_map, k=8)     # 1×H×W

# Reliability weight: low weight where estimators are expected to fail
reliability = texture_strength * (1 - specularity_mask) * depth_variance_norm
reliability = reliability.clamp(min=0.1)   # never fully mask — floor keeps signal

# Weighted physics loss
physics_loss = (reliability * torch.abs(recon - image)).mean() / reliability.mean()
             + 0.1 * weighted_perceptual_loss(recon, image, reliability)
```

**Specular detection heuristic:**
```python
def detect_specular(image):
    # Pixels where all 3 channels are simultaneously near-saturated
    r, g, b = image[:, 0], image[:, 1], image[:, 2]
    return ((r > 0.85) & (g > 0.85) & (b > 0.85)).float()
```

**Gate entropy bonus:** The PBAD attention gate (already promoted) also serves as a reliability signal: if gate_entropy is high on a patch, the branch-decoder signals are inconsistent — which in textureless/reflective regions indicates estimator failure rather than generator inconsistency. PRM + gate_entropy can be combined: `reliability = reliability * (1 - normalized_gate_entropy)` to doubly downweight unreliable regions.

**Implementation target:** `src/physics_compressor.py` — add `PhysicsReliabilityMask` module applied after loss computation.

**Expected delta:** Reduces false-REAL rate on images containing mirrors, white walls, and sky patches by an estimated 15-25% relative. AUC impact on "in-the-wild" datasets (LAION subset with diverse scene types): +0.02 to +0.04.

---

## B1A2-3: Generator Attribution via Stylometric Residual Fingerprinting

**Source domain:** Computational linguistics — stylometry for authorship attribution (Mosteller-Wallace, Burrows' Delta, modern neural stylometry).

**The transplant insight:**
Stylometry works by finding *invariant low-level residuals* that persist across content variation — function word frequencies, punctuation rhythms, syntactic template preferences. These survive paraphrase, topic change, and adversarial rewriting because they reflect the *generator's habitual choices*, not the content.

Neural image generators have exactly analogous "habitual choices":
- StyleGAN2 produces characteristic checkerboard artifacts at specific frequency bands (aliasing from strided convolutions).
- Stable Diffusion leaves spatial frequency fingerprints from its U-Net's attention resolution ladder.
- DALL-E / CLIP-conditioned models leave semantic coherence patterns at long range that differ from GAN-family short-range correlations.

These are **generator stylometric residuals** — content-invariant, generator-specific frequency-domain signatures.

**The upgrade — Generator Residual Spectrum (GRS) module:**
Add a third, lightweight compressor branch: a 2D DCT frequency decomposition of the image residual (image minus a simple bilateral-filtered version), projected to a generator-family probability vector.

```python
# GRS branch (new, runs in parallel with PC and GC)
def compute_grs(image):
    smooth = bilateral_filter(image, d=9, sigma_color=75, sigma_space=75)
    residual = image - smooth                  # high-freq content only
    
    # 2D DCT of residual, flattened to frequency histogram
    dct_coeffs = torch.fft.fft2(residual)
    dct_magnitude = torch.abs(dct_coeffs)
    
    # Frequency band histogram (64 bins log-spaced)
    freq_hist = log_frequency_histogram(dct_magnitude, bins=64)  # 64-dim
    
    # Lightweight MLP classifier: 64 → 32 → 8 → 1
    # Trained to output P(neural_generator) from frequency signature alone
    grs_score = grs_mlp(freq_hist)   # range [0, 1]
    return grs_score
```

**Score fusion:**
The GRS score is a *third vote* alongside DCD's physics and generator branches:
```python
final_score = sigmoid(w_dcd * dcd_score + w_grs * grs_score + bias)
```
`w_grs` is learned during calibration alongside the existing 11-weight vector (becomes 12th weight).

**Why this survives JPEG compression:**
JPEG destroys high-frequency residuals above Q~60. But GAN/diffusion fingerprints appear at mid-frequency bands (roughly 8-32 cycles/image-width) that survive JPEG Q≥40. Stylometric authorship attribution survives paraphrase for the same reason: function words survive rewording.

**Training data for GRS MLP:** The calibration set (10K real + 10K synthetic) suffices — the MLP has only ~2K parameters.

**Implementation target:** `src/grs_branch.py` (new file). Inference cost: ~5ms (bilateral filter dominates; can be approximated with a guided filter for 2ms).

**Expected delta:** On images where DCD score is near-zero (threshold ambiguity region P_fake ∈ [0.4, 0.6]), GRS acts as a tiebreaker. Estimated ambiguous-region accuracy improvement: +8 to +15% relative. Cross-generator AUC on held-out families (not in GC training set): +0.03 to +0.06.

---

## B1A2-4: Physics Compressor Consistency Score via Shading Equation Residual

**Source domain:** Computer vision — intrinsic image decomposition, photometric stereo, physically-based rendering research.

**The gap DCD has:**
The current PC pipeline extracts depth + normals + lighting *independently* and reconstructs from their concatenation. It never checks whether these three estimates are *mutually consistent* according to the known laws of physics. The Lambertian shading equation states:

```
I(x,y) = albedo(x,y) * max(0, dot(normal(x,y), light_direction))
```

For a real photograph, this equation should hold (up to shadow and specular terms) across the image. For a generated image, the AI invented lighting and normals independently to look plausible locally — the shading equation will *not* hold globally.

This is a **free detection signal** that requires no training and no additional models — it is derivable from the existing PC outputs.

**The upgrade — Shading Equation Residual (SER):**

```python
def compute_shading_residual(image, normals, light_map):
    # Estimate light direction from lighting map (principal component of DPT output)
    L = estimate_principal_light_direction(light_map)   # 3-vector
    
    # Compute predicted shading from normals and light
    N = normals.permute(1,2,0)   # H×W×3, normalized
    shading_predicted = torch.clamp(torch.sum(N * L, dim=-1), min=0)  # H×W
    
    # Convert image to luminance (proxy for albedo-normalized intensity)
    luminance = 0.2126*image[:,0] + 0.7152*image[:,1] + 0.0722*image[:,2]  # H×W
    
    # Albedo estimate: luminance / (shading + eps)
    albedo_est = luminance / (shading_predicted + 1e-3)  # H×W
    
    # Re-predict luminance from albedo * shading
    luminance_repredicted = albedo_est * shading_predicted
    
    # Shading residual = discrepancy between actual and physics-predicted luminance
    SER = F.l1_loss(luminance_repredicted, luminance)
    return SER
```

**Fusing SER into DCD:**
```python
# SER is high for fakes (normals and lighting are mutually inconsistent)
# SER is low for reals (physics equation approximately holds)
physics_loss_augmented = physics_loss + alpha_ser * SER   # alpha_ser = 0.3
```

**Why this is powerful against adversarial attack:**
An adversary suppressing physics_loss via PGD must also suppress SER — which means adversarially adjusting the pixel values so that the *shading equation holds* while also reducing MiDaS loss. This is a significantly harder joint constraint than suppressing a single branch's reconstruction loss.

**Why SER is not fooled by textureless regions:**
In textureless regions, the shading equation still applies but is essentially unconstrained — albedo is uniform, shading contribution is small. SER in these regions is near zero for both real and fake, so it contributes negligible false signal. The reliability mask from B1A2-2 can be applied to SER as well.

**Implementation target:** `src/physics_compressor.py` — add `ShadingEquationResidual` module. Zero new model weights. Inference cost: ~3ms.

**Expected delta:** AUC improvement on diffusion-family fakes (where normal/lighting inconsistency is strongest): +0.02 to +0.05. Additional adversarial robustness: suppressing SER requires adversary to solve a physics-constrained optimization, estimated to increase PGD attack cost by 3-5×.

---

## B1A2-5: Printer Ballistic Fingerprinting Transplanted to Generator Architecture Identification

**Source domain:** Document forensics / printing forensics — "which printer produced this document" (printer identification via banding patterns, halftone dot analysis, electrophotographic drum signatures).

**The transplant insight (most surprising — see return value below):**
Printer forensics does not ask "is this document authentic?" It asks "which physical device produced this, and can we prove provenance?" The key technique: every laser printer leaves a characteristic **banding pattern** (periodic horizontal density variation from the photoreceptor drum's rotation speed instability — typically 1-3 cycles per page height). This banding is:
- Invisible to the human eye
- Consistent across all documents from the same printer
- Detectable via 1D FFT of column-averaged density

Neural generators have a direct analogue: **attention resolution ladder artifacts**. Diffusion models process images at multiple U-Net resolutions (e.g. 64×64 → 128×128 → 512×512). At each resolution transition, bilinear upsampling introduces a characteristic spatial frequency artifact — a periodic "grid" at the scale of each resolution step. This is generator-specific and content-invariant, exactly like the printer drum signature.

**The upgrade — Resolution Ladder Artifact Detector (RLAD):**

```python
def compute_rlad(image):
    # For each candidate resolution step (8px, 16px, 32px, 64px grid)
    scores = []
    for grid_size in [8, 16, 32, 64]:
        # Downsample to grid, upsample back — extracts periodic artifacts at that frequency
        downsampled = F.avg_pool2d(image, kernel_size=grid_size, stride=grid_size)
        upsampled   = F.interpolate(downsampled, scale_factor=grid_size, mode='nearest')
        residual    = image - upsampled
        
        # Power at the grid frequency band
        fft = torch.fft.fft2(residual)
        band_power = torch.abs(fft[:, :, grid_size-2:grid_size+2, :]).mean()
        scores.append(band_power)
    
    # RLAD score: maximum power across grid frequencies
    # Real images have no preferred grid frequency (noise is spectrally flat)
    # Generated images show excess power at their architecture's resolution steps
    rlad_score = torch.stack(scores).max()
    return rlad_score
```

**Second use: Generator Family Attribution**
Rather than just detecting fake vs. real, RLAD can identify *which generator family* produced the image (StyleGAN has 4px artifacts from 4× strided convolutions; SD 1.5 has 8px artifacts from its 8× VAE encoder downsampling; SDXL has 4px+8px combined due to dual VAE). This enables:
- Routing to the best-calibrated LoRA adapter for that family (Phase 6 improvement)
- Reporting "likely SD 1.5" in output JSON for downstream legal/forensic use

**Output schema addition:**
```json
{
  "generator_attribution": {
    "most_likely_family": "stable_diffusion_1.5",
    "confidence": 0.74,
    "grid_artifact_powers": {"8px": 0.031, "16px": 0.008, "32px": 0.002, "64px": 0.001}
  }
}
```

**Implementation target:** `src/rlad.py` (new file). Inference cost: ~4ms. No training required — RLAD is a deterministic frequency analysis. Generator-family attribution requires a small lookup table trained on calibration data (~50 examples per family sufficient).

**Expected delta:** As a standalone detector: AUC +0.02 to +0.04 on diffusion-family images. As an adapter-router: routing to the correct LoRA adapter improves adapted-family AUC by an estimated +0.05 to +0.08 over unrouted adaptation.

---

## B1A2-6: Audio Forensics Recording-Setup Test Transplanted to ISP Pipeline Signature

**Source domain:** Audio forensics — "which microphone/recording setup produced this audio" (electric network frequency analysis, room impulse response identification, microphone self-noise characterization).

**The transplant insight:**
Audio forensics can identify recording equipment from the *noise floor* — each microphone model has a characteristic noise spectrum (self-noise) that is content-independent. Real recordings contain this noise floor. Synthetic audio (TTS, music generation) lacks it entirely, producing a characteristic "too clean" signal at high frequencies.

The image analogue: every real digital photograph passes through an **Image Signal Processor (ISP)** — a camera-specific pipeline that applies demosaicing, white balance, noise reduction, sharpening, and JPEG compression. Each ISP leaves a characteristic signature in the high-frequency noise floor of the image:

- **Demosaicing artifacts** (Bayer pattern residuals at specific spatial frequencies, typically at Nyquist/2)
- **Noise reduction halos** (ringing around edges from bilateral/NLM filters)
- **Sharpening residuals** (unsharp masking creates specific positive/negative lobe pairs around edges)

AI generators either entirely lack ISP noise (too clean, like synthetic audio) or simulate it imperfectly (generating plausible noise texture without the specific Bayer pattern frequency signature).

**The upgrade — ISP Noise Signature Extractor (INSE):**

```python
def compute_inse(image):
    # Extract noise floor via high-pass filter (removes content, leaves noise+artifacts)
    high_pass = image - F.avg_pool2d(image, kernel_size=5, stride=1, padding=2)
    
    # Compute noise power spectrum
    noise_fft = torch.fft.fft2(high_pass)
    noise_psd  = torch.abs(noise_fft).pow(2).mean(dim=1)   # average over channels
    
    # Key ISP signatures:
    # 1. Bayer residual at (H/2, W/2) spatial frequency
    bayer_power = noise_psd[:, noise_psd.shape[1]//2, noise_psd.shape[2]//2]
    
    # 2. Noise floor flatness (real cameras have colored noise; generators have white or zero noise)
    freq_bands = [noise_psd[:, :h//8, :w//8].mean(),    # low freq noise
                  noise_psd[:, h//8:h//4, w//8:w//4].mean(),  # mid freq noise
                  noise_psd[:, h//4:, w//4:].mean()]    # high freq noise
    noise_color_ratio = freq_bands[0] / (freq_bands[2] + 1e-8)
    # Real cameras: noise_color_ratio > 3 (pink/red noise)
    # Neural generators: noise_color_ratio ≈ 1 (white noise or below noise floor)
    
    # 3. Edge ringing (ISP sharpening signature)
    edge_map = sobel(image)
    ringing = detect_overshoot_undershoot(image, edge_map)   # signed lobe analysis
    
    inse_features = torch.tensor([bayer_power, noise_color_ratio, ringing])
    inse_score = inse_mlp(inse_features)   # 3→8→1 MLP, trained on calibration set
    return inse_score
```

**"Too clean" gate:**
Generated images that apply noise augmentation (some training pipelines add synthetic AWGN to improve robustness) will fool INSE on the noise floor level, but not on noise *color* — synthetic noise is white, real ISP noise is pink/red. The noise_color_ratio is therefore the most robust single feature.

```python
# Fast gate: images with noise_color_ratio < 1.5 are likely neural-generated
# (physics prior: all real cameras produce colored noise due to 1/f sensor physics)
if noise_color_ratio < 1.5:
    inse_prior = "FAKE"   # strong prior
```

**Why this is complementary to DCD:**
DCD's physics branch tests *scene-level physical consistency* (does the lighting match the normals?). INSE tests *capture-level physical consistency* (does the noise have the right spectral shape for a physical sensor?). These are independent — a fake image can have consistent scene physics (Blender render) but no ISP noise signature, or vice versa. INSE directly addresses the photorealistic renderer blind spot (Limitation 2 in handoff).

**Implementation target:** `src/inse.py` (new file). 3-feature INSE MLP trained on calibration set (3→8→1, ~50 params). Inference cost: ~3ms. Adds a 12th weight to the multi-scale aggregation (becomes 13th when combined with GRS from B1A2-3).

**Expected delta:** On photorealistic renders (Blender Cycles, Unreal Engine — current structural blind spot): estimated AUC 0.70-0.80 vs. current near-random 0.50-0.55. On JPEG-compressed inputs: INSE degrades gracefully because JPEG noise is predictably structured (it adds its own known artifact signature), not because it destroys INSE's signal entirely.

---

## Summary Table

| ID | Domain Source | Target Component | New Code | Est. AUC Delta |
|----|--------------|-----------------|----------|----------------|
| B1A2-1 | Rate-distortion theory | GC inference loss + collapse gate | `generator_compressor.py` | +3-8% on collapse-prone generators |
| B1A2-2 | Monocular depth failure modes | PC loss weighting | `physics_compressor.py` | +2-4% in-the-wild |
| B1A2-3 | Linguistic stylometry | New GRS frequency branch | `src/grs_branch.py` | +3-6% cross-generator |
| B1A2-4 | Photometric stereo / intrinsic images | PC consistency signal | `physics_compressor.py` | +2-5% diffusion family |
| B1A2-5 | Printing forensics (drum signatures) | New RLAD + attribution | `src/rlad.py` | +2-4% + adapter routing |
| B1A2-6 | Audio forensics (microphone noise) | New INSE noise signature branch | `src/inse.py` | +15-25% on renders (blind spot) |

## Dependencies Between Proposals

- B1A2-2 (reliability mask) should be applied to B1A2-4 (SER) — use the same mask for both.
- B1A2-5 (RLAD attribution) feeds Phase 6 adapter routing — implement after LoRA adapter versioning is stable.
- B1A2-1 (collapse gate) is a prerequisite for B1A2-3 (GRS) — if GC collapses, GRS tiebreaker is also unreliable; both should flag `gc_unreliable` together.

---

## Most Surprising Cross-Domain Transplant

**B1A2-5 (Printing Forensics → Resolution Ladder Artifact Detector).**

The surprise: printer forensics and image deepfake detection look maximally unrelated — one is about physical electrophotographic processes, the other about neural network architectures. But both reduce to the same mathematical object: a periodic artifact in the spatial frequency domain caused by a *fixed mechanical/architectural periodicity* in the generation process. A printer drum's rotation speed instability produces a periodic banding at ~1-3 cycles/page. A diffusion model's U-Net resolution ladder produces a periodic grid artifact at multiples of 8px or 16px depending on architecture. In both cases: the artifact is content-invariant, device-specific, and detectable via 1D FFT of column-averaged density (printer) or 2D FFT band power analysis (image).

The deeper principle the transplant reveals: DCD currently models detection as a *global compressibility test*. But printer forensics suggests a complementary approach — **architectural provenance via periodic residual analysis**. This does not compete with DCD's dual-compressor race; it runs orthogonally and cheapest of all (4ms, no learned weights for detection). It also opens up generator *attribution* (which family?), not just *detection* (real or fake?) — a capability DCD currently has no path to.
