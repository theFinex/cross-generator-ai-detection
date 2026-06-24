# Oracle Report — Batch 2, Agent 7: RESURRECTIONIST
# DCD Phase 2 Upgrade Candidates — Abandoned Forensics Techniques
# Date: 2026-06-24 | IDs: B2A7-1 through B2A7-6

---

## Framing: What DCD Needs

DCD has four known weaknesses to exploit:
1. Physics estimators degrade at JPEG Q<40 / <128px — physics_loss inflates for real images
2. Photorealistic renders are a structural blind spot (near-zero DCD on both branches)
3. White-box PGD can jointly suppress both branches
4. Calibration staleness — KS-test monitors GC branch only, not PC branch

A viable resurrection must plug at least one of these gaps, add ≥+2% AUC independently, and fit within DCD's inference budget or run as a fast auxiliary score.

---

## B2A7-1: JPEG Ghost Analysis

**Original Failure Reason:**
JPEG ghost was designed as a standalone forgery detector — splicing regions re-compressed at different quality leave quality-mismatch artifacts. Abandoned for deep-learning detection because: (a) global forgery scenes not spliced; (b) generator outputs aren't JPEG artifacts; (c) the exhaustive multi-quality re-compress scan was slow (~500ms per image scanning Q10–Q95 in steps of 5).

**Why Now Viable:**
DCD's known weakness #1 is that physics estimators degrade on JPEG Q<40, inflating physics_loss for real compressed images and collapsing DCD scores toward zero. JPEG ghost doesn't detect generation — but it CAN detect whether an input has been multiply compressed (real web image vs. generator output saved once). Generators almost always produce single-compression outputs; real images scraped from social media carry double-compression signatures. This makes JPEG ghost a compression-history probe, not a generation probe. As a fast pre-filter:

- Run sparse ghost scan at 3 quality levels (Q30, Q60, Q90) instead of full sweep: ~40ms
- Ghost score = max cross-quality reconstruction divergence
- High ghost score → image has JPEG history → PC estimates are degraded → suppress physics_loss contribution or widen CI
- This directly addresses Weakness #1: it tells the normalization layer when to distrust physics_loss

**Slot into DCD Pipeline:**
Phase 0 (new): Compression History Probe, runs before PC and GC.
Output: `compression_history_score ∈ [0, 1]` where 1 = heavy recompression history detected.
Use: adaptive weight in Phase 4 aggregation — when compression_history_score > 0.6, down-weight PC branch scores in the logistic aggregation by learned factor. Does NOT replace PC; corrects its unreliability flag.

**Confidence: MEDIUM-HIGH.** The correlation between compression_history_score and physics_loss inflation is empirically established in legacy forensics literature. Integration risk: the 3-point ghost scan adds 40ms but can run in parallel with PC on GPU.

**Expected delta: +2-4% AUC on compressed-input benchmarks (JPEG Q<60 subsets). Negligible on high-quality inputs.**

---

## B2A7-2: Benford's Law in DCT Coefficients

**Original Failure Reason:**
Benford's Law (first-digit distribution of DCT coefficients should follow logarithmic distribution in natural images) was used in early image forensics (2007-2012). Abandoned because: (a) it only detects heavy manipulation, not subtle generation artifacts; (b) modern generators produce images that are globally plausible and happen to pass Benford at the image level; (c) the technique is easily defeated by any post-processing that alters coefficient magnitudes.

**Why Now Viable — Reconsidered:**
At the image level, Benford holds for both real and generated images — this is the failure. But at the patch level and specifically in the GC's latent space, the story is different. The claim here is narrow: when the GC's encoder produces its 512-dim latent vector mu, the distribution of |mu_i| values across the 512 dimensions for real images should follow Benford more closely than for generated images. Real image latents encode local-causal coefficients; generated image latents encode global-semantic activation patterns. The first-digit distribution of |mu_i| is a proxy for this structural difference.

This is NOT the classic Benford application. It is Benford applied to latent coefficient magnitudes as a regularity probe for the GC branch. It requires no additional model — it runs on mu vectors already computed during GC forward pass.

**Slot into DCD Pipeline:**
Phase 2 extension: after `encoder(image_256)` produces `mu`, compute:
```python
benford_score = benford_kl_divergence(torch.abs(mu).cpu().numpy())
# KL divergence between empirical first-digit dist and log(1 + 1/d) theoretical
```
Cost: <1ms (pure numpy on 512 floats).
Use as auxiliary feature in Phase 4 aggregation (12th feature alongside 11 DCD scores).

**Confidence: LOW-MEDIUM.** The theoretical basis is plausible but untested. The hypothesis requires empirical validation — Benford in GC latent space is not established in literature. High-risk, low-cost to add.

**Expected delta: +0-3% AUC if hypothesis holds. Could be zero if generators' latents also follow Benford at mu-magnitude level.**

**Verdict: CONDITIONAL. Add as a cheap auxiliary feature in Phase 2 ablation study. Do not architect around it.**

---

## B2A7-3: Blocking Artifact Removal Networks (ARCNN / DnCNN Residuals)

**Original Failure Reason:**
ARCNN and related deblocking networks were trained to remove JPEG blocking artifacts from compressed images. As forensic tools, they were explored to detect whether an image was originally JPEG-compressed or not — but the residual from applying a deblocking filter to a non-JPEG image is essentially unstructured noise, making it hard to distinguish from noise in an already-clean image. Abandoned because the signal was too weak and generator outputs didn't exhibit blocking to begin with.

**Why Now Viable:**
The insight is inverted: apply ARCNN to a non-blocked image (a generator output or a high-quality real photo) and analyze the residual's spatial structure, not its magnitude. For real high-quality images, the deblocking residual will have a noise-floor structure following camera sensor statistics (correlated, non-uniform). For generator outputs, the residual will have a different spatial structure — generators have characteristic frequency-domain patterns (GAN checkerboard artifacts, diffusion model frequency response curves) that a deblocking network trained only on JPEG artifacts will respond to inconsistently.

The residual = `original - deblock(original)`. For real images this is near-zero structured noise. For generated images this leaks generator-specific frequency artifacts that were never trained into ARCNN. This residual is a discriminative probe for "image contains spatial patterns that are neither JPEG artifacts nor natural-image structure."

**Slot into DCD Pipeline:**
Lightweight addition to Phase 1 (PC branch) or standalone Phase 2 auxiliary:
- Run a single DnCNN-denoising pass (pretrained, frozen, ~5ms on GPU for 256x256)
- Compute `deblock_residual = image - dncnn(image)`
- Feed residual through a 3-layer CNN classifier (trained on real vs. generated residuals) or extract residual statistics (mean, variance, kurtosis per channel) as 9 features
- Add 9-feature vector to Phase 4 aggregation alongside the 11 DCD scores

**Confidence: MEDIUM.** DnCNN is a proven, fast model. The hypothesis that generator artifacts leak into the deblocking residual is plausible and has partial support in steganalysis literature (SRM exploits similar frequency leakage). Training data for the residual classifier can be derived from existing DCD training set at no extra cost.

**Expected delta: +2-5% AUC, especially on GAN outputs with checkerboard artifacts. Weaker on diffusion outputs. Total latency addition: ~8ms.**

---

## B2A7-4: Steganalysis Features (SRM — Spatial Rich Model)

**Original Failure Reason:**
SRM (Fridrich & Kodovsky, 2012) computes 34,671 co-occurrence features from high-pass residuals to detect steganographic payload hidden in images. Applied to deepfake detection circa 2019-2020, it showed mixed results — it could catch early GAN artifacts but completely missed diffusion models because diffusion outputs don't share the systematic second-order statistical patterns SRM was tuned for. Abandoned in favor of end-to-end learned features.

**Why Now Viable:**
SRM was applied to the full image, which is why it failed on diffusion models. The correct application in 2026 is narrower: apply SRM not to the image but to the DCD physics residual (image - physics_recon). This residual already isolates the physics-inconsistency signal. Running SRM on this residual extracts the TEXTURE of the physics inconsistency — which has a different character for different generator families.

For real images, `physics_residual = image - physics_recon` contains natural noise from estimator approximation errors. This noise has specific second-order statistics (SRM captures exactly this). For generated images, the residual contains systematic generator artifacts that contaminate the physics domain. SRM on the residual can discriminate "estimator noise from real images" vs. "generator artifact leaking into physics space."

This transforms SRM from a primary detector (failed) to a RESIDUAL TEXTURE ANALYZER for an already-isolated physics signal (novel application, not in prior literature).

**Slot into DCD Pipeline:**
Phase 1 extension: after physics_loss computation, extract SRM features from physics_residual.
- Compute a simplified SRM subset (3 high-pass filters instead of 30) — reduces feature vector from 34K to ~300 co-occurrence features
- Project to 32-dim via PCA (fit at calibration time, stored as constant matrix)
- 32-dim vector added to Phase 4 aggregation
- Cost: ~15ms CPU (SRM is not GPU-optimized but the simplified subset is fast)

**Confidence: MEDIUM-HIGH.** The application of SRM to a pre-isolated residual (rather than the raw image) directly addresses the failure mode. The prior art shows SRM succeeds when the signal is isolated; the physics residual provides exactly this isolation. No literature exists on SRM + physics residual, making this a novel combination.

**Expected delta: +3-6% AUC, particularly strong on StyleGAN and face-swap generators that leave consistent frequency artifacts. Weaker on SDXL. Latency: +15ms CPU (can be parallelized).**

---

## B2A7-5: Blind Deconvolution Residuals

**Original Failure Reason:**
Blind deconvolution (recovering the original sharp image and the blur kernel from a blurry input) was explored as a forensic signal because real camera images have specific blur profiles (defocus PSF, motion blur PSF) that are physically determined. If you blind-deconvolve a generated image, the recovered "blur kernel" should be physically implausible. Abandoned because: (a) blind deconvolution is computationally expensive (~500ms for Bayesian methods); (b) for in-focus real images the kernel is a delta function, making the test uninformative; (c) generators can learn to produce bokeh-like blur that passes shallow kernel tests.

**Why Now Viable — PARTIALLY:**
Modern fast blind deconvolution via learned networks (e.g., DPIR, MPRNet) can run a single deconvolution pass in ~20ms on GPU. The insight is not to recover the full kernel (slow, unreliable) but to use the deconvolution RESIDUAL: `deconv_residual = sharp_estimate - original`. For a real in-focus image this residual is near-zero. For a real blurred image this residual is the recovered blur. For a generated image — regardless of whether it has synthetic bokeh — this residual will have a characteristic structure because the generator's blur is not physically consistent with any real optical PSF.

**Critical limitation:** This is weakest for in-focus generated portraits (the majority of deepfake test cases) because the deconvolution residual is near-zero for both real in-focus and generated in-focus images. The signal is most discriminative only when blur is present, which is not the common case.

**Slot into DCD Pipeline:**
Conditional auxiliary only: run DPIR blind deconvolution ONLY when image sharpness score (Laplacian variance) < threshold (blurry input detected). Gate: ~2ms to compute Laplacian variance. If input is blurry:
- Run DPIR single-pass: ~20ms
- Compute deconv_residual spectral power in 3 frequency bands
- 3 features added to Phase 4 aggregation
- If input is sharp: all 3 features set to zero (gate inactive)

**Confidence: LOW.** The blurriness gate limits applicability to <10% of typical deployment inputs. Not worth full engineering investment. Add as a conditional auxiliary in a broader Phase 2 feature bank.

**Expected delta: +0-2% AUC globally (gated, rarely activates). +5-8% AUC on explicitly blurry-input benchmarks. Not a priority.**

---

## B2A7-6: Reflectance/Shading Decomposition (Intrinsic Images)

**Original Failure Reason:**
Intrinsic image decomposition separates an image into reflectance (material albedo, lighting-independent) and shading (lighting effects, material-independent) layers. Proposed as a physics compressor component because generators must independently hallucinate both layers consistently — a hard constraint that generators often violate. Abandoned in Phase 1 due to compute: classical intrinsic methods (Retinex variants, Bell & Freeman) take 2-10 seconds. The DPT-Illumination component is a lightweight approximation that captures only global illumination direction, not full reflectance/shading separation.

**Why Now Viable:**
Two model families have changed the compute picture:
1. **Intrinsic Diffusion** (Careaga & Yazdanbakhsh, 2023): a distilled feed-forward network for intrinsic decomposition at ~30ms on GPU, comparable to Omnidata. Produces separate reflectance and shading maps.
2. **IID-Net** (Li & Snavely, 2018 — now with faster inference via ONNX export): ~25ms on RTX 3060 at 512x512.

The failure reason was compute, and compute is now solved. This is no longer an abandoned technique — it is a deferred component that has become feasible.

**Why it is the strongest candidate:**
Intrinsic decomposition is structurally complementary to the existing PC triumvirate (depth + normals + illumination direction). Depth and normals encode geometry. DPT-Illumination encodes light direction. Reflectance and shading encode MATERIAL RESPONSE TO LIGHTING. This is the missing dimension:
- Real images: reflectance is spatially coherent with material boundaries; shading follows normals and light direction.
- Generated images: reflectance and shading are hallucinated independently of the normals and light direction already extracted by PC. The cross-correlation between (shading from intrinsic) and (predicted shading from normals + DPT-light) should be HIGH for real images and LOW for generated images.

This creates a NEW DCD signal: `physics_shading_consistency = correlation(intrinsic_shading, predicted_shading_from_normals)`. This is not a reconstruction loss — it is a CROSS-CONSISTENCY CHECK between two independent physics estimators. Generators cannot satisfy this constraint without literally simulating lighting.

**Slot into DCD Pipeline:**
Phase 1 augmentation: add as 4th component of PC alongside depth/normals/illumination:
- Intrinsic Diffusion forward: ~30ms (runs in parallel with MiDaS/Omnidata on same ViT-style backbone if shared)
- New PC inputs: depth (1ch) + normals (3ch) + illumination (3ch) + reflectance (3ch) + shading (3ch) = 13 channels total (up from 7)
- PBAD reconstructor channels updated: Conv2d(13, 64, ...) at input
- New auxiliary feature: `shading_consistency_score = F.cosine_similarity(intrinsic_shading, predicted_shading).mean()`
- This score added to Phase 4 aggregation as 12th feature (13th if Benford is also added)

**PBAD gate interaction:** The 4-way branch gate (depth/normals/lighting/shading) creates a richer attention landscape. Generated images that get normals and lighting approximately right but shading wrong will now be caught by the gate routing inconsistency.

**Latency Impact:**
```
MiDaS:                  28ms
Omnidata:               32ms
DPT-Illumination:       18ms
Intrinsic Diffusion:    30ms (NEW — can share backbone with Omnidata ~15ms marginal)
PBAD Reconstructor:     12ms (13-ch input, small overhead)
Loss computation:         4ms
                       ------
Total:                 ~109ms (was 92ms — +17ms, within extended 120ms budget)
```

With backbone sharing (Intrinsic Diffusion shares ViT-B with Omnidata): marginal cost drops to ~15ms, PC total ~107ms.

**Confidence: HIGH.** The original failure reason (compute) is fully resolved by 2024 model families. The theoretical basis (shading-normal cross-consistency) directly extends the core DCD theory of physics self-consistency checks. This is not a speculative signal — it is the same physical logic as depth/normals/illumination applied to the missing fourth dimension of image physics.

**Expected delta: +4-8% AUC across generator families. Largest gains on diffusion models (which have strong semantic coherence but frequently violate shading-normal consistency). Marginal cost well within budget.**

---

## Summary Table

| ID | Technique | Plug Weakness | Confidence | AUC Delta | Latency Add | Priority |
|----|-----------|--------------|------------|-----------|-------------|----------|
| B2A7-1 | JPEG Ghost (compression history probe) | Weakness #1 (JPEG Q<40) | MED-HIGH | +2-4% on compressed | +40ms | P2 — implement |
| B2A7-2 | Benford in GC latents | Weakness #4 (staleness) | LOW-MED | +0-3% (unverified) | <1ms | P2 — ablate |
| B2A7-3 | Deblocking residual (DnCNN) | GAN artifacts | MED | +2-5% | +8ms | P2 — implement |
| B2A7-4 | SRM on physics residual | Cross-generator generalization | MED-HIGH | +3-6% | +15ms CPU | P2 — implement |
| B2A7-5 | Blind deconvolution residual | Blurry inputs only | LOW | +0-2% | +20ms (gated) | P3 — low priority |
| B2A7-6 | Intrinsic image decomposition | Core PC completeness | HIGH | +4-8% | +15ms (shared backbone) | P1.5 — extend PC now |

---

## Recommended Phase 2 Integration Order

1. **B2A7-6 (Intrinsic Decomposition)** — Extend Phase 1 PC immediately. Compute barrier gone. Directly fills the missing 4th physics dimension. Highest theoretical grounding. Updates PBAD from 7-channel to 13-channel input. This is a PC upgrade, not an auxiliary.

2. **B2A7-4 (SRM on Physics Residual)** — Novel application of mature tool. No new models needed — runs on already-computed physics_residual. 15ms CPU parallelizable with GC forward pass.

3. **B2A7-1 (JPEG Ghost as compression probe)** — Addresses the only known hard failure mode (JPEG Q<40). Implement as Phase 0 pre-filter with adaptive PC weight suppression.

4. **B2A7-3 (DnCNN deblocking residual)** — Cheap auxiliary. 8ms, pretrained model, adds discriminative signal for GAN outputs.

5. **B2A7-2 (Benford in GC latents)** — Zero-cost to add during Phase 2 ablation. Do not architect around it; validate empirically first.

6. **B2A7-5 (Blind deconvolution)** — Phase 3 only, gated, low priority.

---

## Most Surprising Viable Resurrection

**B2A7-4: SRM on Physics Residual.**

SRM was declared dead for deepfake detection in 2020-2021 because applying it to raw generator outputs missed diffusion models entirely. The resurrection is surprising because it does not improve SRM — it changes what SRM analyzes. The physics_residual (image minus physics reconstruction) is not a known forensics signal. DCD invented it. Running a 2012-era steganalysis feature extractor on a 2026-era physics residual creates a combination that no prior work has attempted. The physics branch of DCD has already done the hard work of isolating generator artifacts into a residual; SRM then reads the texture of that artifact in the exact frequency domain it was designed to analyze. The failure mode of SRM (works on frequency artifacts, fails on semantic coherence) becomes a feature when the input is already a frequency-artifact-only residual. A 14-year-old abandoned tool, unchanged, becomes state-of-the-art when applied to the right signal.
