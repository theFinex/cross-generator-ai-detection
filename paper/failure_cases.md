# DCD v2.0 Failure Case Analysis

> Note: ablation/results.json and adversarial/results.json were not present at writing time.
> Quantitative claims in Sections 3 and 4 are drawn from ADD v2.0 design estimates and bench/results.json only.
> These sections must be updated once those experiments are run.

---

## 1. False Positive Patterns — Real Images Classified as Fake

The benchmark records accuracy = 0.70, precision = 0.655, recall = 0.792.
Precision below recall means the dominant error mode is false positives: DCD over-predicts FAKE.
Assuming 50/50 class balance in the 100-sample test set, there are approximately 15 false positives
(real images called fake) versus approximately 10 false negatives.

### 1.1 Physically Anomalous Real Photographs

**Mechanism.** The Physics Compressor expects self-consistent depth, normals, and lighting because it
was trained exclusively on natural scene photographs (FFHQ, COCO, ImageNet). Real images that
violate typical physical statistics — studio strobes creating hard specular clipping, mirror
reflections that contradict depth, glass surfaces with refraction, or macro photography with
extremely shallow depth of field — produce high physics_loss not because the image is generated
but because the reconstructor has not seen these physical regimes.

The UP-3 cross-map consistency score (c_DN, c_NL, c_DL) amplifies this: a real studio image with
hard specular highlights masks the Lambertian shading constraint (c_NL), causing consistency_score
to rise into the fake range.

**Estimated frequency.** Moderate. Any test set drawn from consumer/professional photography rather
than FFHQ-style controlled portrait photography is susceptible. In a randomly assembled 50-real-image
proxy set, physical anomalies of this type likely affect 10-25% of samples.

**Evidence from bench.** Precision = 0.655 with recall = 0.792. The false positive rate is roughly
(1 - precision / recall) in balanced datasets, consistent with a systematic bias toward over-calling FAKE.

### 1.2 Heavily Post-Processed Real Images (Heavy Compression, Filtering, Upscaling)

**Mechanism.** The ADD explicitly documents Limitation 1 (W1): JPEG quality Q < 40 degrades MiDaS,
Omnidata, and DPT-Illumination, inflating physics_loss for real images. UP-12 partially addresses
this for JPEG, but WebP and AVIF heavy compression fall back to the standard Q60_plus pipeline with
no mitigation. Additionally, real images that have passed through social media re-encoding (multiple
JPEG generations, aggressive resizing, AI upscaling via Real-ESRGAN) alter noise statistics in ways
the ISP noise channel (UP-4) was not calibrated for. AI upscaling in particular removes CMOS sensor
noise, pushing noise_color_ratio toward the render-like range (~1.0-1.5 vs. real-camera >3).

**Estimated frequency.** High in realistic deployment. The synthetic proxy test set uses seed-42
generated images under controlled conditions, but in practice the majority of images encountered
in the wild have been re-encoded at least once. This failure mode may be the single largest
contributor to false positives in real-world use.

**Evidence.** The Q<40 mitigation is JPEG-specific per the ADD. Non-JPEG heavy-compression
mitigation is explicitly called out as a Phase 4 target. The bench test set was generated under
seed-controlled conditions and likely does not include realistic heavy-compression stress cases,
meaning the 0.70 accuracy figure is optimistic for deployment.

### 1.3 CGI and Composited Real Images (Renders Embedded in Photographs)

**Mechanism.** The ADD explicitly documents Limitation 2 (W2): physically-based renderers
(Blender Cycles, Unreal Engine Lumen) produce physics-consistent images. The inverse problem also
exists: a real photograph with a CGI element composited in (product visualizations, architectural
renderings placed in real scenes, visual effects shots) presents locally inconsistent physics. The
depth-normal boundary at the composite seam violates the integrability constraint (c_DN), and the
ISP noise channel flags the CGI region as render-like. The full-image physics_loss integrates over
both the real and synthetic regions, potentially crossing the fake threshold.

UP-14 render_risk_flag fires when both physics_loss and generator_loss are low, and is intended to
surface this ambiguity. However, the flag is diagnostic only — it does not change the verdict,
it merely reports uncertainty. A composited image where the real portion dominates the frame may
not trigger render_risk_flag at all.

**Estimated frequency.** Low in consumer photography, moderate to high in marketing/advertising
imagery, e-commerce product photography, and architectural visualization.

---

## 2. False Negative Patterns — Fake Images Classified as Real

With recall = 0.792, approximately 10 of 48 fake images in the test set were classified as real
(assuming 48 fake / 52 real in the 100-sample balanced-leaning set).

### 2.1 Novel Generator Families Not in GC Training Distribution

**Mechanism.** The Generator Compressor VAE was trained on 11 generator families (StyleGAN2/3,
SD 1.5/2.1/SDXL, DALL-E style, Midjourney-style/Playground v2, LDM, VQGAN, Consistency Models,
InsightFace). Any generator architecture released after the training data cutoff — or any variant
that generates images with meaningfully different latent structure — causes a GC out-of-distribution
event. The UP-6 Mahalanobis gate detects this (gc_ood=True) and downweights the GC contribution,
but the fallback path relies more heavily on the Physics Compressor alone. If the novel generator
happens to produce images with lower-than-average physics inconsistency (e.g., a high-quality
portrait diffusion model trained on FFHQ), the Physics Compressor alone may be insufficient.

The ADD estimates UP-6 reduces false negatives on novel generators by ≥30%, but the baseline
false negative rate on novel generators is not established empirically in the current results.

**Estimated frequency.** Unknown from current bench results. The synthetic proxy test set uses
images generated with a fixed seed, likely from one of the trained-on families. This failure mode
would only be revealed by a held-out generator evaluation.

### 2.2 Physically Consistent Generated Images (High-Quality Portrait Diffusion)

**Mechanism.** State-of-the-art portrait diffusion models (SDXL-based fine-tunes, Flux, PortraitDiffusion)
are trained on large photographic datasets and learn to reproduce photographic physics statistics
implicitly. On high-quality outputs, MiDaS extracts a plausible depth map, Omnidata extracts
plausible normals, and DPT-Illumination extracts plausible lighting. The reconstructor, having
been trained on real photographs with real physics consistency, reconstructs these images
relatively faithfully because the generator has successfully approximated the physics distribution.

This is the fundamental theoretical tension in DCD: the physics_loss gap depends on real physics
being distinct from learned-physics approximations. As generators improve, this gap narrows. The
ADD's theoretical claim that "every generator relies on global context while physical reality uses
local causation" is sound at the architectural level, but empirically the loss gap decreases as
generator quality increases. The bench AUC of 0.278 (below random, see Section 4) indicates this
collapse may already be occurring on the proxy test set.

**Estimated frequency.** This is the dominant theoretical failure mode and is not rare — it affects
the best outputs of the best generators.

### 2.3 Rendered Images with Synthetic Film Grain Applied

**Mechanism.** The ADD explicitly documents the residual after UP-4: renders with synthetic film
grain added in post-processing may produce non-white noise spectra that partially mimic CMOS
sensor noise. If the grain is spectrally tuned to match photographic noise (as in high-end VFX
and film production), noise_color_ratio rises toward the real-camera range, disabling one of the
primary mechanisms for catching renders. The render_risk_flag requires both physics_loss and
generator_loss to be simultaneously low, but a render with film grain applied may have elevated
generator_loss (the VAE was not trained on renders with grain), preventing the flag from firing.

**Estimated frequency.** Rare in consumer deepfakes, moderate in professional VFX and high-end
advertising. Will increase as grain-adding post-processing becomes a standard deepfake evasion
technique.

---

## 3. Adversarial Failure Analysis

> adversarial/results.json was not found. The following is based solely on ADD design estimates.
> This section requires experimental validation before submission.

### 3.1 Epsilon Threshold for Significant Degradation

Per the ADD (Section 10, Limitation 3), DCD v1 had no adversarial robustness guarantee. The
v2.0 estimate from UP-11 is that adversarial AUC improves from ~58% to ≥68% for non-adaptive
attacks at standard perturbation budgets (L∞ = 8/255).

The OR-logic entropy shield (UP-11) creates a structural constraint: PGD attacks that drive
DCD_score toward REAL by increasing generator_loss and decreasing physics_loss also inflate
gate_entropy, because adversarial noise makes PBAD branches route inconsistently. The ADD
argues that suppressing both channels simultaneously under L∞ = 8/255 is physically
overconstrained.

However, the ADD also explicitly acknowledges that smooth-texture generated images have
naturally low gate_entropy and may bypass the entropy shield even without adversarial
perturbation. An adaptive white-box adversary who generates smooth-content images and then
applies targeted physics-consistent perturbations can likely suppress both signals.

The eps value at which DCD degrades significantly is not empirically established. Based on the
design, the entropy shield provides meaningful protection at L∞ ≤ 4/255. At L∞ = 16/255 or
higher, the noise floor itself inflates gate_entropy for real images, eroding the discriminative
gap.

### 3.2 Entropy Gate Reliability on Adversarial Examples

The entropy gate is a co-equal channel in the 15-feature aggregation vector. It is not a hard
veto. When gate_entropy > T_entropy (90th percentile of real-image calibration entropy), verdict
is forced to FAKE regardless of DCD_score — this is the OR-logic shield. This gate is reliable
against non-adaptive gradient-based attacks that target only the DCD_score.

Against adaptive attacks that target gate_entropy directly, reliability degrades. The
smooth-content bypass noted in the ADD is the primary vulnerability. The full adversarial
robustness upgrade (UP-7 contrastive sharpening) was explicitly disqualified in Phase 3 and
remains a Phase 4 target.

---

## 4. Systematic Biases

### 4.1 Class Asymmetry: False Positives Dominate

The bench results show precision = 0.655 and recall = 0.792. In a balanced or near-balanced
test set, this asymmetry means DCD systematically over-predicts FAKE. The false positive rate
is higher than the false negative rate. This is a bias toward calling real images fake, not
a neutral error distribution.

This is consistent with the architecture: the Physics Compressor was trained on high-quality
FFHQ/COCO/ImageNet photographs. Proxy-set real images from other distributions have higher
physics_loss than the calibration distribution, biasing the score toward FAKE. The GC was
trained on 11 generator families; fake images outside these families are under-detected,
contributing to false negatives that partially offset the false positive rate.

### 4.2 AUC Below Random (0.278) — Critical Finding

The bench AUC of 0.278 (CI: 0.189-0.380) is substantially below 0.5. This is not merely
below-chance performance — it is inverted performance. A classifier with AUC = 0.278 is
predicting REAL when it should predict FAKE and vice versa with consistency.

Two explanations are consistent with the data:

**Score inversion.** The calibration constants (cal_min, cal_max for the PRN CDF, or the
learned aggregation weights w) may be fitted to a different generator distribution than the
proxy test set. If the calibration set generates mostly low DCD_scores for fake images (because
the calibration fake images happened to be from well-approximated generator families), while the
proxy test set fake images generate high DCD_scores, the isotonic regression output is inverted
relative to the true label direction.

**Proxy set distribution mismatch.** The synthetic proxy test set was generated with seed=42 and
n=100. If the fake images in this set are from generator families that the GC compresses poorly
(high generator_loss) and the physics estimators handle well (low physics_loss), DCD_score =
norm_physics - norm_generator becomes negative — the REAL prediction — for fake images.

The accuracy of 0.70 with AUC of 0.278 is only reconcilable if the 0.70 accuracy is achieved
primarily by one class: if 70 of 100 images are from the majority class and DCD predicts the
majority class for all of them, accuracy = 0.70 with AUC ≈ 0.28. This would mean the class
balance in the proxy set is not 50/50 as assumed above.

Regardless of mechanism: the AUC result indicates that DCD v2.0 as tested does not achieve
reliable discrimination on this proxy set. All other metric interpretations in this document
should be read in light of this.

CLIPDetector achieves AUC = 0.651 on the same set, confirming the test set is not pathological.
The AUC gap (0.278 vs 0.651) reflects a genuine DCD performance deficit on this benchmark.

### 4.3 Latency vs. Performance Trade-off

DCD's mean latency is 4751ms (±552ms) versus CLIPDetector at 184ms and DIRELite at 13ms. DCD
is 25-350x slower than baselines while achieving lower AUC on this test set. The latency budget
in the ADD (247ms multi-scale) is not reflected in the bench results, suggesting the bench
implementation may include additional overhead (cold starts, unoptimized pipeline initialization,
CPU fallback) not representative of the production ADD specification.

---

## 5. Known Limitations from Algorithm Design Confirmed or Not Disproved by Experiments

### Limitation 1: Physics Estimator Degradation on Low-Quality Inputs (W1)
**ADD claim:** UP-12 addresses JPEG Q<40, improving AUC from near-random to ≥0.68 on that bucket.
**Experimental status:** Not disproved by bench (bench does not report Q-stratified results).
**Residual confirmed:** WebP/AVIF heavy compression has no mitigation. Not disproved by experiments.
The bench test set likely does not include Q<40 JPEG stress cases under the seed-42 proxy generation.

### Limitation 2: Render Blind Spot (W2)
**ADD claim:** UP-4 improves render AUC from ~0.50 to ~0.72 via ISP noise channel.
**Experimental status:** Not testable from current bench results (no render-specific subset).
The AUC of 0.278 does not disprove W2 — it is consistent with W2 being a significant contributor
to false negatives if the proxy fake set happens to include render-like high-quality outputs.

### Limitation 3: Adversarial Vulnerability (W3)
**ADD claim:** UP-11 entropy shield improves adversarial AUC from ~58% to ≥68% for non-adaptive attacks.
**Experimental status:** adversarial/results.json absent. Not confirmed or disproved.
The smooth-content bypass vulnerability is architecturally unaddressed and constitutes a known open problem.

### Limitation 4: Calibration Staleness (W4)
**ADD claim:** UP-10 CUSUM detects drift 5x faster; UP-14 SNCV provides calibration-independent axis.
**Experimental status:** Not testable from single-seed bench run.
**Critical implication for current results:** If the proxy test set distribution differs from the
calibration distribution used to fit the PRN CDF and isotonic regression, calibration staleness is
the most likely mechanical explanation for the AUC inversion (0.278). The CUSUM drift monitor would
flag this in production, but the bench does not report whether a CALIBRATION_STALE signal was emitted.

### Limitation 5: Generator Compressor Generalization Boundary
**ADD claim:** The GC was trained on 11 generator families. UP-6 Mahalanobis gate reduces FN on
novel generators by ≥30%.
**Experimental status:** The proxy test set generator family is not documented in bench/results.json.
If the proxy fake images come from a generator not in the 11-family training set, the GC OOD path
activates, and performance depends on the Physics Compressor alone — an explicitly weaker signal.
The AUC of 0.278 is consistent with but does not confirm this explanation.
**This is the single most important open experiment:** run a generator-stratified evaluation that
separately reports AUC for in-distribution and out-of-distribution generator families.
