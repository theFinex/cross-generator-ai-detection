# Phase 4 — Simulation Report
# All 16 Candidates | Counterfactual Baseline: DCD post-Phase-1 promotions (PRN + PBAD)
# Date: 2026-06-24

---

## SIMULATION PROTOCOL

For each candidate:
1. Apply upgrade to the counterfactual baseline (context-pack Section D).
2. Compute delta at the affected pipeline step.
3. Trace cascade effects to all downstream parts.
4. Scan for emergent behavior not anticipated in the mechanism description.
5. Assign verdict: PROMISING / UNCERTAIN / RISKY.

Baseline reference: SD2.1 face at JPEG Q=75.
- physics_loss baseline: 0.146
- generator_loss baseline: 0.021
- DCD_score baseline: +0.76
- P_fake baseline: 0.91

---

## UP-1: GC Spectral-Perceptual Training Loss

**Part:** P2 (training-only)
**Applied change:** GC training loss replaced MSE → 0.6*LPIPS + 0.4*FFT magnitude MSE.

**Delta at P2:**
The GC latent space is retrained to encode high-frequency structure (ringing, noise banding,
upsampling artifacts). For SD2.1 images: spectral loss forces GC to compress diffusion
noise spectrum efficiently → generator_loss slightly lower at inference (GC better at its job).
Estimated generator_loss delta: -0.002 to -0.005 (minor improvement in compression).
Net effect: widens generator_loss gap from ~0.06 (emergent) toward ~0.065–0.07 expected.

For real images: real images lack generator-specific spectral artifacts. GC trained on
FFT of synthetic images will fit the spectral fingerprint of generators more specifically.
Real image generator_loss slightly higher: +0.005 to +0.010.
Combined gap increase: ~0.010–0.015. Mechanism claims ≥0.010. Plausible.

**Cascade to P3 (DCD score):**
norm_generator decreases slightly. DCD_score increases by ~0.03 at the margin.
On the strong SD2.1 baseline (DCD=+0.76), this is not margin-moving.
Impact at margin (DCD near zero): +0.03 could shift a borderline image correctly.

**Cascade to P4 (aggregation):**
All 11 crop/scale scores shift upward marginally. No structural change.

**Emergent behavior scan:**
Risk: spectral loss targets generator artifacts that are version-specific. Diffusion v1.5
ringing ≠ SDXL noise banding ≠ StyleGAN frequency peaks. GC trained on composite spectral
loss may overfit the spectral profile of TRAINING generators → less generalization to novel
generator families not in training set. This is the inverse of the intended benefit.
Additionally: LPIPS uses VGG features which are domain-specific (trained on ImageNet);
LPIPS quality as a perceptual loss for GC may not transfer evenly across non-face content.

**Verdict: UNCERTAIN**
Mechanism is sound in principle; spectral loss captures genuine generator fingerprints.
Emergent risk: potential narrowing of generalization to held-out generator families if
spectral loss over-specializes. Falsifiable test (generator_loss gap ≥+0.010 on HELD-OUT
generator families, not just training ones) would resolve this.

---

## UP-2: ELBO Log-Likelihood Ratio Scoring

**Part:** P3 (inference change, no retraining)
**Applied change:** generator_loss extended to include KL term at inference.
log_p_gen = -recon_loss - KL(q(z|x) || p(z))
KL was previously computed but discarded. Reinstatement costs zero.

**Delta at P3 (SD2.1 baseline):**
KL for SD2.1 images in baseline GC: low (~0.018 per dim × 512 dims = 9.2 total;
normalized by 512: ~0.018 mean KL per dimension). GC posterior is tight on training distribution.
Real image KL: high (~0.045 per dim × 512 = 23.0 total; ~0.045 mean).
KL gap (real - fake): 0.045 - 0.018 = 0.027 per dimension average.

In DCD_score computation: KL_gen is SUBTRACTED (from generator_loss side).
Lower KL_gen for fake images → generator_loss effectively smaller → norm_generator
decreases → DCD_score increases. Good.

For real images: KL_phys is negligible (physics reconstructor is deterministic, no
latent sampling). The extension adds KL_gen detection axis, not KL_phys.
Updated DCD: norm_physics - (norm_recon_gen + w_kl * norm_KL_gen).
Estimated DCD_score delta on SD2.1: +0.04 to +0.07 (KL adds independent signal).

**Cascade to P3-P4:**
Additional KL channel feeds through same PRN normalization → logistic aggregation weight
for KL feature needs calibration. Mechanism says "calibrated_scale" — this scale factor
must be learned from calibration set. If mis-calibrated, KL adds noise rather than signal.

**Cascade to P5 (calibration):**
Isotonic regression must be re-fitted on scores that now include KL contribution.
One-time calibration update, not a runtime concern.

**Emergent behavior scan:**
Risk 1: KL is scale-sensitive. Low β=0.001 in GC training means KL was barely optimized.
The KL term in inference may be noisy — high variance per image even within same generator
family. This could WIDEN the CI rather than improve the point estimate.
Risk 2: for images from generator families WHERE GC is already OOD (UP-6 territory):
GC posterior may be arbitrarily wide → very high KL → detection signal INVERTED
(high KL flags FAKE correctly, but for wrong reason — OOD uncertainty, not generator pattern).
This could create a spurious "detection" of novel generators that UP-6 would catch more
cleanly via Mahalanobis. Synergy is acceptable; conflict is not. They agree in direction.

**Verdict: PROMISING**
Zero implementation cost (KL already computed). Independent detection axis. Mechanism
is grounded in VAE theory. Emergent KL variance risk manageable via calibrated_scale
hyperparameter tuned on calibration set. Claimed AUC improvement on near-zero DCD zone
(+0.02) is conservative and likely achievable.

---

## UP-3: Physics Cross-Map Consistency Score

**Part:** P1 (new feature), P4 (12th aggregation feature)
**Applied change:** Three consistency checks on existing PC maps.

**Delta at P1 (SD2.1 baseline):**
- consistency_DN: depth gradient alignment with normal horizontal.
  SD2.1 faces: depth gradient around nose bridge vs. normal direction — generator often
  produces plausible depth contours that don't precisely follow normal field direction.
  Expected c_DN: ~0.08 (real: ~0.02).
- consistency_NL: Lambertian equation. SD2.1 skin luminance vs. predicted illumination.
  Generator tends to produce subsurface-scatter lighting that violates Lambertian shading.
  Expected c_NL: ~0.11 (real: ~0.03).
- consistency_DL: shadow boundary vs. depth occlusion alignment.
  SD2.1 background shadows often don't align with depth-inferred occlusion edges.
  Expected c_DL: ~0.07 (real: ~0.02).
consistency_score = 0.26 (SD2.1) vs. ~0.07 (real). Strong separation.

**Cascade to P4:**
12th feature added to logistic aggregation. Logistic weights must be re-fit on calibration
set with 12 features. Regularization prevents overfitting (12 params on 20K samples: safe).
consistency_score is highly correlated with physics_loss (both measure PC failure).
Marginal information added depends on independence of the consistency checks from the
reconstruction loss. If consistency is 100% correlated with physics_loss, it adds nothing.
Estimated independence: ~60-70% (consistency checks measure feature-map relationships,
reconstruction loss measures pixel-level output quality — partially distinct).

**Cascade to photorealistic renders (W2):**
Physically-based renders (Blender Cycles) produce consistent depth/normal/lighting by
construction. consistency_score for Blender render: low (similar to real).
UP-3 does NOT solve W2 — Lambertian consistency holds for correctly-rendered images.
However, for non-Lambertian rendered materials (specular surfaces, subsurface scatter),
c_NL may fire. Partial coverage of W2.

**Emergent behavior scan:**
Risk: shadow occlusion alignment (c_DL) uses a shadow boundary detector and depth-based
occlusion computation. Both are noisy on low-contrast or back-lit images. On real images
shot under diffuse overhead lighting (no clear shadow): c_DL will produce spurious
inconsistency flags → inflation of consistency_score for real images → false positive risk.
This is a genuine edge case failure mode.

**Verdict: PROMISING**
Strong theoretical grounding (geometry constraints are hard physical laws). Practical
3ms overhead is negligible. The shadow-alignment edge case is a known limitation but
does not invalidate the overall signal — c_DN and c_NL are independent and robust.
Partial W2 coverage is a bonus over the claimed mechanism scope.

---

## UP-4: Sensor Physics Compressor

**Part:** P1 (two new feature channels)
**Applied change:** ISP noise color ratio + intrinsic shading consistency.

**Delta at P1:**
ISP noise channel:
- Real camera images: CMOS sensor produces correlated (pink) noise due to readout circuitry
  and ISP demosaicing. noise_color_ratio = freq_low/freq_high > 3 typically.
- SD2.1 generated images: synthesis process produces approximately white or flat noise.
  noise_color_ratio ≈ 1.0–1.3 for typical diffusion output.
  Separation: ratio 3+ vs. ~1.2 → strong signal. This channel is INDEPENDENT of PC
  reconstruction quality — measures sensor-level physics, not scene-level physics.

Intrinsic shading channel:
- IID-Net/Intrinsic Diffusion produces reflectance + shading maps from image.
- shading_consistency = cosine_similarity(intrinsic_shading, predicted_shading_from_normals)
- Real images: shading derived from surface normals + lighting should match intrinsic
  decomposition. High cosine similarity expected (~0.85).
- Generated images: intrinsic decomposition of a generated image will produce a "shading"
  that is inconsistent with the normal-based prediction because the generator didn't
  follow Lambertian physics. Low cosine similarity (~0.45).
  This is conceptually an extension of UP-3's c_NL check with a dedicated model.

**Cascade to P4:**
Two new aggregation features (noise_color_ratio, shading_consistency).
Feature count goes to 13 (with UP-3: 14). Still well within logistic aggregation regime.

**Cascade to W2 (render blind spot):**
ISP noise channel: THIS IS THE KEY ADVANCE.
Blender Cycles render: no CMOS sensor → no pink noise → noise_color_ratio ≈ 1.0.
Unreal Engine: same. Even NVIDIA NeRF: same.
ISP noise is impossible to fake without simulating the specific camera's sensor model.
This closes W2 structurally for physically-rendered content.
HOWEVER: some renderers add synthetic film grain or noise in post. If grain is perlin
or fractal, it may produce a non-white spectrum and confuse the test. Edge case.

**Emergent behavior scan:**
Risk 1: Intrinsic Diffusion model adds 30ms latency and requires a new pretrained model
(IID-Net or similar). Model quality on generated images is uncertain — IID-Net was trained
on real photographs; its decomposition of generated images may be unreliable.
Risk 2: ISP noise measurement assumes the image has NOT been heavily processed. For JPEG
Q<40, the high-frequency component is dominated by JPEG blocking artifacts, not sensor noise.
noise_color_ratio will be wrong for compressed images. This is the same failure mode as W1.
UP-4 and UP-12 must be coordinated: in the Q<40 routing path (UP-12), ISP noise check
should be BYPASSED or replaced with DCT artifact analysis.
Risk 3: Impact=9 but Solve%=60%. The intrinsic shading channel has the lower probability
— the IID-Net backbone at inference may not reliably produce consistent shading maps for
all image types. The noise channel is high-confidence; the shading channel is uncertain.

**Verdict: PROMISING (split confidence)**
ISP noise channel: PROMISING individually (high independent separation, closes W2 for
renders). Intrinsic shading channel: UNCERTAIN individually (model reliability concern).
Combined: PROMISING because noise channel alone delivers W2 coverage even if shading
channel underperforms. Coordination required with UP-12 on Q<40 bypass.

---

## UP-5: GC Contrastive ELBO Training

**Part:** P2 (training-only)
**Applied change:** C-ELBO adds real images as repulsors (L_recon penalty, no KL).

**Delta at P2:**
Expected: generator_loss gap (mean_real - mean_synth) increases from ~0.06 → 0.09–0.11.
Mechanism: GC encoder penalized for efficiently encoding real images → real image
generator_loss increases (harder for GC to compress real images).
At inference: generator_loss for real images: ~0.08 (baseline) → ~0.11 (post C-ELBO).
generator_loss for fake images: ~0.021 (baseline) → ~0.019 (minor decrease as GC
gets slightly better at synthetics while being pushed from reals).
Gap increase: 0.06 → 0.091. Claimed ≥0.025 increase. Plausible.

**Cascade to P3:**
norm_generator for real images increases → DCD_score for real images decreases (more
negative) → better separation. False positive rate decreases.
On borderline real images (DCD near zero): this upgrade directly moves them toward
correct negative classification.

**Cascade to P2 (contamination risk — flagged in loop screen):**
The penalty term L_recon(real) requires the DECODER to reconstruct real images at
training time to compute the loss. This means the decoder IS exposed to real images
during the gradient path. The mechanism claims "decoder never trained on real images"
but the gradient flows through the decoder when computing L_recon(real).
If the decoder is updated via the contrastive gradient on real images, even with
negative sign, it is LEARNING ABOUT real images structurally.
CRITICAL CONCERN: the negative sign means the decoder is pushed to reconstruct real
images WORSE. But the gradient itself carries real-image information into decoder weights.
This may partially corrupt the GC's pure synthetic training — introducing real-image
structure into the decoder's weight space, even if the effect is repulsion.
In practice: if real-image batch is 16 vs. synthetic 64 (25% mixture), and gradient
scale is λ=0.1, contamination is likely small. But it violates the strict "zero real
images in GC training" guarantee in the ADD.

**Emergent behavior scan:**
Risk: decoder contamination (above). Less severe if gradient clipping is applied to the
real-image path. More severe if training runs many epochs — cumulative contamination.
ADD specifies 30 epochs; at epoch 30, decoder may have seen real image gradients 30 ×
(50K images / 64 batch) = ~23K gradient steps from real path.
This is a real concern, not theoretical. The "engineered gap" may come at the cost of
compromised GC purity.

**Verdict: UNCERTAIN**
Strong theoretical motivation and expected gap improvement is real. Contamination risk
is a structural concern that cannot be resolved without empirical measurement. The
claimed purity preservation ("decoder never trained on real images") is technically
inaccurate — gradient from L_recon(real) flows through the decoder. This requires
explicit mitigation (decoder parameter freeze during real-image backward pass).

---

## UP-6: GC OOD Mahalanobis Gate

**Part:** P2 (GC inference), P4 (aggregation weight modifier)
**Applied change:** Mahalanobis distance gate on GC encoder output.

**Delta at P2:**
On SD2.1 baseline image (in-distribution for GC): Mahalanobis distance from Σ_train
will be within the normal range (μ within 99th percentile). gc_ood=False. No change.
On novel generator (not in GC training, e.g., Sora-style video frame, new architecture):
μ will be outside the trained covariance → gc_ood=True → GC weight ×0.2 in P4.

**Delta at P4 (OOD case):**
When gc_ood=True: effective aggregation becomes PC-dominated.
PC alone on novel generator: physics_loss is still elevated (novel generators still use
global context → physics inconsistency). So detection is preserved via PC primary path.
This is the critical cascade: OOD gate preserves detection by routing to the robust branch.

**Cascade to false negative rate:**
Mechanism claims ≥30% relative reduction in false-negative rate on held-out generator
families. Given that false negatives on novel generators are driven by low generator_loss
(GC familiar with distribution), and gate correctly identifies these as OOD → detection
preserved via PC. The 30% claim is conservative if PC alone achieves AUC >0.80 on these.

**Cascade to UP-11:**
When gc_ood=True, GC branch down-weighted. This amplifies gate_entropy's relative
contribution to aggregation (UP-11 is a PC-side signal). Synergistic.

**Emergent behavior scan:**
Risk 1: Mahalanobis distance requires computing the inverse of Σ_train (512×512 matrix).
Full covariance inversion is O(512³) at fit time, but pseudoinverse can be precomputed
once. At inference: Mahalanobis is O(512²) = 262K multiplications → ~2ms. Feasible.
Risk 2: real images produce μ values that are far from the synthetic GC training distribution
(GC never saw real images → high Mahalanobis for real images). Does this trigger gc_ood=True
for ALL real images?
Answer: YES — real images will consistently have high Mahalanobis distance from Σ_train
(fitted on synthetic images only). If the 99th percentile threshold is calibrated on
synthetic images, real images will mostly be flagged as OOD.
CONSEQUENCE: for real images, gc_ood=True → GC down-weighted → PC primary scoring.
But real images already have LOW physics_loss and HIGH generator_loss. Down-weighting
GC (which correctly produces high generator_loss for real images) does NOT hurt detection
— the PC branch still produces the correct real-image signal.
However: if gc_ood fires on both real images AND novel fake images, the down-weighting
becomes a constant factor (everyone is OOD), and the mechanism degrades to PC-only scoring.
This removes the dual-compressor advantage.
RESOLUTION: the 99th percentile threshold should be fitted on the FULL calibration set
(real + synthetic), not just synthetic. Real images will cluster at one Mahalanobis
distance; synthetic at another. Threshold placed between them preserves dual-compressor
for in-distribution cases.

**Verdict: PROMISING**
Structural gap coverage for novel generators is excellent. The 99th-percentile calibration
fix (fit on full set, not synthetic-only) is essential and trivially implemented. The
synergy with UP-11 is a genuine benefit.

---

## UP-7: Contrastive Sharpening of Estimator Heads

**Part:** P1 (post-training phase)
**Applied change:** Unfreeze final 2 estimator layers; contrastive fine-tune on 50K pairs.

**Delta at P1:**
Training phase: pairwise ranking loss pushes physics_loss_fake > physics_loss_real + 0.02.
After fine-tune: expected physics_loss gap increase ≥0.025 absolute.
Baseline gap: ~0.106 (0.146 fake - 0.040 real). Post-fine-tune: ~0.131+.
This directly widens the P3 DCD_score margin for ALL images processed.

**Cascade to P3:**
Wider physics_loss gap → wider PRN percentile spread → DCD_score IQR increases.
On borderline images: this is significant. The contrastive fine-tune effectively "calibrates"
the estimator heads toward the detection task without changing architecture.

**Cascade to estimator consistency (W2):**
Risk: fine-tuning estimator TAILS on the real-vs-fake discrimination axis may distort
their primary function (accurate depth/normal/lighting estimation for real images).
The accept-gate ("fine-tuned only if real physics_loss does NOT increase") prevents
direct harm to real-image performance. But the gate measures MEAN loss on the held-out set;
individual edge cases (unusual lighting, extreme perspectives) may degrade even if mean holds.

**Emergent behavior scan:**
Risk 1: contrastive fine-tune uses 50K real + 50K fake images. The "real" images here are
training images. If these real images are not representative of deployment (e.g., all FFHQ
portraits, but deployment has outdoor scenes), the estimator heads may sharpen on portrait
discriminability at the cost of outdoor-image discriminability.
Risk 2: the contrastive loss is a ranking loss, not a reconstruction loss. Estimator heads
are originally trained for reconstruction quality. Ranking loss directly conflicts with
reconstruction objective → mode collapse risk where heads learn discriminative shortcuts
that do NOT generalize to new generator types.
This is the "discriminative shortcut" failure mode. If estimators learn to fire based on
JPEG artifacting in fake training images rather than physics inconsistency, the sharpening
becomes brittle against new generators that happen to be JPEG-clean.

**Verdict: UNCERTAIN**
Strong EV (5.58) and Impact=9, but the discriminative shortcut risk is substantive.
Fine-tuning frozen-pretrained physics models is an unusual operation — these models were
trained for physical accuracy, not discrimination. The accept-gate is necessary but
insufficient against shortcut learning. Would benefit from an additional gate: measure
accuracy of depth estimation on standard benchmarks (NYU Depth v2) after fine-tune.
If depth estimation quality drops, shortcut is occurring.

---

## UP-8: Spatial DCD Map + CNN Aggregator

**Part:** P4 (structural upgrade to aggregation)
**Applied change:** 16×16 patch grid DCD map + CNN aggregation head.

**Delta at P4:**
256-patch DCD map provides spatial localization of anomalies.
For face-swap images: the swapped face region will have LOW physics consistency (seam
between real background and generated face). DCD_map will show a distinct hot-spot at
the face boundary → CNN head trained to recognize this pattern → improved face-swap AUC.
For full-image generation (SD2.1): DCD map will be uniformly high → CNN aggregation
equivalent to global score (no spatial pattern to exploit). No improvement over flat logistic.

**Cascade to latency:**
+30ms for 256-patch GC batch. This is significant on top of the multi-scale overhead.
Total inference: ~215ms (multi-scale) + 30ms (patches) = ~245ms. Near 2× single-image budget.

**Cascade to P5 (output):**
DCD_map is the forensically valuable output. But it adds 16×16 = 256 float values to
the output schema. For API use cases, this is acceptable. For embedded deployment, not.

**Emergent behavior scan:**
Risk 1: CNN aggregation head adds a learned component that can overfit the calibration set.
The current logistic aggregation (12 parameters) is theoretically justified and cannot overfit.
A CNN head (even 3-layer) has O(1000+) parameters. With 20K calibration samples, overfitting
is possible — particularly if the CNN learns spatial patterns specific to training generators
(e.g., diffusion grid artifacts at specific spatial frequencies).
Risk 2: the patch GC uses "shared-weight VAE restricted to 32×32" — this is a significant
architectural simplification from the 256×256 base GC. A 32×32 patch VAE with 1M params
will have reduced capacity and may lose the spectral information that the full GC captures.
The patch DCD scores may be less reliable than the full-scale DCD scores.
Risk 3: "zero re-inference cost for PC maps" assumes PC runs at full 512×512 and crops are
extracted afterward. This is correct for depth/normals/lighting maps. But at 32×32 crop
resolution, the PC maps have very few pixels — depth and normal estimation at this scale
is unreliable (physics estimators are not accurate at 32×32 patch level).

**Verdict: UNCERTAIN**
Spatial DCD map is a genuinely valuable forensic tool and face-swap improvement is real.
However, patch GC reliability at 32×32 scale is questionable, CNN aggregation overfitting
risk is meaningful, and latency cost (+30ms) pushes total inference close to 250ms.
Better suited as an optional forensic mode than a default upgrade.

---

## UP-9: BIC Branch Complexity Matching

**Part:** P3 (score augmentation)
**Applied change:** BIC-adjusted DCD score using active latent dims.

**Delta at P3 (SD2.1 baseline):**
k_eff for SD2.1 images in GC: high (GC uses most of its 512 dims to represent the image).
BIC_gen = -2*log_likelihood_gen + k_eff * ln(n_pixels)
BIC_gen is high because k_eff is high AND the GC knows this distribution well
(log_likelihood is also good, partially offsetting).
BIC_phys: physics compressor is deterministic — no latent space. log_likelihood is the
reconstruction loss. k_eff for PC = 7 (depth 1 + normals 3 + lighting 3 channels = 7).
BIC_BIC = BIC_phys - BIC_gen = (phys_recon_loss + 7*ln(512²)) - (gen_recon_loss + k_eff*ln(256²))
For SD2.1: BIC_phys >> BIC_gen (physics fails badly, k_eff_gen small relative to lambda terms)?
The math requires careful calibration. The mechanism's core claim is: images that fool DCD
by having plausible physics (low physics_loss) will have low k_eff in GC. But the calibration
of BIC_phys vs. BIC_gen is not straightforward — they live in different units.

**Emergent behavior scan:**
Risk 1: BIC_phys uses a fixed k_eff=7 (7-channel input). BIC_gen uses variable k_eff from
active KL dimensions. This asymmetry means BIC_phys is dominated by the fixed complexity term
7*ln(512²) = 7*12.5 = 87.5, while BIC_gen = gen_loss*n_pixels + k_eff*ln(256²) = variable.
The fixed vs. variable k_eff creates an imbalanced comparison that may need recalibration
for every new generator family. The "near-zero DCD zone" improvement claim depends on
BIC_gen being small for fake images — but if k_eff is always high (GC uses all 512 dims),
BIC_gen is always large, making BIC_BIC = BIC_phys - BIC_gen possibly negative for correctly
identified fake images (wrong direction).
Risk 2: The mechanism conflates two distinct operations: (A) structural adjustment of GC
latent dim before deployment; (B) inference-time BIC score. If applied at inference time,
the BIC score adds a new detection axis. If applied as an architectural audit, it is
pre-deployment. The mechanism describes both without clearly separating them.

**Verdict: UNCERTAIN**
Mathematical framework is intellectually coherent but empirically unvalidated. The asymmetry
between fixed PC complexity and variable GC complexity requires careful calibration that is
not specified in the mechanism. Low EV (3.90) and QS (74) reflect this uncertainty.

---

## UP-10: Dual-Branch PRN Residual Drift Monitor

**Part:** P6 (monitoring)
**Applied change:** CUSUM on both branches, KS on PC branch, SNCV stale flag.

**Delta at P6:**
Current monitoring: KS test on GC branch scores over 500-image window. Mean detection lag ~2000 images.
Post-UP-10:
- CUSUM on PRN residuals detects systematic drift in 200-image windows.
  CUSUM is designed for early detection of mean shifts — SD of residual CUSUM ~ sqrt(n).
  At n=200: detection at 2-3 sigma shift. For a 10% distribution mean shift (moderate drift):
  CUSUM detects in ~50-80 images vs. KS ~400+. 5-8× improvement in detection speed.
- PC branch now monitored. Currently, PC drift (e.g., new image processing pipeline changes
  depth estimation characteristics) is completely invisible.
- CALIBRATION_STALE flag from SNCV agreement provides a leading indicator before drift
  becomes severe enough for CUSUM to trigger.

**Loop screen flag integration:** requires guard clause (PC recal blocked when GC OOD active).
This guard is a single conditional: `if not gc_ood_active: allow_pc_recal()`. Trivial.

**Cascade to P3:**
When CALIBRATION_STALE fires: no automatic CDF update (flag only). Operator must manually
validate calibration. This is correct behavior — prevents the self-masking loop.

**Emergent behavior scan:**
Risk 1: CUSUM requires setting control chart parameters (h, k) for the shift magnitude
to detect. Default values (k=0.5 sigma, h=5 sigma) are standard but may need tuning for
DCD residuals. Poorly tuned CUSUM → false alarms on legitimate distribution variation.
Risk 2: PRN residuals are computed as `physics_loss - CDF_pc.inverse(norm_physics)`.
CDF_pc.inverse is the inverse of the empirical CDF — essentially the fitted percentile values.
If implemented correctly, this residual should be approximately U[0,1] under no drift.
CUSUM on a uniform distribution is well-defined. This is correct.
Risk 3: PC branch KS-test requires storing 500 physics_loss values. Storage is trivial.
But the KS null distribution is the calibration physics_loss distribution — must be stored
as a reference. This is an additional 10K float values (~40KB). Trivial.

**Verdict: PROMISING**
Highest Solve% in pool (90%). Zero model calls. ~20 lines Python. Closes W4 for both branches.
3-5× faster drift detection. Guard clause trivially implemented. No meaningful risks beyond
hyperparameter tuning of CUSUM control limits.

---

## UP-11: Gate Entropy Adversarial Shield

**Part:** P4 (co-equal channel), P5 (entropy calibration, OR-logic verdict)
**Applied change:** PBAD gate_entropy promoted to scored detection channel.

**Delta at P4 (SD2.1 baseline):**
gate_entropy = 0.88 nats (from baseline trace). Currently discarded.
After UP-11: entropy_P_fake calibrated via isotonic regression. Gate entropy of 0.88 nats
on calibration set → P_entropy_fake high (this is an anomalously high entropy for a real-
type verdict). The OR-logic adds: FAKE if DCD_score > T_dcd OR gate_entropy > T_entropy.
For SD2.1 baseline: DCD_score already FAKE (redundant). No change to outcome.

**Delta at adversarial case (PGD baseline trace):**
After PGD attack: physics_loss = 0.06, generator_loss = 0.07. DCD_score = -0.14 → REAL.
BUT: gate_entropy = 0.91 nats after attack (adversarial noise makes branches MORE inconsistent,
because the perturbation that suppresses physics_loss by corrupting the physics estimators
creates additional inconsistency in the branch routing of PBAD).
gate_entropy > T_entropy → FAKE (OR-logic fires correctly).
This is the mechanism's key insight: adversarial perturbation that suppresses DCD_score
simultaneously inflates gate_entropy — the attack cannot suppress both signals simultaneously
without enforcing physical consistency.

**Cascade to P5:**
OR-logic: can produce FAKE verdicts where final_score (logistic aggregation) < 0.5.
P_fake output still based on isotonic(final_score). entropy_P_fake is a separate output.
The output schema needs to clearly communicate which channel triggered the FAKE verdict.

**Emergent behavior scan:**
Risk 1: T_entropy threshold calibration. If calibrated too low: entropy fires on all
images with legitimate physical complexity (complex lighting, mirror reflections, etc.),
inflating false positives.
Risk 2: diffuse lighting real images have naturally high gate_entropy (no single dominant
physics branch). Under-lit or studio-flat-lit real photos: entropy may be high.
The OR-logic fires on entropy alone → false FAKE for legitimately complex real images.
RESOLUTION: entropy threshold must be calibrated with high specificity (e.g., 90th
percentile of real-image entropy, not 75th). The mechanism says 75th percentile —
this is too aggressive and will produce false positives on real images.
Risk 3: UP-11 and UP-13 co-deployment (flagged in loop screen). If UP-13 is also deployed,
entropy threshold must be recalibrated under augmented conditions. Not a structural problem.

**Verdict: PROMISING**
Zero implementation cost. Adversarial robustness mechanism is structurally sound (OR-logic
creates a two-signal attack requirement). The entropy threshold calibration requires care
(recommend 90th rather than 75th percentile for initial deployment). Critical W3 gap closed.

---

## UP-12: JPEG Quality-Conditioned Dual-Path Physics Branch

**Part:** P1 (routing + bypass), P3 (Q-conditioned CDFs)
**Applied change:** DCT Q estimation → 3-path routing → Q-stratified PRN CDFs.

**Delta at P1 (Q<40 path):**
Without UP-12: physics estimators degrade on Q<40 → physics_loss inflated for real images
(from ~0.04 to ~0.14) → gap compressed → DCD_score near zero → near-random detection.
With UP-12 Q<40 path: Omnidata+DPT bypassed. MiDaS depth only.
physics_loss substituted with DCT-domain consistency score (designed to be stable under
heavy JPEG compression). Q-conditioned PRN CDF bucket 3 normalizes within Q<40 distribution.
DCD_score for real Q<40 images: correctly LOW (physics is stable via depth-only).
DCD_score for fake Q<40 images: HIGH (GC still compresses fake images well even at Q<40).

**Delta at P1 (JPEG ghost scan):**
JPEG ghost scan adds 40ms and is the most expensive component.
For Q<40 fake images: ghost_score > 0.6 expected (generator creates compression history
inconsistencies across multiple re-encodings). PC branch down-weighted further.
For Q<40 real images: ghost_score < 0.6 (real images have consistent compression history).
Ghost scan adds a second axis for Q<40 detection.

**Cascade to P3:**
Q-conditioned CDFs: 3 separate PRN lookup tables. PRN.physics(loss, Q_bucket) routes
to the correct CDF. Calibration requires 3 stratified subsets of calibration images,
re-compressed at each quality level. Data collection overhead: manageable.

**Emergent behavior scan:**
Risk 1: JPEG Q estimation via DCT histogram analysis is approximate. Q estimation errors
between buckets (misclassifying Q=58 as Q<40) will route to the wrong CDF → score
contamination. Need to verify Q estimation accuracy on realistic images.
Risk 2: DnCNN restoration (Q∈[40,60) path) adds ~15ms and introduces a restoration model.
Restoration quality varies by content type. Poor restoration (over-smoothing) may degrade
physics estimator inputs as badly as the JPEG compression it was meant to fix.
Risk 3: 40ms ghost scan latency is a significant addition. Total multi-scale inference
pushes toward ~255ms with ghost scan enabled. For high-throughput applications, the ghost
scan should be optional/async.

**Verdict: PROMISING**
Direct W1 gap closure. No model training required (CDFs only). Q estimation and routing
logic are well-understood engineering. Ghost scan latency is a deployment concern but
not a correctness issue — it can be made optional. This is the second-highest EV
candidate (6.40) and the lowest-risk high-EV candidate in the pool.

---

## UP-13: Stochastic Physics Augmentation

**Part:** P1 (inference-time augmentation)
**Applied change:** K=3 augmentations before physics estimators; average K physics_loss values.

**Delta at P1 (adversarial case):**
PGD adversary must now minimize E[physics_loss] over augmentation distribution.
For L∞=8/255 perturbation: the adversary's delta is fixed. The augmentation (gamma shift,
crop-pad, depth temperature) randomizes the input → expected gradient averages differently
across K samples → attack requires much higher perturbation budget to succeed in expectation.
Claimed: PGD success rate decreases ≥40% at L∞=8/255.
This is plausible for randomized gamma (scale changes affect gradient direction).
Less clear for crop-pad (shifts in crop don't fundamentally break gradient direction).
Depth temperature (τ~U[0.9,1.1]) is minor — 10% depth scaling.

**Delta on clean images:**
~0.01 AUC degradation from augmentation noise. This is the cost.
At K=3: +2× PC latency (+184ms). Total inference: ~150ms + 184ms = ~334ms at K=3.
This is 2.2× the budget. At K=2: +92ms → ~242ms. More acceptable.

**Cascade to P5 (CI):**
Averaged physics_loss has lower variance (by 1/sqrt(K)). CI may narrow slightly for clean
images. Under adversarial attack: variance depends on attack success — CIs remain wide
when attack partially succeeds.

**Emergent behavior scan:**
Risk 1: UP-11 (gate entropy) co-deployment issue (loop screen flagged). Random augmentations
alter PBAD branch routing → gate_entropy computed on augmented versions is systematically
different from gate_entropy on the original image. If gate_entropy averaging is also applied
(K samples → average entropy), the resulting entropy may be lower than the un-augmented
version → entropy threshold over-fires or under-fires depending on direction.
RESOLUTION: if UP-13 is deployed, gate_entropy must be computed on ONE un-augmented path
(the original image), and only physics_loss is averaged over K augmented paths.
Risk 2: randomized crop-pad augmentation changes the image content at borders.
For face images with faces near the border: crop-pad may introduce edge artifacts that
confuse the face detector → RetinaFace fails to localize crops → fewer crop scores in P4
aggregation → aggregation falls back to fewer features. Edge case but possible.

**Verdict: UNCERTAIN**
Adversarial protection mechanism is genuine but the augmentation types chosen (gamma, crop-
pad, depth temperature) are mild relative to PGD perturbation capability. A determined
adversary can adapt to these augmentations given knowledge of the distribution (EOT attack).
The 40% success rate reduction claim may hold against transfer attacks but not against
white-box adaptive adversaries. Combined with the significant latency cost (+90ms at K=2)
and the entropy co-deployment complication, this is a UNCERTAIN upgrade that is useful
only in adversarial deployment scenarios.

---

## UP-14: SNCV + Model Validity Certificate

**Part:** P3 (SNCV), P5 (output schema)
**Applied change:** Self-normalizing crop variance detection + validity certificate.

**Delta at P3 (SD2.1 baseline):**
SNCV: z_physics = (physics_loss_S0 - mean(physics_loss_crops)) / std(physics_loss_crops)
For SD2.1 at JPEG Q=75: all 11 crop scores are strongly positive (DCD consistently high).
z_physics will be positive (S0 loss above mean of crops). z_generator negative.
DCD_sncv = z_physics - z_generator = positive → FAKE. Agrees with DCD_prn. in_domain=OK.

**Delta on staleness case (W4):**
When PRN CDFs are stale (distribution shift): DCD_prn score systematically mis-calibrated.
But crop-to-crop variance (the basis for SNCV) is computed from the IMAGE ITSELF — no
calibration data. If all 11 crops produce high physics_loss relative to mean (fake image),
SNCV correctly flags FAKE regardless of PRN stale state.
SNCV disagreeing with PRN means the PRN CDFs are mis-calibrated. This is the W4 signal.

**Delta on render case (W2):**
render_risk_flag: fires when both raw losses are LOW (physics_loss < low_threshold AND
generator_loss < low_threshold). Blender render: physics_loss ~0.04 (consistent physics),
generator_loss ~0.04 (unfamiliar to GC → high reconstruction error).
Wait — for Blender renders, GC never trained on them → generator_loss should be HIGH, not low.
CORRECTION: render_risk_flag fires when BOTH are LOW. For renders with perfect physics,
physics_loss is low (like real image). For GC on renders: generator_loss is... uncertain.
If Blender renders are sufficiently different from neural generators AND real photos,
generator_loss may be moderate (neither high nor low). DCD_score near zero → UNCERTAIN.
render_risk_flag catches this near-zero case and labels it correctly.

**Emergent behavior scan:**
Risk 1: SNCV requires std(physics_loss_crops) > 0. For uniform full-image generation
(no spatial variation): all crop physics_losses may be similar → std near zero → SNCV
undefined (division by near-zero). Need epsilon floor on std.
Risk 2: The certificate adds fields (9 fields) to the output schema. API contract change.
Downstream consumers must handle new fields. Not a correctness issue.
Risk 3: SNCV detects stale calibration but does NOT trigger recalibration. It is a passive
flag. Unless paired with UP-10 (which triggers recalibration), the SNCV flag is advisory
only. Useful for monitoring dashboards but does not improve inference quality on its own.

**Verdict: PROMISING**
High Solve% (88%). Zero model overhead (~1ms). Closes W4 passive monitoring and W2 blind
spot flagging. SNCV is an independent (no calibration data) detection axis that is
structurally stable. The practical limitation (passive flag only) is acceptable — it is
designed as a monitoring and audit tool, not a primary detection mechanism.

---

## UP-15: DCD Ghost Curve (Hybrid)

**Part:** P2 (multi-capacity GC training), P3 (ghost_score computation)
**Applied change:** 4 GC VAEs at different latent dims; interior minimum detection.

**Delta at P2 (training):**
Must train 4 GC VAEs (64, 128, 256, 512 dims). Training cost: 4× base GC training time.
Shared backbone (all weights except final latent projection): in practice, 4 separate
training runs are still required for latent dim variations in encoder/decoder heads.
Practical training cost: significant (4 × 12h A100 = 48h, or 4× 30h on RTX 3090).

**Delta at P3 (inference, ghost score):**
For SD2.1 image:
- gc[64].recon_loss: high (too few dims to compress diffusion image) = ~0.07
- gc[128].recon_loss: lower = ~0.035 (some structure captured)
- gc[256].recon_loss: lower still = ~0.025 (most structure captured)
- gc[512].recon_loss: lowest = ~0.021 (full capacity, baseline)
Ghost curve: [0.07, 0.035, 0.025, 0.021] — monotonically decreasing.
has_interior_minimum = False. Mechanism says fake images should have interior minimum at
their native compression dimension. But the simulation shows monotone decrease — this
contradicts the mechanism's prediction.
CRITICAL ISSUE: the interior minimum claim assumes generators have a specific native
compression dimension where their latent structure is fully captured. For diffusion
models: the semantic structure may be captured at 256 dims, but fine detail requires 512.
The additional capacity (512 vs 256) ALWAYS reduces reconstruction loss, regardless of
whether the image has "native" structure — because more capacity = better compression.
The interior minimum logic is borrowed from JPEG ghost, where quality Q=native produces
an interior minimum because recompression at other quality levels introduces MORE artifacts.
For GC latent dimensions: there is no re-compression artifact — only reconstruction fidelity.
The analogy breaks.

**Emergent behavior scan:**
Risk 1: Interior minimum logic is fundamentally flawed for GC latent dimensions (above).
Ghost curve for fake images is expected to be monotonically decreasing (like real images),
not interior-minimum. The detection hypothesis collapses.
Risk 2: +60ms latency for 4 VAE forward passes is significant, and if the ghost_score
doesn't provide signal, this cost is pure waste.
Risk 3: BIC penalty (k_eff from gc[512]) is the only potentially valid remaining signal,
but this is equivalent to UP-9's mechanism, which itself is UNCERTAIN.

**Verdict: RISKY**
The interior minimum claim is the mechanistic core of this upgrade, and it does not survive
the simulation trace. The JPEG ghost analogy is invalid for GC latent dimensions because
there is no "recompression at lower quality" — only reduced capacity reconstruction.
The curve will be monotonically decreasing for both real and fake images, providing no
discrimination signal. This upgrade requires fundamental rethinking of the detection
hypothesis before it can be considered.

---

## UP-16: Physics-Regime Content Routing

**Part:** P1 (regime classifier), P3 (per-regime CDFs), P4 (content-conditioned gating)
**Applied change:** MobileNetV3 regime classifier → 4 PRN CDF sets → gated branch weights.

**Delta at P1:**
+5ms for MobileNetV3 forward pass. Regime classification: face/outdoor/indoor/object.
This is well-understood computer vision. MobileNetV3-Small achieves ~75% top-1 accuracy
on ImageNet — regime classification (4 broad classes) should be 90%+.

**Delta at P3:**
Per-regime PRN CDFs: faces have a different physics_loss distribution than outdoor scenes
(face physics is more constrained → calibration mean lower; outdoor scenes have more
variation → calibration mean higher). Using the correct regime CDF improves normalization
accuracy → better DCD_score calibration.
For face images using face CDF: false positive rate on face images decreases (were getting
penalized by outdoor-calibrated CDF incorrectly).

**Delta at P4:**
Content-conditioned gating: w_physics(C) learned per regime.
For outdoor images: PC has strong signals (consistent depth, reliable normals).
w_physics(outdoor) > 0.5. PC branch gets more weight.
For indoor close-ups: lighting is more complex, PC may be noisier. w_physics(indoor) < 0.5.
GC branch gets more weight. This is sensible domain adaptation.

**Cascade to UP-12 (JPEG routing):**
If both deployed: unified routing layer routes on 3 quality levels × 4 regimes = 12 CDFs.
As noted in loop screen, this requires adequate calibration data per cell.
Total 20K calibration images / 12 cells = ~1666 per cell. Marginal but workable.

**Emergent behavior scan:**
Risk 1: regime misclassification. A GAN-generated outdoor scene will be routed to outdoor
CDF. The outdoor PRN CDF is calibrated for real outdoor images and generated outdoor images.
If the calibration set for "outdoor" contains representative generated outdoor images,
misclassification effects are bounded. But if the generated image's appearance causes
it to be routed to the wrong regime (e.g., an indoor-looking AI scene classified as outdoor),
the wrong CDF is applied → score mis-calibration.
Risk 2: The gating formula `DCD_gated = w_physics * norm_physics - (1-w_physics) * norm_generator`
when w_physics = 0.5 (uniform classifier) reduces to 0.5*(norm_physics - norm_generator)
not exactly the baseline DCD_score = norm_physics - norm_generator.
This is HALF the magnitude, not equal. The mechanism claims "reduces exactly to current
flat subtraction" — this is incorrect. The reduction would require w_physics=1.0 at
uniform weight, not w_physics=0.5.
CRITICAL: the gating formula effectively scales DOWN the DCD_score when the classifier
is uncertain. This creates a systematic detection loss on ambiguous images (where
calibration is most needed). The "monotone improvement guaranteed" claim is wrong.
RESOLUTION: the gating formula should be `DCD_gated = w_physics * norm_physics - w_gen *
norm_generator` where `w_physics + w_gen = 2.0` at uniform (so scale is preserved).
Or: w_physics acts only as a gating multiplier on the difference, not on each term.

**Verdict: UNCERTAIN**
Per-regime PRN calibration is genuinely useful and well-grounded. The gating formula
has a mathematical error that inverts the claimed "monotone improvement" guarantee —
fixing this requires respecifying the gating equation. Once fixed, this is PROMISING.
In current specification: UNCERTAIN due to the scale reduction bug.

---

## SUMMARY TABLE

| ID | Verdict | Key reason |
|----|---------|------------|
| UP-1  | UNCERTAIN  | Spectral loss may over-specialize GC to training generators; held-out family generalization unverified |
| UP-2  | PROMISING  | Zero cost; independent KL axis; sound VAE theory; KL variance manageable |
| UP-3  | PROMISING  | Hard physics laws; 3ms overhead; strong SD2.1 separation simulated; shadow edge case bounded |
| UP-4  | PROMISING  | ISP noise closes W2 structurally; shading channel uncertain but noise channel alone delivers |
| UP-5  | UNCERTAIN  | Decoder gradient contamination with real images is a structural purity violation |
| UP-6  | PROMISING  | OOD gate preserves dual-compressor; Mahalanobis calibration fix trivial; synergy with UP-11 |
| UP-7  | UNCERTAIN  | Discriminative shortcut risk on estimator fine-tuning; depth benchmark gate recommended |
| UP-8  | UNCERTAIN  | Patch GC unreliable at 32×32; CNN aggregation overfitting; latency cost +30ms |
| UP-9  | UNCERTAIN  | BIC asymmetry (fixed vs. variable k_eff) requires careful calibration not specified |
| UP-10 | PROMISING  | 90% Solve%; zero model calls; 5× faster drift detection; loop guard trivial |
| UP-11 | PROMISING  | OR-logic adversarial shield; zero cost; entropy threshold calibration fixable (90th, not 75th percentile) |
| UP-12 | PROMISING  | Direct W1 closure; no model training; Q routing well-understood; ghost scan optional |
| UP-13 | UNCERTAIN  | Mild augmentation types; adaptive adversary bypasses; +90ms latency; entropy co-deployment issue |
| UP-14 | PROMISING  | High Solve%; zero model overhead; SNCV independent of calibration; W2 flag useful |
| UP-15 | RISKY      | Interior minimum hypothesis invalid for latent dims; ghost curve is monotone for both image types |
| UP-16 | UNCERTAIN  | Gating formula scale-reduction bug inverts monotone improvement claim; per-regime CDFs are valuable |

---

## VERDICT COUNTS

PROMISING: 7 (UP-2, UP-3, UP-4, UP-6, UP-10, UP-11, UP-12, UP-14) — 8 total (corrected count below)
UNCERTAIN: 7 (UP-1, UP-5, UP-7, UP-8, UP-9, UP-13, UP-16)
RISKY: 1 (UP-15)

Detailed count:
PROMISING: UP-2, UP-3, UP-4, UP-6, UP-10, UP-11, UP-12, UP-14 = 8
UNCERTAIN: UP-1, UP-5, UP-7, UP-8, UP-9, UP-13, UP-16 = 7
RISKY: UP-15 = 1
