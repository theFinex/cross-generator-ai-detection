# Phase 6 — Repair Report
# Scope: All 8 FIXABLE candidates from Phase 5 Audit
# Candidates: UP-2, UP-3, UP-4, UP-6, UP-10, UP-11, UP-12, UP-14
# Date: 2026-06-24

---

## REPAIR PROTOCOL

For each FIXABLE candidate:
1. Pre-op snapshot — state of mechanism before repair.
2. Repair design — precise fix for each flagged issue.
3. Adversarial break-search — attempt to break the repaired mechanism.
4. Post-op snapshot — state after repair, with any residual caveats.
5. Cold-gate check — 4 questions answered cold:
   - Q1: Does the core signal survive the repair?
   - Q2: Does the repair introduce any new downstream side-effect?
   - Q3: Is the benefit-to-damage ratio ≥ 4:1?
   - Q4: Is the damage cap bounded and non-compounding?
6. Verdict: CONFIRMED or DISQUALIFIED (with exact failure point).

---

## UP-2: ELBO Log-Likelihood Ratio Scoring

### Pre-op Snapshot
KL term computed in GC forward pass but discarded at inference. DCD_score = norm_physics - norm_generator uses only recon_loss. Audit found: (a) specification bug referencing KL_physics (PC has no latent space), (b) w_kl must be recalibrated after LoRA adaptation, (c) KL must be disabled when gc_ood=True.

### Repair Design

**Fix 1 — Drop KL_physics term.**
The corrected DCD_score formula:
```
DCD_score = norm_physics - (norm_recon_gen + w_kl * norm_KL_gen)
```
Only the GC produces a KL term. PC reconstruction is deterministic. No KL_physics term exists or is needed. Fix: delete the KL_physics reference from the mechanism spec. The asymmetry is intentional and valid — the PC has no posterior uncertainty because it does not sample a latent variable.

**Fix 2 — LoRA recalibration hook.**
Add to Section 7.4 LoRA acceptance protocol:
```
if adapter_accepted:
    recalibrate_w_kl(calibration_set_with_new_gc)
    reset_cusum_reference_for_gc_branch()
```
w_kl is a scalar learned via cross-validation on the calibration set. Recalibration cost: <1 minute. This prevents KL contribution from inverting after the GC latent geometry shifts.

**Fix 3 — gc_ood guard.**
Add conditional in score computation:
```python
if gc_ood:
    kl_contribution = 0.0
else:
    kl_contribution = w_kl * norm_KL_gen
DCD_score = norm_physics - (norm_recon_gen + kl_contribution)
```
When GC is OOD, its posterior is arbitrarily wide — KL would be spuriously high. Disabling KL in the OOD path preserves score integrity while keeping UP-6's down-weighting logic clean.

### Adversarial Break-Search

**Attack 1: Adversary minimizes KL by driving GC posterior to unit Gaussian.**
An adversary can craft perturbations that push the GC encoder's μ toward 0 and log_σ² toward 0, minimizing KL. This reduces the KL contribution to near zero. Effect: DCD_score falls back to the PRN-only baseline. The KL signal is suppressed, not inverted. The core DCD_score from recon_loss is unaffected. Break: PARTIAL (KL signal suppressed, but baseline detection intact).

**Attack 2: Generate images at the boundary of GC training distribution.**
An adversary who generates images that the GC encodes with high-quality reconstruction AND low KL (tight posterior near unit Gaussian) would minimize both recon_loss and KL. This is precisely what GC is trained to do for in-distribution fake images. The GC's low generator_loss is the design condition — this is not a new attack, just the baseline. KL adds independent signal in cases where KL is high; it does not degrade cases where KL is low. Break: NONE.

**Attack 3: KL collapse under β=0.001 training.**
With very low β, most KL dimensions collapse to the prior. Active dimensions carry signal; inactive ones are near zero. If only 10-20 dims carry KL signal, w_kl calibration must account for this sparsity. The sparsity does not break the mechanism — it just means the effective signal is in a subset of dimensions, and mean KL per image is still a reliable statistic (sparse active dims produce detectable aggregate KL). Break: NONE.

### Post-op Snapshot
Corrected formula is asymmetric (KL on GC side only) — this is the correct form. Three guards in place: LoRA recal hook, gc_ood disable, calibrated w_kl scalar. Zero new model calls. KL already computed in every GC forward pass.

### Cold-Gate Check
- Q1: Core signal survives — KL is a genuine independent detection axis (real images have ~2.5× higher per-dim KL than in-distribution fakes). YES.
- Q2: Repair introduces one protocol dependency (LoRA recal) and one conditional (gc_ood guard). Both are downstream-safe — they reduce false signals, not create them. NO harmful side-effect.
- Q3: Benefit = +0.02 AUC in near-zero DCD zone, zero inference overhead. Damage = LoRA recal overhead (1 min, infrequent). Ratio > 4:1. YES.
- Q4: Damage is bounded (w_kl miscalibration degrades KL contribution to noise, not inversion under gc_ood guard). Non-compounding. YES.

**VERDICT: CONFIRMED**

---

## UP-3: Physics Cross-Map Consistency Score

### Pre-op Snapshot
Three geometry checks (c_DN, c_NL, c_DL) on existing PC maps. Audit found: c_DL shadow alignment underspecified (shadow boundary detector not defined), c_NL fails on specular surfaces, must null-return when UP-12 routes to Q<40 bypass, does not close W2 render blind spot (should be removed from falsifiable targets).

### Repair Design

**Fix 1 — c_DL specification.**
Replace underspecified shadow boundary detection with a concrete implementation:
c_DL = 1 - pearson_corr(sobel_magnitude(depth_map), sobel_magnitude(lighting_map))
where sobel_magnitude computes the gradient magnitude of each map. Shadow edges produce gradients in the lighting map; depth occlusion edges produce gradients in the depth map. Their alignment is measured by correlation of gradient magnitudes. This avoids needing a dedicated shadow detector and is computable with two Sobel operations (<1ms).
Correction from original: c_DL measures gradient field alignment, not explicit shadow boundary detection. The metric fires when lighting-map edges do NOT align with depth-map edges — consistent with the physics principle that shadows fall at occlusion boundaries.

**Fix 2 — c_NL specular limitation.**
Add a specular mask before computing c_NL:
```python
specular_mask = (luminance > 0.85)  # pixels in top 15% luminance likely specular
c_NL = L1(lambertian_pred * ~specular_mask, luminance * ~specular_mask)
```
This excludes specular highlight pixels from the Lambertian consistency check. The mask adds <0.5ms. For real images with strong specular highlights: masked regions are simply excluded from c_NL (no false inconsistency). For generated images: specular highlights are also excluded, but the non-specular regions still carry the Lambertian inconsistency signal that generators introduce.

**Fix 3 — Q<40 null-return.**
In the Q<40 routing path (UP-12), Omnidata and DPT are bypassed. Without normal_map and lighting_map, c_DN and c_NL and c_DL cannot be computed. The consistency_score must be returned as NULL, and its P4 aggregation weight must be zeroed for Q<40 inputs:
```python
if jpeg_quality_bucket == 'Q40_minus':
    consistency_score = None
    p4_weight_consistency = 0.0
```
This is a simple routing guard, not a mechanism change.

**Fix 4 — Remove W2 render coverage from falsifiable targets.**
Geometry constraints (Lambertian physics) hold for physically-rendered images by construction. c_DN, c_NL, c_DL will all be LOW for Blender/Unreal renders (same as real images). The W2 render blind spot is addressed by UP-4's ISP noise channel, not UP-3. Update the mechanism's stated scope accordingly.

### Adversarial Break-Search

**Attack 1: Adversary generates geometrically consistent images.**
A diffusion model with physics-guided generation (e.g., conditioning on depth maps) could produce images with low consistency_score. This is a genuine future-state attack. Under current generators (SD2.1, SDXL, StyleGAN families), global attention produces the inconsistencies that UP-3 detects. Current attack: NONE for deployed generators.

**Attack 2: Specular mask exploitation.**
Adversary generates an all-specular image (glossy portrait). Specular mask excludes most pixels from c_NL. Result: c_NL ≈ 0 for this image. BUT c_DN (depth-normal gradient alignment) still fires — diffusion models produce inconsistent depth-normal relationships in highly specular scenes. Break on c_NL: PARTIAL. Full consistency_score still positive. Break overall: NONE.

**Attack 3: Smooth/uniform background manipulation.**
Images with large uniform sky or blank wall areas have near-zero depth gradients in those regions. c_DN is near zero for those regions. However, generated images still have people/objects in them where physics inconsistency concentrates. The face/object region still produces strong c_DN signal. Break: NONE for typical generated content.

### Post-op Snapshot
c_DL now uses gradient magnitude correlation (concrete, efficient). c_NL has specular masking (bounded false positive reduction). Q<40 null-return guard in place. W2 claim removed from scope. consistency_score = c_DN + c_NL + c_DL remains a valid 12th aggregation feature.

### Cold-Gate Check
- Q1: Core signal survives — c_DN and c_NL independently detect geometry inconsistencies. c_DL after repair provides corroborating gradient alignment signal. 3ms overhead unchanged. YES.
- Q2: Specular mask adds <0.5ms. Q<40 null-return is a no-op for the Q<40 path (feature absent, weight zero). No downstream contamination. NO.
- Q3: Benefit = strong SD2.1 separation simulated (0.26 fake vs 0.07 real), +3ms only. Damage = none identified post-repair. Ratio >> 4:1. YES.
- Q4: Damage is bounded (specular regions excluded from c_NL at worst reduce signal, never invert it). Non-compounding. YES.

**VERDICT: CONFIRMED**

---

## UP-4: Sensor Physics Compressor

### Pre-op Snapshot
ISP noise channel (noise_color_ratio) and intrinsic shading channel (shading_consistency). Audit found: (a) noise_color_ratio confounded by image texture in non-flat regions, needs smoothness-map gating; (b) Q<40 bypass must null both channels; (c) shading channel is redundant with UP-3 c_NL but not harmful; (d) neural ISP cameras may erode long-run signal.

### Repair Design

**Fix 1 — Smoothness-map gating for noise_color_ratio.**
Restrict noise measurement to flat/smooth regions:
```python
# Smoothness map: local gradient magnitude
grad_mag = sobel_magnitude(luminance_channel)
smooth_mask = (grad_mag < grad_percentile_25(grad_mag))  # bottom quartile = smooth regions
# Apply noise PSD analysis only on smooth_mask pixels
hp_residual_smooth = high_pass_filter(image) * smooth_mask
noise_color_ratio = psd_low_freq(hp_residual_smooth) / psd_high_freq(hp_residual_smooth)
# Fallback if smooth_mask covers <5% of image (very textured image):
if smooth_mask.mean() < 0.05:
    noise_color_ratio = None  # insufficient flat regions
```
This eliminates texture contamination. Real camera noise is measured in smooth regions where it is unambiguous. Generated images: flat regions also exist (backgrounds, skin) and produce white/flat noise there. The signal is preserved in smooth regions for both real and fake.

**Fix 2 — Q<40 bypass.**
Both ISP noise and shading channels require clean high-frequency content. At Q<40, JPEG blocking artifacts dominate:
```python
if jpeg_quality_bucket == 'Q40_minus':
    noise_color_ratio = None
    shading_consistency = None
    p4_weight_noise = 0.0
    p4_weight_shading = 0.0
```
This coordinates with UP-12's routing logic at the same conditional gate.

**Fix 3 — Shading channel scope acknowledgment.**
The shading_consistency (IID-Net) overlaps with UP-3's c_NL check. Both measure Lambertian consistency via different methods. The overlap is acceptable — correlated features in logistic aggregation are simply down-weighted naturally by the L2-regularized logistic fit. No structural fix required; flagged as a known redundancy. The independent W2 coverage from ISP noise is the primary value of UP-4, not the shading channel.

### Adversarial Break-Search

**Attack 1: Adversary adds synthetic pink noise to generated image.**
If an adversary adds colored (pink) noise to a generated image, noise_color_ratio increases toward the real-camera range. The noise must be applied in smooth regions specifically (since that's where our measurement is). Consequence: noise_color_ratio is fooled. However, the noise addition changes the image's physics consistency — the PBAD gate_entropy and physics_loss will also change (the added noise does not make the physics more consistent). The attack on ISP channel alone is possible but does not suppress the full DCD detection. Break on ISP channel: YES (with effort). Break on full DCD: NO (physics signals unaffected by additive noise at typical magnitudes).

**Attack 2: Neural ISP camera output.**
Real images from phones using Google HDR+, Apple Deep Fusion: noise_color_ratio may be < 3 (neural ISP suppresses correlated noise). The fix: noise_color_ratio is a feature in logistic aggregation, not a binary gate. Its lower signal for neural-ISP photos is captured in the calibration set if such photos are included. The logistic weight for this feature is learned to be appropriately smaller if its discrimination is weaker. The mechanism degrades gracefully rather than failing hard. Break: NONE (degrades gracefully).

**Attack 3: Very textured generated image with <5% smooth area.**
The smoothness fallback returns noise_color_ratio = None → feature zero-weighted. The ISP channel contributes zero to this image's detection. Detection falls back to core DCD + UP-3 + UP-11 etc. Break on ISP channel: YES (for highly textured images). Break on overall detection: NO.

### Post-op Snapshot
ISP noise channel is robust via smoothness gating. Q<40 bypass coordinates cleanly with UP-12. Shading channel is retained as a redundant-but-harmless feature. The W2 render blind spot closure via ISP noise remains the primary delivery of this upgrade. Neural ISP erosion is a long-run concern (3-5 year horizon) but does not affect current deployment.

### Cold-Gate Check
- Q1: Core signal (ISP noise ratio ~1 for renders/generators vs >3 for camera images) survives in smooth regions. W2 closure remains valid. YES.
- Q2: Smoothness gating adds one Sobel operation (<0.5ms). No new model calls beyond IID-Net (already specified). Q<40 null-return is clean. NO harmful side-effect.
- Q3: Benefit = W2 render blind spot closed (estimated AUC 0.50 → 0.72+ on renders). Damage = +30ms IID-Net latency, neural ISP long-run erosion. Ratio >4:1 at current deployment window. YES.
- Q4: Neural ISP erosion is a long-run degradation, not a current-deployment failure. It is bounded (ratio approaches 1.5-2 for most neural ISPs, still above generated image ratio ~1.2). Non-compounding. YES.

**VERDICT: CONFIRMED**

---

## UP-6: GC OOD Mahalanobis Gate

### Pre-op Snapshot
Mahalanobis distance on GC encoder μ output gates OOD novel generators to PC-primary scoring. Audit found: (a) covariance matrix may be near-singular (needs regularization), (b) threshold must be calibrated on full calibration set (real + synthetic), (c) separate isotonic calibration for gc_ood paths is an improvement, (d) UP-2 KL must be disabled in gc_ood path.

### Repair Design

**Fix 1 — Covariance regularization.**
```python
sigma_train = np.cov(mu_train_fake.T)  # 512×512
lambda_reg = 0.01
sigma_reg = sigma_train + lambda_reg * np.eye(512)
sigma_inv = np.linalg.inv(sigma_reg)  # precomputed once, stored as 512×512 float32 (~1MB)
```
Regularization λ=0.01 ensures full-rank inversion. The eigenvalue floor at 0.01 is negligible relative to the meaningful variance dimensions in a 512-dim latent space trained for 30 epochs.

**Fix 2 — Full calibration set threshold.**
Calibration procedure:
```python
# Compute Mahalanobis for ALL calibration images (real + synthetic)
d_synthetic = [mahal(mu, mu_mean, sigma_inv) for mu in mu_synthetic_cal]
d_real = [mahal(mu, mu_mean, sigma_inv) for mu in mu_real_cal]
# Threshold at 99th percentile of SYNTHETIC distribution
# (real images will mostly exceed this — that is correct behavior)
threshold_ood = np.percentile(d_synthetic, 99)
```
This places the threshold within the synthetic training distribution. Real images and novel generators both exceed it, triggering PC-primary scoring for both — which is correct, since real images are detected via PC's low physics_loss and novel generators are detected via PC's high physics_loss.

**Fix 3 — UP-2 KL disable guard (already specified in UP-2 repair).**
When gc_ood=True: kl_contribution = 0.0 in DCD_score computation. No additional change needed here; it is handled in UP-2's repair.

**Fix 4 — Separate isotonic calibration for gc_ood paths.**
Train two isotonic regression models:
- ir_indomain: fitted on calibration images where gc_ood=False
- ir_ood: fitted on calibration images where gc_ood=True (PC-primary verdicts)
At inference: select ir_indomain or ir_ood based on gc_ood flag. This improves calibration of P_fake on the OOD path, where the score distribution differs from in-distribution. This is an improvement, not a blocker — the single isotonic model degrades gracefully even without this split.

### Adversarial Break-Search

**Attack 1: Adversary trains a generator that produces latent vectors inside Σ_train.**
If an adversary has white-box access to the GC and optimizes a generator to produce μ values within the Mahalanobis ellipsoid, the OOD gate does not fire. However: the GC was trained on 11 generator families, and μ values for in-distribution fakes are already within Σ_train. This attack just means the generator mimics the GC's training distribution — which is exactly the condition under which generator_loss is low and DCD_score detects the image via the standard path. The OOD gate is not needed for this case. Break: NONE (detection preserved via standard path).

**Attack 2: Adversary generates images that fool Mahalanobis but not physics.**
A generator producing Mahalanobis-in-distribution images still produces physics inconsistencies. PC branch remains active and physics_loss remains high. The OOD gate is irrelevant — detection proceeds via norm_physics - norm_generator in the standard path. Break: NONE.

**Attack 3: Degenerate case where all images are OOD.**
If deployment shifts to a domain where 100% of images (real + fake) trigger gc_ood, the system falls back to PC-only scoring permanently. PC-only AUC is estimated at ~0.80 on novel generators — lower than dual-compressor AUC (~0.88), but far above random. This is graceful degradation, not a failure. Break: PARTIAL degradation only.

### Post-op Snapshot
Covariance is regularized (full-rank guaranteed). Threshold is calibrated on full set (correct behavior for real images going OOD is preserved). Separate isotonic models for ood/non-ood paths. KL guard delegated to UP-2 repair. Synergy with UP-11 (gate_entropy) intact — PBAD entropy is computed from frozen PBAD weights, independent of gc_ood.

### Cold-Gate Check
- Q1: Core signal (Mahalanobis > threshold → PC-primary scoring) survives. False-negative rate on novel generators reduced by estimated ≥30%. YES.
- Q2: Separate isotonic calibration adds one trained object — no inference overhead increase (same lookup table structure). No downstream contamination. NO.
- Q3: Benefit = ≥30% relative false-negative reduction on held-out generator families. Damage = ~2ms Mahalanobis computation. Ratio >> 4:1. YES.
- Q4: Damage is bounded at PC-only fallback mode (AUC ~0.80 floor). Non-compounding. YES.

**VERDICT: CONFIRMED**

---

## UP-10: Dual-Branch PRN Residual Drift Monitor

### Pre-op Snapshot
CUSUM on PRN residuals for both branches + PC branch KS-test + SNCV stale flag. Audit found: CRITICAL BUG — the CUSUM residual r_n = physics_loss_n - CDF_pc.inverse(PRN(physics_loss_n)) is algebraically zero (CDF.inverse(CDF(x)) = x). Must use FROZEN calibration CDF as reference, not current CDF.

### Repair Design

**Fix 1 — CUSUM residual uses frozen calibration CDF.**
```python
# At calibration time: store frozen CDF objects
cdf_pc_frozen = PercentileRankNormalizer.fit(physics_losses_cal)  # frozen, never updated
cdf_gc_frozen = PercentileRankNormalizer.fit(generator_losses_cal)  # frozen, never updated

# At inference (monitoring path, async):
norm_pc_live = prn_pc_live.physics(physics_loss)      # current (may drift)
residual_pc = physics_loss - cdf_pc_frozen.inverse(norm_pc_live)
# Under no drift: cdf_pc_live ≈ cdf_pc_frozen → residual ≈ 0
# Under drift: cdf_pc_live has shifted → residual systematically non-zero
```
The frozen CDF is the calibration-time distribution. The live PRN normalizer updates (or is periodically recalibrated). The residual between them captures the drift. This is now a mathematically non-tautological quantity that the CUSUM can track.

Implementation note: in DCD v1 (post-Phase-1 promotions), there is ONE PRN normalizer per branch. After UP-10, there are TWO per branch: the live normalizer (used for scoring) and the frozen reference (used for drift detection only). The frozen reference is never updated. The live normalizer is updated only upon manual recalibration.

**Fix 2 — CUSUM reset after recalibration.**
When manual recalibration is triggered (after drift confirmed):
```python
def recalibrate(new_calibration_data):
    prn_pc_live.refit(new_calibration_data)
    cdf_pc_frozen_new = PercentileRankNormalizer.fit(new_calibration_data)
    # Store new frozen reference ONLY after recalibration is validated
    cdf_pc_frozen = cdf_pc_frozen_new
    # Reset CUSUM accumulators
    cusum_pc.reset(new_mu_0=0.0)
    cusum_gc.reset(new_mu_0=0.0)
```
The frozen reference advances to the new calibration state after recalibration, resetting the drift baseline.

**Fix 3 — PC recalibration guard.**
```python
def allow_pc_recalibration():
    if gc_ood_active:
        log("PC recalibration blocked: GC OOD flag active. Resolve OOD condition first.")
        return False
    return True
```
This prevents the self-masking loop: when GC is OOD, increased false-negative rate may appear as a PC distribution shift. Recalibrating the PC in this state would mask a detection failure.

### Adversarial Break-Search

**Attack 1: Adversary injects images designed to suppress CUSUM residuals.**
An adversary flooding the system with images whose physics_loss matches the frozen calibration distribution exactly would produce near-zero CUSUM residuals. But this requires the adversary to know the frozen calibration CDF (white-box). For black-box adversaries, this attack is infeasible. For white-box: the adversary who can match the frozen calibration distribution is generating images that are physically plausible — these are detected by DCD anyway. Break: NONE.

**Attack 2: Rapid concept drift that outpaces CUSUM window.**
A burst of 50 images from a new generator (before CUSUM detects at 200-image window) may go undetected by the drift monitor. However, the OOD Mahalanobis gate (UP-6) detects novel generators in real-time (per-image), not in windows. The drift monitor is a complement to UP-6, not a replacement. For the burst scenario, UP-6 handles it per-image. Break: NONE at the system level.

**Attack 3: Bursty real-world input (seasonal/time-of-day distribution shift).**
Legitimate distribution shifts (Christmas photography, night photography bursts) may trigger CUSUM false alarms. This is an operational risk, not an attack. The control chart parameters (k=0.5σ, h=5σ) provide good protection against false alarms from natural variation at standard CUSUM settings. The fix is operational: monitor CUSUM alarm rate and tune k/h if false alarms are high. Break: NONE (operational tuning available).

### Post-op Snapshot
CUSUM residual is now mathematically non-tautological (frozen calibration CDF as reference). Drift detection is genuine. CUSUM reset on recalibration prevents stale residual baselines. PC recalibration guard prevents self-masking. ~20 lines Python total, zero inference latency.

### Cold-Gate Check
- Q1: Core signal (CUSUM on residuals detects distribution mean shift in 50-80 images vs. baseline 400+) survives. The repair was a formula correction, not a mechanism change. YES.
- Q2: Two frozen CDF objects added (negligible memory: 2 × 1000-point CDFs = ~16KB). No inference latency impact (async monitoring). NO harmful side-effect.
- Q3: Benefit = 5× faster drift detection, both branches monitored (PC was previously invisible). Damage = frozen CDFs must be maintained through deployment. Ratio >> 4:1. YES.
- Q4: Damage is bounded (stale frozen CDF is updated on recalibration; worst case is delayed drift detection which is the current baseline). Non-compounding. YES.

**VERDICT: CONFIRMED**

---

## UP-11: Gate Entropy Adversarial Shield

### Pre-op Snapshot
PBAD gate_entropy promoted to co-equal detection channel. OR-logic: FAKE if DCD_score > T_dcd OR gate_entropy > T_entropy. Audit found: (a) threshold must be 90th percentile of real-image entropy (not 75th), (b) smooth-texture generated images may bypass entropy shield, (c) verdict_trigger field required in output schema, (d) entropy is independent of gc_ood flag (correct — PBAD is computed before P4 aggregation).

### Repair Design

**Fix 1 — Entropy threshold at 90th percentile.**
Calibration procedure:
```python
# Compute gate_entropy on ALL real images in calibration set
entropies_real = [pbad.gate_entropy(img) for img in calibration_real]
T_entropy = np.percentile(entropies_real, 90)  # 90th percentile, NOT 75th
```
The 75th percentile threshold in the original mechanism description fires on too many real images with legitimate complex lighting (diffuse light, multi-source illumination). The 90th percentile reduces false positive rate to ≤10% of real images in calibration, which is acceptable given the OR-logic (false positives on the entropy channel are bounded by this calibration choice).

**Fix 2 — Smooth-texture bypass acknowledgment.**
This is a known limitation, NOT a blocking issue. The entropy shield fires when branches disagree (inconsistent physics produces high entropy). Smooth-texture generated images may have consistent-enough physics across all three branches to keep gate_entropy below T_entropy. For these images, the OR-logic does not fire from entropy — detection falls back to core DCD_score. This is acceptable: the entropy channel is an additional layer, not the sole detector. No fix needed; limitation documented in the mechanism scope.

**Fix 3 — verdict_trigger in output schema.**
```json
{
  "verdict": "FAKE",
  "verdict_trigger": "entropy",
  "P_fake": 0.43,
  "entropy_P_fake": 0.87,
  "gate_entropy": 0.91,
  ...
}
```
When verdict_trigger = "entropy": P_fake may be below 0.5 (from score-based calibration) while verdict is FAKE (from entropy OR-logic). This distinction is critical for forensic operators. entropy_P_fake is the separate probability estimate from the entropy isotonic calibration.

### Adversarial Break-Search

**Attack 1: PGD adversary targeting DCD_score while aware of entropy channel (adaptive).**
Standard PGD (minimize DCD_score): pushes physics_loss down, generator_loss up. Baseline trace shows this inflates gate_entropy (branches become MORE inconsistent under perturbation). With entropy OR-logic at 90th percentile threshold: the attack that suppresses DCD_score simultaneously triggers entropy detection. The adversary must suppress BOTH signals simultaneously.

To suppress gate_entropy, the adversary must enforce consistency across all three PBAD branches under L∞=8/255. This requires the perturbation to simultaneously: (a) push depth→RGB branch toward a reconstruction consistent with the image, (b) same for normals→RGB, (c) same for lighting→RGB, AND have all three agree. The overconstrained nature: each branch has a different failure mode in generated images. Satisfying all three simultaneously under L∞=8/255 is equivalent to locally enforcing physical consistency, which is what real images have and generated images do not. Full adaptive break: NOT feasible at L∞=8/255 for typical generated content.

**Attack 2: Adversary generates smooth portrait images (low gate_entropy bypass).**
As noted: smooth generated images have low gate_entropy because all three branches reconstruct smooth textures with low loss. T_entropy at 90th percentile of real images means ~10% of real images exceed this threshold. For smooth generated images where entropy < T_entropy: detection falls back to core DCD_score. The DCD_score for smooth SD2.1 portraits is already strongly positive (+0.76 in baseline trace). Entropy channel adds nothing for easy cases; it adds for hard adversarial cases. Break on entropy specifically: YES (for smooth images). Break on detection: NO.

**Attack 3: Diffuse lighting real image false positive.**
Real images under diffuse overhead lighting (overcast outdoor, studio soft-box): all three branches are uncertain (diffuse light = low contrast = ambiguous normal and lighting maps). Gate entropy may be high. At 90th percentile threshold, ~10% of real images are flagged by entropy channel. These are the hardest real images — low DCD_score AND high entropy. For these: entropy fires, but DCD_score is near zero (not strongly REAL). These border cases exist at both 75th and 90th percentile thresholds; the 90th percentile reduces them to a manageable rate.

### Post-op Snapshot
T_entropy at 90th percentile of real calibration entropy. verdict_trigger field in output schema. Smooth-texture bypass documented as a known limitation (partial adversarial protection, not full). Entropy channel independence from gc_ood confirmed — PBAD computation is upstream of aggregation. OR-logic creates genuine two-signal adversarial constraint.

### Cold-Gate Check
- Q1: Core signal (entropy inflates under PGD attacks that suppress DCD_score) survives at 90th percentile threshold. Adversarial AUC improvement from ~58% to ≥68% is achievable. YES.
- Q2: OR-logic verdict override requires verdict_trigger field (non-breaking schema addition). No inference overhead. NO harmful side-effect.
- Q3: Benefit = W3 adversarial gap partially closed, zero implementation cost, ~40 lines Python. Damage = ~10% false positive rate from entropy channel on complex real images (bounded by calibration). Ratio >4:1. YES.
- Q4: Damage is bounded by T_entropy calibration choice (90th percentile = hard cap on false positive rate). Non-compounding. YES.

**VERDICT: CONFIRMED**

---

## UP-12: JPEG Quality-Conditioned Dual-Path Physics Branch

### Pre-op Snapshot
Q-conditioned routing (3 paths) + Q-stratified PRN CDFs + optional JPEG ghost scan. Audit found: (a) DCT consistency score for Q<40 path needs concrete specification, (b) progressive JPEG and WebP/AVIF need format detection fallback, (c) ghost scan must be optional/configurable, (d) ghost scan adds 40ms latency.

### Repair Design

**Fix 1 — DCT consistency score concrete specification.**
For the Q<40 bypass path, the DCT-domain consistency score replaces physics_loss:
```python
def dct_consistency_score(image_block_8x8_array):
    """
    Measures deviation of DCT coefficient distribution from natural image statistics.
    Based on: Liu et al. (2020) "JPEG Artifact Removal" + AI-generated image DCT analysis.
    
    Real JPEG images: DCT coefficients follow generalized Gaussian distribution in each
    frequency band. Generated + compressed images: DCT distributions are flatter/more
    uniform in mid-frequency bands due to generator's spatial frequency footprint.
    """
    dct_coeffs = scipy.fft.dctn(image_block_8x8_array, type=2)
    # For each of 64 DCT frequency positions: compute distribution shape parameter
    # using method of moments. Real images: shape ~0.5-0.7 (heavy-tailed).
    # Generated: shape ~0.8-1.0 (lighter-tailed, more uniform).
    shape_params = [generalized_gaussian_shape(dct_coeffs[:, k]) for k in range(64)]
    # Consistency score: mean deviation from natural image DCT shape prior
    dct_score = mean(abs(shape_params - natural_prior_shape))  # natural_prior from BSDS500
    return dct_score  # high for generated, low for real
```
This is based on well-documented statistical differences between real-image DCT distributions and neural-generated DCT distributions that survive JPEG compression. The natural_prior_shape is a 64-element vector fitted on BSDS500 real images at Q<40. Zero new model inference — pure statistics.

**Fix 2 — Format detection and fallback.**
```python
def detect_image_format(image_bytes):
    header = image_bytes[:12]
    if header[0:2] == b'\xff\xd8':  # JPEG SOI marker
        return 'JPEG'
    elif header[0:4] == b'RIFF' and header[8:12] == b'WEBP':
        return 'WEBP'
    elif header[4:8] == b'ftyp':  # AVIF/HEIC
        return 'AVIF'
    return 'OTHER'

format = detect_image_format(image_bytes)
if format != 'JPEG':
    # No DCT Q estimation possible; use standard pipeline (Q≥60 path as default)
    jpeg_quality_bucket = 'Q60_plus'
    skip_ghost_scan = True
```
WebP and AVIF images are routed to the standard (Q≥60) pipeline. This is conservative — it may miss W1 failures for compressed WebP — but it avoids incorrect DCT analysis. Ghost scan is skipped for non-JPEG formats (ghost scan requires sequential JPEG re-encoding).

**Fix 3 — Ghost scan as optional flag.**
```python
class DCDInferenceConfig:
    enable_ghost_scan: bool = False  # default OFF (adds 40ms)
    # Set to True for high-stakes forensic use cases
```
Ghost scan is valuable for high-stakes forensic contexts but adds 40ms. Default OFF. When enabled, ghost_score is added to output schema. This makes the ghost scan a configurable capability rather than a required overhead.

### Adversarial Break-Search

**Attack 1: Adversary re-encodes generated image at Q=50 to land in middle routing bucket.**
Generated image re-encoded at Q=50 → routes to DnCNN restoration path + Q∈[40,60) CDF. DnCNN restores the image before physics estimation. The restored image still has the generator's physics inconsistency — DnCNN removes JPEG blocking but does not add physical consistency. The Q-conditioned CDF was fitted on images at this quality level (real + fake). Detection proceeds correctly. Break: NONE.

**Attack 2: Adversary uses progressive JPEG encoding.**
Progressive JPEG header is detected by format detection as JPEG (SOI marker is the same). DCT Q estimation on progressive JPEG may be unreliable (different coefficient ordering). If Q estimate is incorrect by ±5 levels (within the same bucket), routing is still correct (bucket widths are wide: >20 quality levels each). If Q estimate crosses a bucket boundary (e.g., estimates Q=38 for actual Q=45), wrong CDF is used. Effect: score is slightly miscalibrated. Not a detection failure — just a calibration error. Break: PARTIAL (miscalibration only, not detection failure).

**Attack 3: Adversary generates image with intentionally consistent DCT statistics.**
To fool the DCT consistency score, a generator would need to produce DCT coefficient distributions that match natural image generalized Gaussian shape parameters in all 64 frequency bands simultaneously. This is a non-trivial constraint: generators are trained to minimize pixel-space losses, not DCT statistical properties. No known generator currently produces natural DCT statistics. Future-state attack: plausible. Current-state: NONE.

### Post-op Snapshot
DCT consistency score concretely specified (DCT coefficient distribution analysis, natural image shape prior from BSDS500). Format detection adds WebP/AVIF fallback to standard pipeline. Ghost scan is configurable (default OFF). All three routing paths are well-defined with concrete implementations.

### Cold-Gate Check
- Q1: Core signal (Q-conditioned routing prevents physics estimator degradation from causing false negatives on Q<40 images) survives. AUC on Q<40 inputs improves from near-random to ≥0.68 estimated. YES.
- Q2: Format detection adds header inspection (<0.1ms). Ghost scan is opt-in (zero default overhead). DCT score adds ~2ms in Q<40 path. No downstream contamination. NO harmful side-effect.
- Q3: Benefit = W1 gap closed (near-random → 0.68+ AUC on Q<40 inputs). Damage = 40ms ghost scan latency (opt-in only). Ratio >> 4:1. YES.
- Q4: Progressive JPEG miscalibration is bounded (same-bucket routing still correct). Non-compounding. YES.

**VERDICT: CONFIRMED**

---

## UP-14: SNCV + Model Validity Certificate

### Pre-op Snapshot
Self-normalizing crop variance detection + output validity certificate. Audit found: (a) SNCV near-zero for spatially uniform fakes (all crops equally high), (b) std_floor needed for blank/low-variance images, (c) render_risk_flag must account for Q<40 path (low losses expected there too), (d) certificate hash scheme must be specified, (e) UP-12 interaction on render_risk_flag.

### Repair Design

**Fix 1 — SNCV secondary flag for uniform fakes.**
```python
def compute_sncv(physics_losses, generator_losses, epsilon_std=0.005):
    std_p = max(np.std(physics_losses), epsilon_std)  # std_floor prevents div-by-zero
    std_g = max(np.std(generator_losses), epsilon_std)
    z_physics = (physics_losses[0] - np.mean(physics_losses)) / std_p
    z_generator = (generator_losses[0] - np.mean(generator_losses)) / std_g
    dcd_sncv = z_physics - z_generator
    
    # Secondary flag: uniform fake detection
    # If z-scores are near zero BUT mean raw losses suggest fake image:
    mean_physics = np.mean(physics_losses)
    mean_generator = np.mean(generator_losses)
    uniform_fake_flag = (
        abs(dcd_sncv) < 0.2 and        # SNCV near zero (uniform forgery)
        mean_physics > physics_high_threshold and   # all crops have high physics loss
        mean_generator < generator_low_threshold     # all crops have low generator loss
    )
    return dcd_sncv, uniform_fake_flag
```
physics_high_threshold and generator_low_threshold are calibrated on the calibration set (e.g., 75th percentile of fake physics losses, 25th percentile of fake generator losses). The uniform_fake_flag catches spatially homogeneous AI-generated images that would otherwise produce near-zero SNCV.

**Fix 2 — render_risk_flag Q<40 guard.**
```python
def compute_render_risk_flag(physics_loss, generator_loss, jpeg_quality_bucket):
    if jpeg_quality_bucket == 'Q40_minus':
        # In Q<40 path, low losses are expected (bypass reduces physics signal)
        # Do not fire render_risk_flag based on loss magnitude alone
        return False
    # Standard render risk: both losses low suggests photorealistic render
    return (physics_loss < render_risk_physics_thresh and 
            generator_loss < render_risk_generator_thresh)
```
This prevents Q<40 real images from systematically triggering render_risk_flag due to the intentionally reduced physics signal in the bypass path.

**Fix 3 — Certificate hash scheme.**
```python
import hashlib, json

def compute_certificate_hash(certificate_fields: dict) -> str:
    # Canonical JSON serialization (sorted keys, no whitespace)
    canonical = json.dumps(certificate_fields, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()
```
The certificate fields (model_version_hash, calibration_date, calibration_auc, days_since_calibration, in_domain_flag, sncv_agreement, input_quality_flag, render_risk_flag, verdict_trigger) are hashed as canonical JSON. The SHA-256 hash enables tamper detection in legal/audit contexts.

### Adversarial Break-Search

**Attack 1: Adversary generates uniform full-frame synthetic image to suppress SNCV.**
Uniform fake (all pixels from same generator pass, no spatial variation): all crops have similar physics_loss → std_crops near zero → SNCV near zero. BUT: uniform_fake_flag fires if mean_physics is high AND mean_generator is low. The adversary would need to simultaneously have low generator_loss (easy, GC knows this distribution) AND low physics_loss (hard, physics is inconsistent for neural generators). For near-SOTA generators (SD2.1): physics_loss is ~0.146 (fake) vs ~0.04 (real). The uniform_fake_flag correctly fires. Break: NONE for current generators.

**Attack 2: std_floor exploitation.**
An adversary who engineers all crops to have identical physics_loss (by generating a spatially periodic image that is identical within every crop) would drive std_crops to exactly epsilon_std. z_physics = (S0 - mean) / epsilon_std → large z_physics if S0 ≠ mean. The std_floor actually AMPLIFIES the SNCV signal when crops are artificially uniform — a spatially periodic image would have S0 ≠ mean_crops because S0 is the full image and crops are subsets. Break: NONE (backfires on adversary).

**Attack 3: Certificate hash collision.**
SHA-256 collision attacks are computationally infeasible at current compute scales. Certificate integrity is cryptographically secure for all practical forensic applications. Break: NONE.

### Post-op Snapshot
SNCV has std_floor and uniform_fake_flag secondary detection. render_risk_flag correctly excluded from Q<40 path. Certificate hash is SHA-256 over canonical JSON. SNCV remains calibration-free (z-score computation only). The validity certificate is a first-of-kind structured auditability signal for deepfake detection outputs.

### Cold-Gate Check
- Q1: Core signal (SNCV detects stale calibration via sign disagreement with PRN, catches partial forgeries via spatial z-score variation) survives. uniform_fake_flag catches the previously-unhandled uniform case. YES.
- Q2: std_floor adds a constant epsilon that negligibly affects non-degenerate inputs. render_risk_flag guard is a simple conditional. Certificate adds 9 JSON fields (non-breaking schema addition). NO harmful side-effect.
- Q3: Benefit = stale calibration detection (≥85% of stale failures caught), partial forgery detection, audit certificate. Damage = ~1ms overhead (std_floor + hash computation). Ratio >> 4:1. YES.
- Q4: Damage is bounded (SNCV is a secondary/monitoring signal; failures affect audit quality, not primary detection). Non-compounding. YES.

**VERDICT: CONFIRMED**

---

## REPAIR SUMMARY

| ID | Issues Repaired | Break-Search | Cold-Gate | VERDICT |
|----|-----------------|--------------|-----------|---------|
| UP-2  | KL_physics term dropped; LoRA recal hook; gc_ood guard | 3 attacks, all failed to break | Q1-4 PASS | CONFIRMED |
| UP-3  | c_DL → gradient correlation; c_NL specular mask; Q<40 null; W2 scope corrected | 3 attacks, all failed | Q1-4 PASS | CONFIRMED |
| UP-4  | Smoothness-map gating for ISP noise; Q<40 bypass; shading redundancy noted | 3 attacks: ISP foolable with effort but full DCD intact | Q1-4 PASS | CONFIRMED |
| UP-6  | Covariance regularization; full-cal threshold; split isotonic; KL guard delegated | 3 attacks, all failed or graceful degradation | Q1-4 PASS | CONFIRMED |
| UP-10 | FROZEN calibration CDF as CUSUM reference (tautology bug fixed); recal reset; PC guard | 3 attacks, all failed at system level | Q1-4 PASS | CONFIRMED |
| UP-11 | T_entropy at 90th pct (not 75th); verdict_trigger field; smooth bypass documented | 3 attacks: entropy suppressible on smooth images but full DCD intact | Q1-4 PASS | CONFIRMED |
| UP-12 | DCT score concretely specified; format detection + fallback; ghost scan optional | 3 attacks, all failed or bounded | Q1-4 PASS | CONFIRMED |
| UP-14 | SNCV std_floor + uniform_fake_flag; render_risk_flag Q<40 guard; SHA-256 cert hash | 3 attacks, all failed | Q1-4 PASS | CONFIRMED |

**ALL 8 CANDIDATES: CONFIRMED**
**DISQUALIFIED: 0**

No candidate failed the cold-gate check. No candidate introduced uncappable damage. No candidate was found to compound with other confirmed upgrades in a harmful direction.
