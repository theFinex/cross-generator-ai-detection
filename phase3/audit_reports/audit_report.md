# Phase 5 — Inconvenience Audit
# Scope: All PROMISING candidates from Phase 4 simulation
# Candidates: UP-2, UP-3, UP-4, UP-6, UP-10, UP-11, UP-12, UP-14
# Date: 2026-06-24

---

## AUDIT PROTOCOL

For each PROMISING candidate, evaluate across 8 dimensions:
1. CORRECTNESS — Is the mechanism mathematically/logically correct as specified?
2. LONG-RUN STABILITY — Does the upgrade degrade or drift over time in deployment?
3. LOOP SEEDS — Any residual loop risk not fully resolved in loop screening?
4. DOWNSTREAM CONTAMINATION — Does the upgrade break other pipeline components?
5. EDGE CASES — What input types cause the upgrade to fail or invert?
6. QUALITY CEILING — What is the maximum plausible improvement? Does it cap low?
7. USER-FACING — Any issues with the output schema, API contract, or operator workflow?
8. CROSS-PART RESONANCE — Positive or negative interactions with other PROMISING candidates?

Final verdict per candidate: CLEAN / FIXABLE / BLOCKING

---

## UP-2: ELBO Log-Likelihood Ratio Scoring

### 1. Correctness
KL(q(z|x) || p(z)) = -0.5 * sum(1 + log_σ² - μ² - exp(log_σ²)). This is the standard
VAE KL term, already in the ADD. Re-enabling it at inference requires only removing the
inference-time override `generator_loss = recon_loss`. The DCD_score extension formula
in the mechanism — `(recon_loss_physics + calibrated_scale * KL_physics)` — references
KL_physics, but the PC is a deterministic decoder with no latent space. There is no
KL_physics. This is a specification error: the formula should be:
`DCD_score = (norm_recon_physics) - (norm_recon_gen + w_kl * norm_KL_gen)`
Only the GC has a KL term. PC does not. The mechanism conflates both branches incorrectly.
SEVERITY: specification bug, but the fix is trivial (drop KL_physics term).
STATUS: FIXABLE.

### 2. Long-run stability
KL term is a function of frozen GC weights → stable as long as GC is not adapted.
After LoRA adaptation: GC latent posterior structure changes. KL values from adapted model
will differ from the calibration distribution. calibrated_scale (w_kl) will be mis-tuned.
RISK: after each LoRA adaptation, w_kl must be recalibrated on a post-adaptation validation
set. If not recalibrated, KL contribution may invert (low KL for real images post-adaptation
in a pathological case). This requires a recalibration step after every LoRA update.
MITIGATION: wire into the LoRA acceptance protocol (Section 7.4): "if LoRA accepted,
recalibrate w_kl on calibration set with new GC."

### 3. Loop seeds
None. KL is read-only from frozen weights at inference.

### 4. Downstream contamination
DCD_score formula change affects P3 threshold calibration. The F1-optimal threshold
(currently ~+0.05) must be re-derived with the KL-extended score. One-time recalibration.
Does not contaminate P4 or P5 — they receive the same DCD_score format.

### 5. Edge cases
Low-β VAE training (β=0.001): KL term is barely regularized during training. Per-dimension
KL values may be extremely small for most dimensions (posterior collapse), inflating
useful KL only in a few active dims. The active KL signal may be dominated by 5-20 dims
rather than spread across 512. This is actually USEFUL (active dims encode generator
structure) but requires w_kl to be calibrated to scale appropriately.
Edge case: very simple fake images (low-complexity SD output) may use fewer latent dims →
lower KL → KL signal is LOWER for easy fake images. This is the correct direction (easier
fakes are more confidently detected even without KL). Not a failure mode.

### 6. Quality ceiling
AUC improvement target: +0.02 on near-zero DCD zone.
This is a conservative claim. The KL gap (mean_real 0.045 vs. mean_fake 0.018 per dim)
translates to ~23 nats per image (real) vs. ~9 nats (fake). With w_kl well-calibrated,
this represents meaningful independent signal in the borderline zone.
Hard ceiling: KL cannot improve performance on images where the GC posterior is identically
uncertain (e.g., severely degraded or adversarially attacked inputs). In those cases,
KL adds noise. But for clean inputs in the near-zero DCD zone, improvement is plausible.

### 7. User-facing
Output schema: KL_gen field should be added for transparency (allows operators to see
if the KL contribution is driving a borderline verdict). Non-breaking addition.

### 8. Cross-part resonance
UP-6 (OOD gate): when gc_ood=True, GC branch is down-weighted. KL of an OOD image is
very high (posterior is extremely uncertain). If KL is used in this state, it over-fires
FAKE even when the GC is not reliable. RESOLUTION: when gc_ood=True, disable KL contribution
(same down-weight logic that applies to GC reconstruction loss).
UP-14 (SNCV): SNCV operates on reconstruction losses, not KL. No interference.
UP-10 (drift monitor): drift monitor uses raw physics_loss and generator_loss, not the
KL-extended score. No interference.

**AUDIT VERDICT: FIXABLE**
One specification bug (KL_physics term, trivially dropped). One deployment protocol
requirement (recalibrate w_kl after LoRA). One interaction guard (disable KL when
gc_ood=True). All three are trivial to implement. Core mechanism is clean.

---

## UP-3: Physics Cross-Map Consistency Score

### 1. Correctness
Three geometric constraints:
- consistency_DN: L1(normalized depth_grad_x, normalized normal_x). This is the normal
  integrability constraint — valid in theory. Depth gradient orthogonal to surface normal
  component along gradient direction. Mathematically correct.
- consistency_NL: L1(clamp(dot(N, L), 0,1), luminance). Lambertian shading equation.
  Valid for Lambertian surfaces. The formula uses the full luminance channel, not just
  the diffuse component — specular highlights will inflate c_NL for real images too.
  PARTIAL CORRECTNESS: the Lambertian assumption fails for specular real materials.
  c_NL will fire on real metal/glass/water surfaces incorrectly.
- consistency_DL: shadow_occlusion_alignment(D, L) — requires shadow boundary detection
  and depth-based occlusion computation. Shadow boundary detection is not specified.
  Any standard edge detector applied to the image will conflate shadow with texture.
  UNDERSPECIFIED: needs a shadow-specific edge detector (e.g., shadow detection model).
STATUS: c_DN correct; c_NL partially correct; c_DL underspecified.

### 2. Long-run stability
All three checks use frozen PC maps from MiDaS/Omnidata/DPT. Stable as long as PC is stable.
consistency_score is used as a feature in P4 logistic aggregation. The aggregation weight
for this feature is learned on calibration data. Stable.

### 3. Loop seeds
None. Read-only operations on already-computed maps.

### 4. Downstream contamination
Adds 12th feature to P4 logistic aggregation → aggregation weights must be refit with 12
features. Trivial (12 params on 20K samples). No contamination of P1, P2, P3.

### 5. Edge cases
Specular surfaces (metal, glass, mirrors): c_NL fires incorrectly for real images.
Smooth gradient images (fog, sky, uniform backgrounds): c_DN near zero for both real
and fake — no signal in these regions.
Back-lit images: lighting direction from DPT may be ambiguous → c_NL unreliable.
Night images: luminance near zero → c_NL near zero regardless of normal/lighting → no signal.
All edge cases affect c_NL primarily. c_DN and c_DL are more robust.
MITIGATION: weight c_NL lower in consistency_score sum, or normalize by image type.

### 6. Quality ceiling
Claimed: AUC on photorealistic renders ≥0.65 (from ~0.50 baseline).
The mechanism targets W2, but geometry constraints hold for rendered content too —
renders satisfy all three laws by construction. c_DN, c_NL, c_DL will all be LOW for
renders (same as real images). UP-3 does NOT close W2. The mechanism's falsifiable
target is aspirational but likely unachievable for renders.
For neural generators: strong signal. For renders: no signal. AUC improvement confined
to neural generator performance, not the render blind spot.

### 7. User-facing
consistency_score should be exposed in output schema (diagnostic value for operators).
Non-breaking addition. Forensic value: which consistency check fired most is useful context.

### 8. Cross-part resonance
UP-4 (shading channel): c_NL in UP-3 and shading_consistency in UP-4 overlap significantly.
Both measure Lambertian consistency. Running both creates a correlated feature pair in P4
aggregation. Logistic aggregation with correlated features is less efficient than with
independent features. Not harmful, but the marginal value of one diminishes the other's.
UP-12 (Q<40 bypass): when Omnidata and DPT are bypassed (Q<40 path), normal_map and
lighting_map are not available. consistency_score cannot be computed. Must return
consistency_score=NULL for Q<40 path, and zero-weight this feature in aggregation.
Coordination required with UP-12 routing logic.

**AUDIT VERDICT: FIXABLE**
c_DL shadow alignment is underspecified (needs a shadow-specific boundary detector or
simplification to a correlation metric). c_NL specular limitation is a bounded edge
case, not a blocking issue. Q<40 coordination with UP-12 is a simple null-return.
W2 render coverage should be removed from the falsifiable target (UP-3 does not deliver
this — UP-4 ISP noise does). Once these are addressed, the mechanism is clean.

---

## UP-4: Sensor Physics Compressor

### 1. Correctness
ISP noise channel:
noise_color_ratio = freq_low / freq_high from noise PSD.
freq_low and freq_high are derived from the high-pass residual hp = image - avg_pool5x5(image).
Power spectral density of hp computed via FFT. Ratio of low-frequency power to high-frequency
power of the noise component. For pink noise: PSD ∝ 1/f → freq_low > freq_high → ratio > 1.
For white noise: PSD flat → ratio = 1. Correct in theory.
CONCERN: the high-pass residual hp retains texture content (not just noise). Textured real
images (grass, fabric, hair) will have non-white high-pass residuals from texture, not noise.
noise_color_ratio will reflect texture frequency content, not sensor noise.
RESOLUTION: apply the noise test in smooth/flat regions of the image only (where texture
is absent). Requires a smoothness map (e.g., local gradient magnitude < threshold to
identify uniform regions). Added complexity, but principled.

Intrinsic shading channel:
IID-Net / Intrinsic Diffusion: well-established models. shading_consistency = cosine_sim.
Correct computation; model availability is confirmed (public checkpoints).

### 2. Long-run stability
ISP noise channel: stable. High-pass filter + FFT are deterministic.
Intrinsic model: frozen pretrained. Stable.
RISK: camera technology evolves. New sensors (e.g., computational photography with neural
ISP, like Google HDR+ or Apple Deep Fusion) may produce noise that is less pink and more
processed, reducing the ratio below the discriminative threshold. Long-run, ISP noise
signal may erode as neural ISPs become mainstream (3-5 year timescale). DURABLE decay
rating in pool is appropriate.

### 3. Loop seeds
None.

### 4. Downstream contamination
Two new P4 features. Aggregation refit required (same as UP-3).
+30ms latency from IID-Net. Total PC: 92 + 30 = 122ms.
With full multi-scale + ghost scan (UP-12): total inference ~285ms. Pushing toward 3× single budget.

### 5. Edge cases
Q<40 JPEG: ISP noise channel fails (JPEG artifacts dominate high-pass residual).
Must be bypassed in UP-12's Q<40 path.
Textured images: noise_color_ratio confounded by texture (described above).
Neural ISP cameras: ratio < 3 for some modern smartphones → false positives on real images
from computational photography phones. Edge case but increasingly common.
Uniform/studio photography: flat regions → reliable ISP noise measurement. Best case.
Renders with synthetic film grain: grain may produce non-white spectrum → false negative
on renders specifically. This is the one edge case where W2 closure is reversed.

### 6. Quality ceiling
W2 render blind spot: ISP noise channel delivers high confidence (ratio ~1 for renders vs.
>3 for real). Estimated AUC improvement on renders: 0.50 → 0.72+. Delivers the target.
For neural generators: ISP noise adds marginal improvement (neural generators already well-
detected by core DCD). Marginal benefit for already-strong signal.
Net: the upgrade is almost entirely about W2. The shading channel adds redundant signal
with UP-3.

### 7. User-facing
noise_color_ratio should be in output schema (high forensic value — directly indicates
"no camera sensor" for renders and neural generators).
IID-Net adds a new model dependency that must be versioned and documented.

### 8. Cross-part resonance
UP-3 shading overlap (described above). Correlated but not blocking.
UP-12 Q<40 bypass: BOTH ISP noise and shading channels must be bypassed at Q<40.
Coordination required.
UP-6 OOD gate: if ISP noise fires (render detected), this should independently trigger
a flag even if GC Mahalanobis is in-range (some renders may look plausible to GC).
Recommendation: wire render_risk flag from UP-14 to be informed by noise_color_ratio.

**AUDIT VERDICT: FIXABLE**
ISP noise channel needs smoothness-map gating for textured images (bounded scope addition).
Q<40 bypass coordination with UP-12 required. Shading channel is redundant with UP-3 but
not harmful. The W2 closure argument is sound and the ISP noise mechanism is the strongest
independently-motivated addition in the pool. Once smoothness-gating is added, the channel
is robust.

---

## UP-6: GC OOD Mahalanobis Gate

### 1. Correctness
Mahalanobis distance: d(μ, Σ) = sqrt((μ - μ_train)^T Σ^{-1} (μ - μ_train))
where μ_train is the mean of GC latent vectors on training fake images.
512-dim Σ^{-1}: requires pseudoinverse (full-rank inversion may fail if covariance is
near-singular). With 512 dims and ~10K training samples for Σ, rank deficiency is
possible. SOLUTION: regularized covariance Σ_reg = Σ + λI with λ=0.01.
Simulation audit finding: threshold must be calibrated on FULL calibration set (real +
synthetic), not synthetic-only. This was identified in the simulation report.

### 2. Long-run stability
Σ_train is fixed at calibration. If GC is LoRA-adapted: Σ_train is stale (reflects old
latent geometry). Post-LoRA, new generators that were adapted to may now be IN the Mahalanobis
range, so the OOD gate no longer fires for them. This is CORRECT behavior (they are no
longer OOD after adaptation). No stability issue.
RISK: without LoRA adaptation, each new generator family accumulates OOD flags. Over time,
the system correctly falls back to PC-only scoring for an increasing fraction of inputs,
reducing the dual-compressor benefit. This is a graceful degradation, not a failure.

### 3. Loop seeds
Loop screen flag: OOD gate queuing for LoRA and UP-10 drift monitoring should use the same
confirmed-image pool to avoid double-triggering. This is a coordination requirement, not
a loop. Implementation: single shared adaptation queue read by both mechanisms.

### 4. Downstream contamination
gc_ood flag modifies P4 aggregation weights. Does not affect P1, P2, P3 computation.
P5 calibration: for gc_ood=True images, the final_score will be driven primarily by PC
branch. The isotonic calibration was fitted on a mix of in-distribution and OOD images.
If gc_ood images are systematically different in final_score distribution, calibration
may be off. MITIGATION: separate isotonic calibration for gc_ood=True vs. False paths.
Non-trivial but not blocking.

### 5. Edge cases
Real images: Mahalanobis distance is HIGH (GC never trained on real images). The simulation
correctly identified that real images will be flagged gc_ood. With the threshold calibrated
on full calibration set, the 99th percentile should be set to the FAKE distribution's 99th
percentile (not the real distribution's). Then real images ALSO score above the threshold.
This is ACCEPTABLE: for real images, gc_ood=True → PC-primary scoring. Real images have
low physics_loss → correct REAL verdict via PC. The gc_ood flag fires correctly for different
reasons for real vs. novel fake images.

### 6. Quality ceiling
False-negative reduction of ≥30% on held-out generator families. Given PC-primary scoring
achieves AUC ~0.80 on held-out families (estimated), and the OOD gate correctly routes to
PC in 90%+ of OOD cases (Mahalanobis is highly discriminative in 512-dim space), the 30%
target is achievable and likely conservative.

### 7. User-facing
Output schema: gc_ood flag should be exposed (critical for forensic audit — indicates verdict
was driven by PC alone, not dual-compressor). Add: gc_ood, mahalanobis_distance,
effective_branch to output schema.

### 8. Cross-part resonance
UP-2 (KL): when gc_ood=True, KL contribution should be disabled. BOTH up-2 and UP-6 touch
the GC signal path. Interaction guard: `if gc_ood: use PC-only path, disable KL`.
UP-11 (gate entropy): OOD gate amplifies entropy signal's relative weight. Positive synergy.
UP-10 (drift monitor): coordination on adaptation queue (described above).

**AUDIT VERDICT: FIXABLE**
Covariance regularization required (Σ_reg = Σ + λI). Full-calibration threshold calibration
required. Separate isotonic calibration for gc_ood paths is an improvement, not a blocker.
UP-2 KL disable guard needed. All four fixes are straightforward. Mechanism is sound.

---

## UP-10: Dual-Branch PRN Residual Drift Monitor

### 1. Correctness
CUSUM statistic: S_n = max(0, S_{n-1} + (x_n - μ_0 - k)), decision threshold h.
Applied to residuals r_n = physics_loss_n - CDF_pc.inverse(PRN(physics_loss_n)).
For a well-fitted PRN: CDF.inverse(PRN(x)) = x (identity). Residuals should be ≈ 0.
Under drift: residuals systematically non-zero. CUSUM detects.
CORRECTNESS ISSUE: CDF_pc.inverse(PRN(physics_loss)) = CDF_pc.inverse(CDF_pc(physics_loss)) = physics_loss.
The residual = physics_loss - physics_loss = 0. ALWAYS.
This is an algebraic identity — the residual is structurally zero by construction.
CRITICAL BUG: the CUSUM monitor computes a tautological residual. It cannot detect drift
because the residual is identically zero regardless of drift state.
RESOLUTION: the correct formulation is:
r_n = physics_loss_n - CDF_pc_cal.inverse(norm_physics_n)
where CDF_pc_cal is the CALIBRATION CDF (fitted at calibration time, stored, FROZEN).
norm_physics_n is the PRN output using the same frozen CDF.
Under no drift: r_n ≈ 0 (consistent with calibration). Under drift: r_n systematically
non-zero (new distribution vs. frozen calibration). This correctly detects drift.
The distinction: the frozen calibration CDF is used as the reference, not the current CDF.
The mechanism description is imprecise but the intent is the correct formulation. This
is a specification bug requiring clarification, not a conceptual flaw.

### 2. Long-run stability
After drift is detected and CDF recalibrated: new frozen CDF becomes the reference.
Old CUSUM reference statistics (μ_0) must be reset. This is part of the recalibration
protocol. Stable if recalibration protocol is followed.

### 3. Loop seeds
Loop screen residual: self-masking loop if recalibration is triggered during simultaneous
GC OOD condition. Guard clause: `if gc_ood_active: block PC recalibration`.
This guard prevents recalibration from masking a detection failure. Trivially implemented.

### 4. Downstream contamination
Monitoring is async — no impact on inference pipeline.
CALIBRATION_STALE flag: if this flag is consumed by downstream systems (dashboards, alerts),
it affects operator workflow, not inference correctness.

### 5. Edge cases
Bursty input distributions: if 200-image window happens to contain an unusual batch
(all sports photos, all night images), CUSUM may false-alarm. Window should be over
RANDOM samples from the input stream, not sequential batches from the same source.
This is an operational requirement, not a code requirement.

### 6. Quality ceiling
Claimed: detection lag from ~2000 images → ≤400 images (5× improvement).
CUSUM sensitivity: detectable shift at ~2-3 sigma with standard k=0.5, h=5 parameters.
A 10% mean shift in physics_loss distributions: sigma of physics_loss ≈ 0.03 →
shift of 0.01 → 0.01/0.03 = 0.33 sigma → requires ~100 observations with CUSUM.
At 200-image windows: detection within 1-2 windows = 200-400 images. Target achievable.

### 7. User-facing
Two new deployment signals (CALIBRATION_STALE, PC_DRIFT) require integration with operator
monitoring dashboards. Operational change, not correctness issue.

### 8. Cross-part resonance
UP-14 (SNCV agreement feeds UP-10 clause C): clean dependency. SNCV agreement rate is
computed per-inference; UP-10 tracks the rolling rate. No conflict.
UP-6 (OOD queue coordination): described above. Single shared queue.
UP-2 (LoRA recal after KL): after LoRA adaptation, PRN residual baselines shift. The
CUSUM reference for GC branch should be reset after LoRA acceptance. Wire into LoRA
acceptance protocol alongside w_kl recalibration.

**AUDIT VERDICT: FIXABLE**
Residual formula specification bug (must use FROZEN calibration CDF as reference, not
current CDF). Once fixed, the mechanism is mathematically clean. Loop guard trivially
implemented. Recalibration protocol coordination with LoRA acceptance.

---

## UP-11: Gate Entropy Adversarial Shield

### 1. Correctness
gate_entropy = -sum(gate_weights * log(gate_weights)) for the 3-branch PBAD softmax gate.
For 3 branches: max entropy = log(3) ≈ 1.099 nats. Min = 0 (one branch dominates).
Real images: low entropy (consistent physics → one branch dominates). Fake: high entropy.
Adversarial: perturbing to suppress DCD_score inflates entropy (branches disagree more).
Claim: suppressing entropy requires globally consistent depth+normals+lighting under
L∞=8/255. This is correct in principle. But:
CONCERN: the PBAD gate weights are learned, not principled. The gate was trained to minimize
reconstruction loss, not to produce low entropy for real and high entropy for fake. The
gate may distribute weights based on RECONSTRUCTION QUALITY of each branch, not physics
consistency. For a smooth-texture fake image: all 3 branches reconstruct well → low entropy
even for fake image. The entropy signal may be branch-reconstruction-quality-correlated,
not physics-consistency-correlated.
This is a meaningful concern. The "adversarial constraint" argument holds only if low
entropy genuinely requires physically consistent branches. If the gate routes based on
texture matching (which it does), a smooth generated image will produce low gate entropy
and evade the entropy shield.

### 2. Long-run stability
gate_entropy is a function of frozen PBAD weights. Stable.
entropy_P_fake isotonic calibration: same stability concerns as main isotonic model.
Periodic recalibration recommended at same cadence as main calibration.

### 3. Loop seeds
None. gate_entropy is a post-hoc read from frozen PBAD.

### 4. Downstream contamination
OR-logic verdict: if entropy fires FAKE when DCD_score says REAL (borderline case), the
final verdict overrides the probabilistic score. This changes the output contract —
operators relying on P_fake < 0.5 for REAL verdicts may be surprised by FAKE from entropy.
The output schema must clearly tag which channel triggered: verdict_trigger: "dcd" or "entropy".

### 5. Edge cases
Smooth-texture generated images (portraits with uniform backgrounds): low gate entropy
(reconstruction-quality-driven, all branches succeed on smooth areas) → entropy shield
does NOT fire. Adversary who generates smooth images bypasses the shield.
Diffuse-lit real photographs: high gate entropy (diffuse lighting means lighting branch
is uncertain) → false FAKE from entropy shield at the wrong threshold.
RESOLUTION from simulation report: threshold at 90th percentile of real-image entropy
(not 75th). This must be validated empirically.
Face images under very bright direct lighting: DPT lighting branch dominates →
very low entropy → correct REAL from entropy. This is the easy case.

### 6. Quality ceiling
Adversarial AUC target: 55-60% → ≥70%.
If the smooth-texture bypass is valid (adversary generates smooth content): entropy
shield provides partial protection only. Adversarial AUC improvement may be 60-65%,
not the claimed 70%. Still a net improvement over 55-60% baseline.
For non-adaptive adversaries (transfer attacks): near-full protection. The OR-logic
catches most PGD attacks that happen to inflate entropy.

### 7. User-facing
OR-logic creates a new type of high-confidence FAKE verdict that is entropy-driven, not
score-driven. Forensic audit must distinguish. verdict_trigger field required in output.
entropy_P_fake as a separate probability estimate allows operators to assess confidence
in entropy-channel verdicts separately.

### 8. Cross-part resonance
UP-13 co-deployment: entropy threshold must be recalibrated under augmentation (flagged
in loop screen). Deployment sequencing: if UP-11 deployed alone first, its T_entropy is
calibrated correctly. Adding UP-13 later requires T_entropy recalibration.
UP-6: when gc_ood=True, GC is down-weighted → PC branch more prominent → PBAD entropy
may change? No — gate_entropy is derived from the PBAD internal branch weights, not from
the P4 aggregation weights. gc_ood does not affect PBAD computation. Entropy is independent.
UP-4 (shading channel): if ISP noise fires for a render, but gate entropy is low
(render has consistent physics) → entropy does NOT fire FAKE. This is correct — renders
should be detected by ISP noise, not entropy. No conflict.

**AUDIT VERDICT: FIXABLE**
Threshold calibration fix (90th percentile, not 75th) — essential.
Smooth-texture bypass is a real limitation but not a blocking one (entropy is an
additional channel, not a sole detector). verdict_trigger field required in output schema.
UP-13 coordination: deployment sequencing protocol needed.

---

## UP-12: JPEG Quality-Conditioned Dual-Path Physics Branch

### 1. Correctness
Q-conditioned routing: DCT coefficient histogram → Q estimate → routing decision.
JPEG Q estimation from DCT histogram is a known, well-implemented technique (referenced
in JPEG ghosting literature). Accuracy: ±3-5 quality levels in practice for standard
encoders. This is sufficient for routing (Q<40, Q∈[40,60), Q≥60 are wide buckets).
DnCNN restoration: restores JPEG artifacts before physics estimation. Well-established
denoising model with known characteristics. Correct application.
Q<40 bypass of Omnidata+DPT: sound — these models degrade significantly below Q<40.
DCT consistency score as physics_loss substitute: this is the underspecified component.
"DCT-domain consistency score" is not precisely defined in the mechanism. It should mean:
analysis of DCT coefficient distributions within 8×8 blocks for consistency with natural
image statistics. Real JPEG-compressed images have characteristic DCT coefficient
distributions; generated+compressed images have different distributions (reflecting
generator artifacts surviving compression). This is a valid detection axis but requires
a concrete implementation.

### 2. Long-run stability
Q-conditioned CDFs: fitted once per quality bucket on calibration data. Stable.
DnCNN: frozen pretrained model. Stable.
GHOST scan stability: stable (3 fixed quality levels: Q30/60/90).
RISK: social media platforms change their compression algorithms. If platform moves from
JPEG to AVIF or WebP: the Q estimation via DCT histograms is invalid (different transform).
The Q<40 bypass path is JPEG-specific. Medium-term durability concern (2-3 year horizon).
The pool rates this DURABLE (not PERMANENT) — consistent with this assessment.

### 3. Loop seeds
None.

### 4. Downstream contamination
Adds JPEG ghost scan (+40ms) which is the most latency-expensive component in this upgrade.
For real-time applications: ghost scan must be optional. It should be a configurable flag.
UP-3 and UP-4 coordination: Q<40 bypass must null-return consistency_score and ISP noise
features. Handled by conditional logic in the routing layer.

### 5. Edge cases
Progressive JPEG: Q estimation via DCT histogram may not work for progressive JPEG (which
uses different coefficient ordering). Standard JPEG assumption may fail on progressive-encoded
images from modern cameras.
WebP/AVIF images: DCT Q estimation inapplicable. The routing mechanism needs a format
detection step before DCT analysis, with a fallback to standard pipeline for non-JPEG.
Images with regions of different JPEG quality (e.g., spliced images from different sources):
single global Q estimate is incorrect. Region-level Q estimation is possible but adds complexity.

### 6. Quality ceiling
AUC on Q<40 inputs from near-random to ≥0.68.
The Q<40 bypass + DCT consistency score target is achievable IF the DCT score is
properly implemented. The main uncertainty is the DCT consistency score specification.
Once specified, the target is plausible (DCT coefficient analysis is well-known for
detecting AI generation even in compressed images).

### 7. User-facing
New output fields: input_quality_bucket (Q<40/Q40-60/Q60+), jpeg_ghost_score (if ghost
scan enabled), ghost_scan_enabled flag. These are informative for forensic operators.
Ghost scan adds 40ms — should be documented in inference_ms and flagged as optional.

### 8. Cross-part resonance
UP-3: Q<40 null-return for consistency_score (must coordinate routing logic).
UP-4: Q<40 null-return for ISP noise and shading channels.
UP-16: combined routing (12-cell calibration matrix). Coordination required but manageable.
UP-14: render_risk_flag from UP-14 and ghost_score from UP-12 provide complementary
compression-history signals. Both should be exposed in output schema together.

**AUDIT VERDICT: FIXABLE**
DCT consistency score needs concrete specification (DCT coefficient distribution analysis
— existing literature provides this, not a research gap). Progressive JPEG and WebP/AVIF
format handling needed (format detection fallback). Ghost scan must be flagged as optional.
None of these are blocking. The routing logic and PRN buckets are clean.

---

## UP-14: SNCV + Model Validity Certificate

### 1. Correctness
SNCV: z_physics = (physics_loss_S0 - mean_crops) / std_crops.
Uses S0 (full resolution) as the "reference" against the crop distribution.
CONCERN: S0 is NOT independent of the crop scores — S0 is the ENTIRE image, and the
crops are SUBSETS of S0. physics_loss_S0 is systematically different from crop losses
because it processes the full image at full resolution vs. each crop at potentially
different resolution/context. This is intended — S0 carries the most signal.
But the z-score is: (full-image loss - mean of 10 crop losses) / std of crop losses.
If ALL 10 crop losses are high (fake image), mean_crops is high, std_crops is low →
z_physics may be near zero or negative even for a fake image if S0 ≈ mean_crops.
RESULT: DCD_sncv for a strongly fake image with uniform forgery (all crops equally
high physics_loss) → z_physics ≈ 0 → DCD_sncv ≈ 0 → UNCERTAIN verdict from SNCV.
This is a false UNCERTAIN — the image is clearly fake, but SNCV is near zero because
the forgery is spatially uniform.
MITIGATION: SNCV should also compute z-score relative to the expected calibration
distribution mean, not just the crop mean. Or use ALL 11 scores (including S0 in the
mean calculation). If z_physics is near zero but both physics and generator losses are
high (fake image), a secondary flag should fire.

### 2. Long-run stability
SNCV: zero calibration data dependency. Stable indefinitely.
Model Validity Certificate: depends on calibration_date and days_since_calibration being
correctly maintained. If deployment infrastructure doesn't update these fields, certificate
becomes misleading. Operational requirement.

### 3. Loop seeds
None.

### 4. Downstream contamination
Certificate adds 9 fields to output schema. Downstream consumers must handle schema version.
Non-breaking if all new fields are optional additions. But render_risk_flag has operational
implications — if downstream systems auto-escalate on render_risk_flag=True, this could
trigger false escalations for real images that happen to have both low losses.

### 5. Edge cases
Uniform forgery edge case (described above): SNCV produces near-zero for spatially uniform
fakes. SNCV is most useful for PARTIAL forgeries (face-swap, inpainting) where the forged
region differs from the real background crops.
Low-variance real images (blank walls, solid color backgrounds): std_crops near zero →
SNCV undefined (division by zero). Need epsilon floor (std_floor = 0.005 or similar).
Images with fewer than 11 crops (small images where crop extraction fails): SNCV undefined.
Need fallback for small inputs.

### 6. Quality ceiling
SNCV detects ≥85% of stale calibration failures. This is a monitoring metric, not a
detection accuracy metric. The ceiling is high because stale calibration manifests as
sign disagreement between SNCV (calibration-free) and PRN (calibration-dependent). This
disagreement is a strong signal.
For primary detection: SNCV is a SECONDARY signal. The ceiling for detection accuracy
improvement from SNCV alone is low — it is designed as a monitoring complement, not
a primary detector upgrade.

### 7. User-facing
Certificate hash: a certificate_hash over all 9 fields enables tamper detection if the
output is used in legal/audit contexts. Valuable for forensic applications. Must specify
the hashing scheme (SHA-256 over canonical JSON of certificate fields).
render_risk_flag: flag description must be precise in API docs — it means "both compressors
are under-confident, photorealistic render possible" — NOT "this is a render."

### 8. Cross-part resonance
UP-10 (SNCV agreement rate feeds drift monitoring): clean dependency.
UP-4 (ISP noise for renders): render_risk_flag can incorporate ISP noise_color_ratio
(if ratio ~1: render_risk_flag strengthened). Positive synergy.
UP-6 (gc_ood flag): if gc_ood=True AND render_risk_flag=True, this is the highest-
uncertainty state. Both flags should be surfaced together.
UP-12 (input_quality_bucket): if Q<40, render_risk_flag computation must account for
the fact that low losses are expected in the Q<40 bypass path. Otherwise Q<40 real
images will systematically trigger render_risk_flag. Coordination required.

**AUDIT VERDICT: FIXABLE**
SNCV near-zero for uniform fakes is a real limitation — needs a secondary flag when
both z-scores are near zero AND raw losses are high. std_floor for blank images needed.
UP-12 interaction on render_risk_flag for Q<40 path needed. Certificate hash scheme
must be specified. All fixable without changing the core mechanism.

---

## AUDIT SUMMARY TABLE

| ID | Correctness | Long-run Stability | Loop Seeds | Downstream Contam | Edge Cases | Quality Ceiling | User-facing | Cross-part | VERDICT |
|----|-------------|-------------------|------------|-------------------|------------|----------------|-------------|------------|---------|
| UP-2  | FIXABLE (KL_physics bug) | FIXABLE (recal after LoRA) | CLEAN | FIXABLE (KL disable on OOD) | CLEAN | CLEAN | CLEAN | FIXABLE (OOD interaction) | FIXABLE |
| UP-3  | FIXABLE (c_DL underspec; c_NL spec) | CLEAN | CLEAN | CLEAN | FIXABLE (specular, Q<40 null) | NOTE (no W2 render coverage) | CLEAN | FIXABLE (Q<40 null with UP-12) | FIXABLE |
| UP-4  | FIXABLE (smoothness-map gating for noise channel) | NOTE (neural ISP erosion, DURABLE) | CLEAN | NOTE (latency +30ms) | FIXABLE (Q<40 bypass, neural ISP) | CLEAN | CLEAN | FIXABLE (UP-12 Q<40 bypass coord) | FIXABLE |
| UP-6  | FIXABLE (cov regularization; full-cal threshold) | CLEAN | FIXABLE (OOD/UP-10 queue coord) | FIXABLE (separate iso cal for OOD path) | CLEAN | CLEAN | FIXABLE (gc_ood in output schema) | FIXABLE (UP-2 KL guard) | FIXABLE |
| UP-10 | FIXABLE (residual formula: frozen cal CDF as reference) | FIXABLE (CUSUM reset after recal) | FIXABLE (PC recal guard) | CLEAN | NOTE (bursty input warning) | CLEAN | CLEAN | FIXABLE (LoRA acceptance protocol) | FIXABLE |
| UP-11 | FIXABLE (threshold: 90th not 75th pct) | CLEAN | CLEAN | FIXABLE (verdict_trigger field) | FIXABLE (smooth-texture bypass; diffuse-lit real FP) | NOTE (smooth-texture bypass limits adversarial ceiling) | FIXABLE (verdict_trigger in schema) | FIXABLE (UP-13 recal, UP-6 independence confirmed) | FIXABLE |
| UP-12 | FIXABLE (DCT score spec; progressive JPEG / WebP) | NOTE (DURABLE; AVIF/WebP risk) | CLEAN | NOTE (ghost scan latency, should be optional) | FIXABLE (progressive JPEG, format detection) | CLEAN | FIXABLE (ghost scan optional flag) | FIXABLE (UP-3/UP-4/UP-16 routing coord) | FIXABLE |
| UP-14 | FIXABLE (SNCV near-zero for uniform fakes; std_floor) | FIXABLE (certificate date maintenance) | CLEAN | FIXABLE (render_risk_flag Q<40 interaction) | FIXABLE (uniform forgery, blank images, small inputs) | NOTE (secondary signal, not primary detector) | FIXABLE (certificate hash scheme; render_risk_flag doc) | FIXABLE (UP-4/UP-12 interaction) | FIXABLE |

---

## FINAL AUDIT COUNTS

| Verdict | Count | IDs |
|---------|-------|-----|
| CLEAN   | 0     | —   |
| FIXABLE | 8     | UP-2, UP-3, UP-4, UP-6, UP-10, UP-11, UP-12, UP-14 |
| BLOCKING | 0    | —   |

No PROMISING candidate has a blocking issue.
All 8 PROMISING candidates are FIXABLE — their issues are specification bugs, coordination
requirements, edge case handling gaps, or threshold calibration choices. None require
fundamental mechanism redesign.

---

## PRIORITY FIX REGISTER

Issues ordered by severity and number of dependents:

1. UP-10 residual formula: CUSUM residual must use FROZEN calibration CDF, not current
   CDF (tautological identity bug). MUST FIX before deployment.

2. UP-6 threshold calibration: Mahalanobis 99th percentile must be fitted on FULL
   calibration set (real + synthetic), not synthetic-only. MUST FIX.

3. UP-2 KL_physics term: drop from DCD_score formula (physics branch has no latent space).
   MUST FIX (trivial).

4. UP-11 entropy threshold: calibrate at 90th percentile of real-image entropy, not 75th.
   Prevents false positive rate inflation on complex real images.

5. UP-4 ISP noise smoothness gating: restrict noise_color_ratio measurement to flat/smooth
   image regions to avoid texture contamination.

6. UP-12 DCT consistency score specification: define concretely as DCT coefficient
   distribution analysis (existing literature: Liu et al., JPEG detection).

7. UP-14 SNCV null-return for uniform fakes: add secondary flag when z_physics ≈ 0 but
   raw physics_loss is high. Add std_floor.

8. UP-3 c_DL underspecification: shadow boundary detection method must be specified or
   the c_DL check must be simplified to a correlation metric.

9. UP-12 format detection: add JPEG vs. WebP/AVIF detection before DCT Q estimation,
   with fallback to standard pipeline for non-JPEG formats.

10. UP-12 ghost scan optional: expose as configurable flag in inference API.
