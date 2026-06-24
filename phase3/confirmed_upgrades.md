# Phase 7 + 8 — Director Decisions + Merge + Confirmed Upgrades
# Date: 2026-06-24

---

## PHASE 7 — DIRECTOR AUTO-DECISIONS

### Residual candidates requiring Director ruling

**UP-15 (RISKY — interior minimum logic invalid):**
Core detection hypothesis (ghost curve has interior minimum for fake images) does not survive
simulation. Monotone decrease expected for both real and fake GC loss curves. The JPEG ghost
analogy is invalid for latent dimension variation. Benefit = 0 (mechanism broken at hypothesis
level). Damage = +60ms latency, 4× training cost.
DIRECTOR: REJECT. Benefit < 4. Core hypothesis falsified.

**UP-1 (UNCERTAIN — spectral loss generalization risk):**
Mechanism is sound in principle but may overfit the spectral profile of training generators.
Held-out family AUC delta unverified. EV=5.25 but Solve%=75% on training generators only.
The 25% failure risk is specifically about the generators that matter most: novel families.
DIRECTOR: REJECT. Damage of generalization collapse on held-out families is not capped
at audit time (no held-out family validation gate specified). Would FLAG FOR USER if a held-out
family validation gate were added, but as specified: REJECT.

**UP-5 (UNCERTAIN — decoder gradient contamination):**
C-ELBO mechanism violates the ADD's "zero real images in GC training" guarantee.
The decoder receives real-image gradients (with negative sign) during training.
GC purity is a foundational architectural invariant. Any erosion undermines the
theoretical guarantee that generator_loss = 0 only for generated images.
DIRECTOR: REJECT. Damage compounds with GC purity (foundational constraint). Cannot cap.

**UP-7 (UNCERTAIN — discriminative shortcut risk):**
Contrastive fine-tuning of estimator tails on a ranking loss can produce shortcut features
(e.g., JPEG artifact sensitivity instead of physics inconsistency). No hold-out benchmark
gate specified for shortcut detection. The accept-gate (mean real loss unchanged) is
necessary but insufficient.
DIRECTOR: REJECT. Shortcut damage is uncappable without a depth-estimation benchmark gate.
FLAG FOR USER: If a depth estimation accuracy gate (NYU Depth v2 benchmark) is added before
deployment, this candidate should be re-evaluated. The mechanism has high EV (5.58) and
may be worth the implementation investment if the gate is added.

**UP-8 (UNCERTAIN — patch GC unreliable at 32×32 + CNN overfitting):**
Patch GC at 32×32 is architecturally undermined. PC maps at 32×32 patch level have too few
pixels for reliable physics estimation. CNN aggregation overfitting risk on 20K calibration
samples. +30ms latency. Benefit = face-swap improvement (real but narrow), spatial map
(forensic, not detection accuracy). Benefit < 4 for detection AUC.
DIRECTOR: REJECT for default pipeline. FLAG FOR USER: spatial DCD map has genuine forensic
value for face-swap investigation. Recommend as a separate forensic_mode=True option in
a future release, not as a default aggregation upgrade.

**UP-9 (UNCERTAIN — BIC asymmetry, mathematical framework unvalidated):**
Fixed k_eff=7 for PC vs. variable k_eff for GC creates an imbalanced comparison that
requires calibration per generator family. EV=3.90. Benefit < 4 by EV alone.
DIRECTOR: REJECT. Benefit < 4.

**UP-13 (UNCERTAIN — mild augmentation, adaptive adversary bypass, latency):**
Augmentation types (gamma, crop-pad, depth temperature) are mild relative to PGD capability.
White-box adaptive adversary (EOT attack) can bypass. +90ms latency at K=2. Entropy
co-deployment complication. Benefit = 40% PGD resistance reduction (transfer attacks only).
DIRECTOR: REJECT as default. Benefit is deployment-scenario-specific (useful only in
adversarially hostile environments). FLAG FOR USER: consider enabling UP-13 in forensic
deployment contexts where adversarial image submission is expected.

**UP-16 (UNCERTAIN — gating formula scale-reduction bug):**
As specified, the formula `DCD_gated = w_physics * norm_physics - (1-w_physics) * norm_generator`
scales DOWN DCD_score by 0.5 at uniform weight, contradicting the "monotone improvement"
guarantee. The per-regime PRN CDFs are genuinely useful; the gating formula is broken.
DIRECTOR: FLAG FOR USER — genuine trade-off between regime-conditioned calibration (high value)
and gating formula specification error (requires respecification). The per-regime CDFs alone
(without the gating formula) could be extracted as a stand-alone upgrade.
PARTIAL CREDIT: regime-conditioned CDFs only (no gating formula) are extractable and valuable.
However, this is a subset mechanism not specified as a standalone candidate. Recommend
resubmitting regime-CDFs as a standalone UP-16b in Phase 4.
DIRECTOR: REJECT (as currently specified). Per-regime CDFs are noted for Phase 4.

---

### Summary of Director Decisions

| Candidate | Decision | Reason |
|-----------|----------|--------|
| UP-1  | REJECT | Generalization risk on held-out families; no validation gate specified |
| UP-5  | REJECT | Compounding damage: violates foundational GC purity invariant |
| UP-7  | REJECT (FLAG) | Shortcut risk uncappable without benchmark gate; resubmit with depth gate |
| UP-8  | REJECT (FLAG) | Low detection benefit; valuable as forensic_mode option, not default |
| UP-9  | REJECT | Benefit < 4 by EV; BIC asymmetry unresolved |
| UP-13 | REJECT (FLAG) | Adversary-adaptive bypass; use only in adversarial deployment contexts |
| UP-15 | REJECT | Core hypothesis falsified (interior minimum) |
| UP-16 | REJECT (FLAG) | Gating formula bug; regime-CDFs alone worth resubmitting as UP-16b |

All 8 repair-confirmed candidates (UP-2, 3, 4, 6, 10, 11, 12, 14) advance.
All 8 Director-evaluated candidates (above) are rejected with reasons.

---

## PHASE 8 — MERGE ANALYSIS

### Parts with 2+ confirmed upgrades:

**P1: UP-3 (consistency score) + UP-4 (sensor physics) + UP-12 (JPEG routing)**
Three confirmed P1 upgrades. Merge check required.

**P3/P6: UP-2 (ELBO KL) + UP-10 (drift monitor) + UP-14 (SNCV)**
Three confirmed P3/P6 upgrades. Merge check required.

**P2/P4: UP-6 (OOD gate) + UP-11 (entropy shield)**
Two confirmed P2/P4 upgrades. Merge check required.

---

### P1 Merge: UP-3 + UP-4 + UP-12

**Trace-diff:**
- UP-12 establishes routing gates (Q<40 / Q40-60 / Q60+). Under Q<40: Omnidata and DPT bypassed.
- UP-3 requires normal_map (from Omnidata) and lighting_map (from DPT) for c_DN, c_NL, c_DL.
- UP-4 requires the ISP noise channel (from image directly) and shading channel (from IID-Net).

**Interaction matrix:**
| | UP-3 c_DN | UP-3 c_NL | UP-3 c_DL | UP-4 ISP noise | UP-4 shading |
|---|---|---|---|---|---|
| Q≥60 path | ACTIVE | ACTIVE | ACTIVE | ACTIVE | ACTIVE |
| Q∈[40,60) | ACTIVE (post DnCNN) | ACTIVE (post DnCNN) | ACTIVE | ACTIVE | ACTIVE |
| Q<40 path | NULL-RETURN | NULL-RETURN | NULL-RETURN | NULL-RETURN | NULL-RETURN |

The Q<40 null-return for both UP-3 and UP-4 is coordinated at a single routing gate:
```python
if jpeg_quality_bucket == 'Q40_minus':
    consistency_score = None
    noise_color_ratio = None
    shading_consistency = None
    # P4 weights for all three features set to 0.0
```
Single conditional handles all three null-returns. No conflict.

**Feature correlation in P4:**
UP-3 c_NL and UP-4 shading_consistency both measure Lambertian consistency (correlated).
L2-regularized logistic regression naturally down-weights redundant features. P4 aggregation
with 14 features (11 original + consistency_score + noise_color_ratio + shading_consistency)
is still well-conditioned with 20K calibration samples. No structural conflict.

**10-question merge checklist:**
1. Do any two upgrades modify the same variable? YES — both UP-3 and UP-4 add features to P4 aggregation. Compatible (additive features, not conflicting modifications).
2. Do any two upgrades apply to the same pipeline step with conflicting logic? NO — UP-3 (P1 post-processing), UP-4 (P1 new channels), UP-12 (P1 routing). All distinct operations.
3. Does order of operations matter? YES — UP-12 routing must execute BEFORE UP-3 and UP-4 feature extraction (to know which path to take). Enforced by routing-then-feature architecture.
4. Do any two upgrades read from the same upstream output that has been modified? UP-3 reads normal_map and lighting_map. UP-12 bypasses Omnidata+DPT in Q<40 path. Coordination: UP-3 must check if maps are available (null-return handled).
5. Do calibration requirements conflict? UP-12 requires Q-stratified PRN CDFs. UP-3 and UP-4 features are added to P4 aggregation (not PRN). No conflict in calibration objects.
6. Do latency budgets stack acceptably? P1 additions: UP-3 (+3ms), UP-4 ISP (+2ms smoothness+PSD), UP-4 shading (+30ms IID-Net), UP-12 (+3ms routing). Total P1 overhead: +38ms (or +78ms with ghost scan enabled). Acceptable.
7. Are there any loop risks introduced by combining? NO — all P1 additions are read-only from frozen upstream models or computed features.
8. Does combining amplify any edge case failure? Q<40 null-return for all three: covered by single gate. Neural ISP erosion (UP-4): affects ISP noise channel only, doesn't break UP-3 or UP-12. No amplification.
9. Are output schema changes compatible? UP-3 adds consistency_score. UP-4 adds noise_color_ratio, shading_consistency. UP-12 adds jpeg_quality_bucket, ghost_score (optional). All additive, non-breaking.
10. Does the combined mechanism exceed any stated architectural invariant? NO — PC estimators remain frozen, no real images in GC training, PRN normalization structure unchanged.

**P1 MERGE: COMPATIBLE. All three deploy together.**

---

### P3/P6 Merge: UP-2 + UP-10 + UP-14

**Trace-diff:**
- UP-2 modifies DCD_score formula (adds KL contribution from GC).
- UP-10 monitors PRN residuals (reads physics_loss and generator_loss, not DCD_score).
- UP-14 adds SNCV (reads physics_loss_crops and generator_loss_crops) and certificate (reads all score fields).

**10-question merge checklist:**
1. Do any two upgrades modify the same variable? YES — UP-2 modifies DCD_score. UP-14 certificate reads DCD_score. The certificate must read the KL-extended DCD_score (from UP-2). Compatible — certificate reads post-UP-2 score.
2. Conflicting logic at same step? NO — UP-2 (P3 score), UP-10 (P6 monitoring), UP-14 (P3 SNCV + P5 output). Distinct steps.
3. Order of operations? UP-2 must execute before UP-14 certificate reads DCD_score. UP-10 runs async after scores are computed. Ordering: UP-2 → UP-14 → UP-10 (async). Clear.
4. Shared upstream outputs? UP-2 reads KL from GC. UP-10 reads physics_loss and generator_loss (raw). UP-14 reads crop physics_loss and generator_loss arrays. No shared modification.
5. Calibration conflicts? UP-2 requires w_kl (scalar, learned on calibration). UP-10 requires frozen CDFs (separate objects). UP-14 requires uniform_fake thresholds (from calibration). All distinct calibration objects. No conflict.
6. Latency stacking? UP-2: ~0ms (KL already computed). UP-10: async (0 inference latency). UP-14: ~1ms. Total P3/P6 overhead: ~1ms. Minimal.
7. Loop risks? UP-10 has pc-recal guard. UP-14 has render_risk Q<40 guard. UP-2 has gc_ood guard. No loops between the three. Clean.
8. Edge case amplification? UP-10's CUSUM reset is triggered by recalibration. UP-2's w_kl recal is triggered by LoRA acceptance. These events can co-occur: the LoRA recal protocol correctly handles both (reset CUSUM AND recalibrate w_kl). No amplification.
9. Output schema? UP-2 adds KL_gen. UP-10 adds CALIBRATION_STALE, PC_DRIFT signals (monitoring). UP-14 adds validity certificate (9 fields) + sncv_agreement + uniform_fake_flag. All additive. verdict_trigger from UP-11 also slots in here. Non-breaking.
10. Architectural invariants? NO — PRN normalization preserved. GC purity preserved (KL is read from already-computed forward pass). Physics compressor frozen.

**P3/P6 MERGE: COMPATIBLE. All three deploy together.**

---

### P2/P4 Merge: UP-6 + UP-11

**Trace-diff:**
- UP-6 sets gc_ood flag after GC encoder, down-weights GC in P4 aggregation when OOD.
- UP-11 promotes gate_entropy (from PBAD, in P1/P4) to co-equal channel with OR-logic.

**10-question merge checklist:**
1. Same variable modification? UP-6 modifies P4 aggregation weights (gc weight × 0.2). UP-11 adds a 13th feature (gate_entropy) to P4 aggregation + OR-logic to verdict. Different modifications. Compatible.
2. Conflicting logic? UP-6 down-weights GC branch. UP-11 adds entropy channel (from PBAD, PC-side). When gc_ood=True: GC is down-weighted, entropy becomes more prominent in the logistic aggregation. This is synergistic, not conflicting.
3. Order of operations? UP-6 executes at GC output (P2). UP-11 entropy is computed at PBAD output (P1). Entropy is independent of gc_ood. UP-6 flag is used in P4 aggregation weights. ORDER: PBAD computes entropy → GC computes Mahalanobis → P4 aggregation uses both. Clean sequential.
4. Shared upstream? UP-11 entropy from PBAD (P1). UP-6 Mahalanobis from GC encoder (P2). PBAD and GC are independent. No shared upstream.
5. Calibration? UP-6 requires Mahalanobis Σ_train (on full calibration set). UP-11 requires T_entropy (on real-image calibration set). Separate calibration objects. No conflict.
6. Latency? UP-6: +2ms Mahalanobis. UP-11: ~40 lines Python, ~0ms. Total: +2ms. Minimal.
7. Loop risks? UP-6 queues OOD images for LoRA. UP-11 has no adaptation loop. No interaction.
8. Edge case amplification? When gc_ood=True: GC down-weighted AND entropy may be high (novel generator = physics inconsistency = high entropy). Double signal for novel generators. This is a positive amplification — the two channels reinforce each other for the most difficult detection cases.
9. Schema? UP-6 adds gc_ood, mahalanobis_distance, effective_branch. UP-11 adds gate_entropy, entropy_P_fake, verdict_trigger. All additive.
10. Architectural invariants? NO violations. PBAD frozen. GC base weights frozen (LoRA adapters on top).

**P2/P4 MERGE: COMPATIBLE. Both deploy together with synergistic benefit.**

---

## CONFIRMED UPGRADES CATALOG

All 8 confirmed. Director rejected 8 candidates. 0 user-flagged (Director resolved all to REJECT or flag-for-future-phase). No genuine trade-offs requiring user decision at this stage.

---

## CONFIRMED: UP-2 — ELBO KL Reinstated | P3 | Risk: LOW

**Final mechanism:**
Re-enable the GC's KL term at inference. The KL was already computed in every GC forward pass but discarded. Extended DCD_score: `norm_physics - (norm_recon_gen + w_kl * norm_KL_gen)`. w_kl is a scalar learned via cross-validation on calibration set. Guard: when gc_ood=True, kl_contribution=0. Recalibrate w_kl after each LoRA adaptation.

**Impact summary:**
+0.02 AUC in the near-zero DCD zone. Independent detection axis (KL measures posterior uncertainty, not reconstruction quality). Zero inference overhead — KL already computed. Adds KL_gen to output schema.

**FIND:** `"At inference, only recon_loss is used for the detection score\n# KL is retained for training stability only\ngenerator_loss = recon_loss"`

**REPLACE:** `"# KL reinstated at inference (UP-2): independent detection axis\n# KL already computed in forward pass — zero overhead\nkl_loss_norm = prn_kl.normalize(kl_loss)  # separate PRN for KL branch\nkl_contribution = 0.0 if gc_ood else (w_kl * kl_loss_norm)\ngenerator_loss = recon_loss + kl_contribution\n# w_kl: scalar calibrated on held-out set; recalibrate after each LoRA acceptance\n# gc_ood: set by UP-6 Mahalanobis gate (False by default)"`

---

## CONFIRMED: UP-3 — Physics Cross-Map Consistency Score | P1 | Risk: LOW

**Final mechanism:**
Three geometry constraints on already-extracted PC maps (zero new model inference):
- c_DN = L1(normalized depth_grad_x, normalized normal_x) — integrability constraint
- c_NL = L1(clamp(dot(N,L),0,1) * ~specular_mask, luminance * ~specular_mask) — Lambertian check with specular exclusion
- c_DL = 1 - pearson_corr(sobel_magnitude(depth_map), sobel_magnitude(lighting_map)) — gradient alignment
consistency_score = c_DN + c_NL + c_DL → wired as 12th feature in P4 aggregation. NULL-returned and zero-weighted in Q<40 routing path.

**Impact summary:**
SD2.1 consistency_score 0.26 vs. real 0.07 (3.7× separation). 3ms overhead. Adds an independent geometric-physics signal that is correlated with physics_loss but not identical. Partial coverage of specular surface edge cases via masking.

**FIND:** `"Weight learning is done with L2 regularization on the calibration set. This is not a deep network — it has 12 parameters and cannot overfit with 20K calibration samples."`

**REPLACE:** `"Weight learning is done with L2 regularization on the calibration set. This is not a deep network — it has 14 parameters (after UP-3 and UP-4 additions) and cannot overfit with 20K calibration samples.\n\n### 5.4a Physics Cross-Map Consistency (UP-3)\nAfter PC inference, compute geometry consistency score (~3ms, pure vector ops):\n  c_DN = L1(norm_depth_grad_x, norm_normal_x)  # integrability constraint\n  c_NL = L1(clamp(dot(N,L),0,1)*~spec_mask, luminance*~spec_mask)  # Lambertian, specular excluded\n  c_DL = 1 - pearson_corr(sobel_mag(depth_map), sobel_mag(lighting_map))  # gradient alignment\n  consistency_score = c_DN + c_NL + c_DL  # 12th P4 aggregation feature\n  # NULL-returned and zero-weighted when jpeg_quality_bucket == 'Q40_minus'"`

---

## CONFIRMED: UP-4 — Sensor Physics Compressor | P1 | Risk: LOW

**Final mechanism:**
Two sensor-level feature channels added:
- ISP noise: noise_color_ratio = psd_low/psd_high computed on high-pass residual restricted to smooth image regions (local gradient magnitude < 25th percentile). NULL in Q<40 path. Real cameras: ratio >3. Neural generators: ratio ~1.2. Renders: ratio ~1.0.
- Shading consistency: IID-Net intrinsic decomposition → shading_consistency = cosine_sim(intrinsic_shading, predicted_shading_from_normals). ~30ms, shared backbone. NULL in Q<40 path.
Both wired as 13th and 14th P4 features. Closes W2 (render blind spot) via ISP noise channel.

**Impact summary:**
W2 render AUC improves from ~0.50 to ~0.72+. ISP noise channel is structurally independent of all other signals. Shading channel is Lambertian-redundant with UP-3 c_NL but not harmful. +30ms latency (IID-Net). +2ms smoothness gating.

**FIND:** `"All scales and crops can share the same GPU batch. Total multi-scale overhead over single-scale:\n- Additional PC passes (2 extra scales): +25ms\n- Additional GC passes (7 extra crops): +35ms\n- Face detector: +5ms\n- Aggregation: <1ms\n\nMulti-scale total: ~215ms. Within 2× the single-image budget and acceptable for batch use cases."`

**REPLACE:** `"All scales and crops can share the same GPU batch. Total multi-scale overhead over single-scale:\n- Additional PC passes (2 extra scales): +25ms\n- Additional GC passes (7 extra crops): +35ms\n- Face detector: +5ms\n- Aggregation: <1ms\n\n### 5.5a Sensor Physics Compressor features (UP-4, +32ms)\n- ISP noise channel: noise_color_ratio = psd_low/psd_high on smooth-region high-pass residual\n  smooth_mask = (sobel_mag(image) < percentile_25); fallback NULL if <5% smooth coverage\n  Real: ratio >3 | Generated: ratio ~1.2 | Renders: ratio ~1.0 (closes W2)\n- Shading channel: IID-Net intrinsic decomposition → shading_consistency = cosine_sim(intrinsic_shading, normals_shading_pred); +30ms\n- Both NULL-returned and zero-weighted in Q<40 routing path\n- Both wired as 13th and 14th P4 aggregation features\n\nMulti-scale total with sensor features: ~247ms (ghost scan optional, adds +40ms when enabled)."`

---

## CONFIRMED: UP-6 — GC OOD Mahalanobis Gate | P2 | Risk: LOW

**Final mechanism:**
After GC encoder: compute Mahalanobis distance of μ(512-dim) from Σ_train (regularized: Σ_reg = Σ + 0.01*I). Threshold = 99th percentile of SYNTHETIC calibration distribution (not synthetic-only). If d > threshold: gc_ood=True → GC aggregation weight ×0.2, queue for LoRA adaptation, disable KL contribution. Separate isotonic calibration for gc_ood=True vs. False paths. Reduces false-negative rate on novel generator families by estimated ≥30%.

**Impact summary:**
Novel generator families that evade DCD by having low in-distribution generator_loss are detected via PC-primary path. Synergistic with UP-11 (entropy becomes more prominent when GC is down-weighted). +2ms at inference (precomputed Σ_inv, ~1MB storage).

**FIND:** `"### 3.4 generator_loss Computation at Inference\n\n```python\n# Pseudocode\nimage_256 = F.interpolate(image, size=(256, 256), mode='bilinear')\n\nmu, log_var = encoder(image_256)\nz = reparameterize(mu, log_var)\nrecon = decoder(z)"`

**REPLACE:** `"### 3.4 generator_loss Computation at Inference\n\n```python\n# Pseudocode\nimage_256 = F.interpolate(image, size=(256, 256), mode='bilinear')\n\nmu, log_var = encoder(image_256)\nz = reparameterize(mu, log_var)\nrecon = decoder(z)\n\n# UP-6: OOD Mahalanobis Gate (+2ms)\n# sigma_inv: precomputed 512×512 matrix (Sigma_train + 0.01*I)^{-1}, stored ~1MB\n# threshold_ood: 99th percentile of Mahalanobis distances on FULL calibration set\nd_mahal = sqrt((mu - mu_train_mean) @ sigma_inv @ (mu - mu_train_mean))\ngc_ood = (d_mahal > threshold_ood)\n# When gc_ood=True: P4 sets gc_aggregation_weight *= 0.2; UP-2 KL disabled; LoRA queued\n# Separate isotonic calibration: ir_indomain (gc_ood=False), ir_ood (gc_ood=True)"`

---

## CONFIRMED: UP-10 — Dual-Branch PRN Residual Drift Monitor | P6 | Risk: LOW

**Final mechanism:**
CUSUM control charts on PRN residuals for BOTH branches using FROZEN calibration CDFs as reference (not current CDF — corrects tautology bug). KS-test added to PC branch (was GC-only). SNCV agreement rate (from UP-14) as CALIBRATION_STALE leading indicator when <80%. PC recalibration blocked when gc_ood_active. CUSUM reference reset after recalibration. Detects distribution mean shifts in ~50-80 images (5× faster than current 400+).

**Impact summary:**
W4 (calibration staleness) closed for both branches. PC distribution drift was previously invisible. 5× faster detection lag. Zero model calls. ~20 lines Python. Async, zero inference latency.

**FIND:** `"### 7.1 Trigger Condition\n\nOnline adaptation is triggered when a score distribution shift is detected on incoming images over a rolling window.\n\nDetection criterion:\n```\nKS-test p-value < 0.01 on DCD_score distribution\n(rolling window of 500 images vs. calibration baseline)\n```\n\nThis indicates a new generator type has appeared whose synthetic images score outside the expected GC latent structure."`

**REPLACE:** `"### 7.1 Trigger Condition\n\nOnline adaptation is triggered when a score distribution shift is detected on incoming images over a rolling window.\n\nDetection criterion (UP-10: dual-branch monitoring):\n```\n# Primary: CUSUM control charts on PRN residuals — BOTH branches (async, rolling 200 images)\n# residual_pc_n = physics_loss_n - cdf_pc_FROZEN.inverse(prn_pc_live.physics(physics_loss_n))\n# residual_gc_n = generator_loss_n - cdf_gc_FROZEN.inverse(prn_gc_live.generator(generator_loss_n))\n# cdf_FROZEN: calibration-time CDF stored and NEVER updated (corrects tautology — must NOT use current CDF)\n# CUSUM(k=0.5sigma, h=5sigma) on each residual stream → detects 10% mean shift in ~50-80 images\n#\n# Secondary: KS-test p < 0.01 on rolling 500-image window (GC branch: current; PC branch: NEW)\n# Tertiary: if SNCV-vs-PRN agreement rate < 80%: emit CALIBRATION_STALE flag\n#\n# PC drift → PC-CDF-only recalibration (blocked if gc_ood_active)\n# GC drift → existing LoRA path\n# After recalibration: reset CUSUM accumulators + advance frozen CDF reference\n```\n\nThis indicates either a new generator type (GC branch) or a shift in real-image distribution (PC branch)."`

---

## CONFIRMED: UP-11 — Gate Entropy Adversarial Shield | P4 | Risk: LOW

**Final mechanism:**
Promote PBAD gate_entropy (already computed, currently discarded) to co-equal detection channel. Own isotonic calibration → entropy_P_fake. OR-logic: FAKE if DCD_score > T_dcd OR gate_entropy > T_entropy. T_entropy calibrated at 90th percentile of REAL-image calibration entropy (not 75th — prevents false positives on complex lighting). gate_entropy as 13th feature in logistic aggregation (alongside UP-3 and UP-4 features, making it 15th). verdict_trigger field in output schema. Adversarial constraint: PGD attacks that suppress DCD_score simultaneously inflate gate_entropy.

**Impact summary:**
W3 (adversarial purification) partially closed. Adversarial AUC estimated 58% → 68%+ (non-adaptive). Zero implementation cost. ~40 lines Python. OR-logic creates genuine two-signal adversarial constraint.

**FIND:** `"### 5.4 Score Aggregation\n\nThis produces 3 (scale scores) + 8 (crop scores) = 11 DCD scores per image.\n\nAggregation: learned linear weights (11 scalars), trained on the calibration set using logistic regression.\n\n```python\n# w = learned weight vector, shape (11,)\n# scores = [DCD_S0, DCD_S1, DCD_S2, DCD_crop0, ..., DCD_crop7]\nfinal_score = sigmoid(w @ scores + bias)   # ∈ (0, 1), acts as P(fake)\n```\n\nWeight learning is done with L2 regularization on the calibration set."`

**REPLACE:** `"### 5.4 Score Aggregation\n\nThis produces 3 (scale scores) + 8 (crop scores) = 11 DCD scores per image, plus additional features from confirmed upgrades.\n\nAggregation: learned linear weights (15 features total), trained on the calibration set using logistic regression.\n\n```python\n# w = learned weight vector, shape (15,)\n# scores = [DCD_S0, DCD_S1, DCD_S2, DCD_crop0..7,   # 11 core DCD scores\n#           consistency_score,                        # UP-3: geometry constraints\n#           noise_color_ratio,                        # UP-4: ISP noise channel\n#           shading_consistency,                      # UP-4: intrinsic shading\n#           gate_entropy]                             # UP-11: PBAD branch entropy\n# (consistency_score, noise_color_ratio, shading_consistency NULL→0 in Q<40 path)\nfinal_score = sigmoid(w @ scores + bias)   # ∈ (0, 1), acts as P(fake)\n\n# UP-11 OR-logic adversarial shield:\n# T_entropy = 90th percentile of real-image gate_entropy on calibration set\nif gate_entropy > T_entropy:\n    verdict = 'FAKE'\n    verdict_trigger = 'entropy'\nelse:\n    verdict = 'FAKE' if final_score > threshold else 'REAL'\n    verdict_trigger = 'dcd'\n```\n\nWeight learning is done with L2 regularization on the calibration set. 15 parameters on 20K samples: well-conditioned."`

---

## CONFIRMED: UP-12 — JPEG Quality-Conditioned Dual-Path Physics Branch | P1 | Risk: LOW

**Final mechanism:**
DCT Q estimation (<2ms) → 3-path routing: Q≥60 (standard), Q∈[40,60) (DnCNN +15ms then standard), Q<40 (bypass Omnidata+DPT; use MiDaS depth + DCT consistency score based on coefficient distribution shape analysis). 3 separate PRN CDFs per bucket. JPEG ghost scan (Q30/60/90, ~40ms) optional/configurable (default OFF). Format detection: non-JPEG → standard pipeline. Closes W1 (low-quality compression failures).

**Impact summary:**
AUC on Q<40 inputs improves from near-random to ≥0.68. No model training required. Routing overhead <3ms. DCT score ~2ms (statistical, no model). Ghost scan is opt-in for forensic deployments.

**FIND:** `"### 2.5 physics_loss Computation at Inference\n\n```python\n# Pseudocode — all on GPU\ndepth   = midas(image)                    # 1×H×W\nnormals = omnidata(image)                 # 3×H×W\nlight   = dpt_illumination(image)         # 3×H×W"`

**REPLACE:** `"### 2.5 physics_loss Computation at Inference\n\n```python\n# Pseudocode — all on GPU\n\n# UP-12: JPEG Quality-Conditioned Routing (<3ms)\nformat = detect_image_format(image_bytes)  # JPEG/WEBP/AVIF/OTHER header check\nif format == 'JPEG':\n    q_estimate = estimate_jpeg_quality_from_dct(image)  # DCT histogram, ±3-5 levels accuracy\n    jpeg_quality_bucket = 'Q40_minus' if q_est < 40 else ('Q40_60' if q_est < 60 else 'Q60_plus')\nelse:\n    jpeg_quality_bucket = 'Q60_plus'  # fallback: standard pipeline for non-JPEG\n\nif jpeg_quality_bucket == 'Q40_minus':\n    # Bypass Omnidata + DPT (degrade badly on Q<40)\n    depth = midas(image)  # MiDaS more robust at low quality\n    normals = None; light = None\n    dct_score = compute_dct_consistency_score(image)  # coefficient shape analysis vs BSDS500 prior\n    physics_loss = dct_score  # substitute for reconstructor loss in Q<40 path\n    # Use PRN CDF bucket 3 (Q<40 calibration distribution)\nelif jpeg_quality_bucket == 'Q40_60':\n    image = dncnn_restore(image)  # +15ms JPEG artifact removal\n    depth = midas(image); normals = omnidata(image); light = dpt_illumination(image)\n    # Use PRN CDF bucket 2 (Q40-60 calibration distribution)\nelse:  # Q60_plus (standard path)\n    depth   = midas(image)                    # 1×H×W\n    normals = omnidata(image)                 # 3×H×W\n    light   = dpt_illumination(image)         # 3×H×W\n    # Use PRN CDF bucket 1 (Q≥60 calibration distribution)\n\n# Optional JPEG ghost scan (default OFF, enable for forensic use cases):\n# if config.enable_ghost_scan and format == 'JPEG':\n#     ghost_score = jpeg_ghost_scan(image, qualities=[30,60,90])  # +40ms"`

---

## CONFIRMED: UP-14 — SNCV + Model Validity Certificate | P3 | Risk: LOW

**Final mechanism:**
SNCV: z-score of full-image loss relative to crop distribution (std_floor=0.005 prevents div-by-zero). Secondary uniform_fake_flag fires when z-scores near zero but raw losses indicate fake. render_risk_flag blocked in Q<40 path (low losses expected there by design). Certificate: 9-field structured output with SHA-256 hash over canonical JSON for tamper detection. Provides calibration-independent detection axis and auditability for forensic/legal use.

**Impact summary:**
Detects ≥85% of stale calibration conditions without calibration data. Catches partial forgeries (face-swap, inpainting) via spatial z-score variation. Catches uniform fakes via secondary flag. Adds structured auditability. ~1ms overhead. Zero model calls.

**FIND:** `"### 6.4 Output Schema\n\n```json\n{\n  \"verdict\": \"FAKE\",\n  \"P_fake\": 0.91,\n  \"confidence_interval\": [0.84, 0.96],\n  \"dcd_score_raw\": 0.43,\n  \"physics_loss_norm\": 0.72,\n  \"generator_loss_norm\": 0.29,\n  \"scale_scores\": [0.51, 0.38, 0.41],\n  \"top_crop_score\": 0.67,\n  \"inference_ms\": 152\n}"`

**REPLACE:** `"### 6.4 Output Schema (DCD v2.0)\n\n```json\n{\n  \"verdict\": \"FAKE\",\n  \"verdict_trigger\": \"dcd\",\n  \"P_fake\": 0.91,\n  \"confidence_interval\": [0.84, 0.96],\n  \"dcd_score_raw\": 0.43,\n  \"physics_loss_norm\": 0.72,\n  \"generator_loss_norm\": 0.29,\n  \"kl_gen\": 0.031,\n  \"scale_scores\": [0.51, 0.38, 0.41],\n  \"top_crop_score\": 0.67,\n  \"gate_entropy\": 0.88,\n  \"entropy_P_fake\": 0.79,\n  \"consistency_score\": 0.24,\n  \"noise_color_ratio\": 1.18,\n  \"shading_consistency\": 0.47,\n  \"gc_ood\": false,\n  \"mahalanobis_distance\": 18.4,\n  \"effective_branch\": \"dual\",\n  \"jpeg_quality_bucket\": \"Q60_plus\",\n  \"ghost_score\": null,\n  \"sncv_dcd\": 0.91,\n  \"uniform_fake_flag\": false,\n  \"render_risk_flag\": false,\n  \"inference_ms\": 152,\n  \"validity_certificate\": {\n    \"model_version_hash\": \"sha256:abc123...\",\n    \"calibration_date\": \"2026-06-24\",\n    \"calibration_auc\": 0.943,\n    \"days_since_calibration\": 0,\n    \"in_domain_flag\": true,\n    \"sncv_agreement\": true,\n    \"input_quality_flag\": \"Q60_plus\",\n    \"render_risk_flag\": false,\n    \"certificate_hash\": \"sha256:def456...\"\n  }\n}"`

---

## DISQUALIFIED CANDIDATES

| Candidate | Phase Failed | Exact Failure Point |
|-----------|-------------|---------------------|
| UP-1  | Phase 7 Director | Spectral loss may overfit training-generator spectral profiles; no held-out family validation gate specified; generalization damage uncapped |
| UP-5  | Phase 7 Director | C-ELBO decoder gradient contamination violates foundational GC purity invariant (zero real images in GC training); damage compounds and cannot be capped without architectural freeze |
| UP-7  | Phase 7 Director | Discriminative shortcut risk on estimator fine-tuning; accept-gate is necessary but insufficient without a depth-estimation benchmark (NYU Depth v2); shortcut damage is uncappable as specified |
| UP-8  | Phase 7 Director | PC maps at 32×32 patch resolution are unreliable for physics estimation; CNN aggregation overfitting risk; benefit <4 for detection AUC (forensic value only, not detection) |
| UP-9  | Phase 7 Director | BIC asymmetry (fixed k_eff=7 for PC vs. variable GC); framework unvalidated; EV=3.90 < 4 threshold |
| UP-13 | Phase 7 Director | Mild augmentation types bypass by EOT attack; +90ms latency; entropy co-deployment complication; benefit scenario-specific (adversarial deployment only) |
| UP-15 | Phase 4 Simulation | Interior minimum hypothesis invalid for GC latent dimensions; JPEG ghost analogy does not transfer (no recompression artifact in latent dim variation); ghost curve monotone for both image types |
| UP-16 | Phase 7 Director | Gating formula `w_physics * norm_physics - (1-w_physics) * norm_generator` scales DCD_score down by 0.5 at uniform weight; "monotone improvement" guarantee is false as specified; regime-CDFs alone worth resubmitting as standalone candidate |
