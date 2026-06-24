# Phase 3 — Two-Pass Loop Detection Screen
# All 16 Candidates | Date: 2026-06-24

---

## OVERVIEW

A HARMFUL LOOP is any feedback path in which a candidate's output feeds back into its own
input (directly or through downstream components), causing: runaway adaptation, score
collapse, self-reinforcing false predictions, or calibration corruption.

Two passes:
- Pass 1: Structural loop scan — trace data flow; flag any cycle where output ↔ input.
- Pass 2: Emergent behavior scan — identify candidates whose interactions could create
  indirect loops through shared state (PRN CDFs, logistic weights, LoRA adapters).

DISQUALIFICATION criterion: candidate contains a HARMFUL LOOP with no structural break.
A loop that is broken by a hard gate, one-time computation, or read-only inference path
is NOT harmful.

---

## PASS 1 — STRUCTURAL LOOP SCAN

### UP-1: GC Spectral-Perceptual Training Loss
Data flow: training loss → GC weights (training-time only) → inference generator_loss.
Loop check: inference output does NOT feed back into training. Training is a one-time event.
Loop detected: NO.
Status: PASS.

### UP-2: ELBO Log-Likelihood Ratio Scoring
Data flow: GC encoder → μ, log_σ² → KL → DCD_score.
KL is a deterministic function of μ, log_σ² for a fixed model.
Does DCD_score feed back into GC weights or CDFs? No — PRN CDFs are frozen at calibration.
Does reinstating KL affect what GC encoder learns? No — training is complete.
Loop check: one-directional flow. μ/log_σ² computed, KL derived, score emitted. No cycle.
Loop detected: NO.
Status: PASS.

### UP-3: Physics Cross-Map Consistency Score
Data flow: depth_map, normal_map, lighting_map → consistency_score → P4 aggregation feature.
consistency_score is a pure read-only function of already-computed PC maps.
Does consistency_score feed back into PC computation? No — PC runs first, maps are frozen
for the rest of the pipeline.
Loop detected: NO.
Status: PASS.

### UP-4: Sensor Physics Compressor
Data flow: image → ISP noise residual → noise_color_ratio; image → IID-Net → shading_consistency.
Both are additional feature extraction passes, output only used as P4 aggregation inputs.
Does noise_color_ratio or shading_consistency feed back into MiDaS/Omnidata/DPT?
No — all estimators run independently; ISP pass is a separate high-pass filter.
Loop detected: NO.
Status: PASS.

### UP-5: GC Contrastive ELBO Training
Data flow: training loss C-ELBO = L_ELBO(synth) - λ * L_recon(real) → GC weights.
The penalty term L_recon(real) uses real images as a repulsor.
Does GC decoder see real images? The mechanism specifies "KL NOT computed on real path,
decoder never trained on real images" — but L_recon(real) means the decoder DOES compute
a reconstruction of real images to get the loss gradient. This is fine for training.
Is there a feedback loop? Training is one-shot. The resulting GC weights are frozen at
inference. The real-image penalty does not adapt during deployment.
Potential concern: if real images in contrastive batch drift toward generated-like images
(distribution shift in the training set), the penalty could push GC to reconstruct
generated-looking real images better, narrowing the gap. But this is a training data
quality issue, not a structural loop.
Loop detected: NO.
Status: PASS. (Flag for audit: real-image contamination risk in contrastive batch.)

### UP-6: GC OOD Mahalanobis Gate
Data flow: GC encoder → μ(512) → Mahalanobis(μ, Σ_train) → gc_ood flag → P4 weight modifier.
The Σ_train covariance matrix is fitted ONCE on calibration fake images and frozen.
Does the gc_ood flag affect GC weights or Σ_train? No.
Does down-weighting GC in P4 feed back into GC encoder? No.
Does queuing for LoRA adaptation create a loop? LoRA is an asynchronous, gated process
that requires 1000+ confirmed labels before triggering. Not a real-time feedback path.
Loop detected: NO.
Status: PASS.

### UP-7: Contrastive Sharpening of Estimator Heads
Data flow: contrastive fine-tune loss → final 2 layers of MiDaS/Omnidata/DPT → PC output.
Fine-tuning is one-time post-training phase with an accept-gate.
Does PC output feed back into the contrastive fine-tuning? No — fine-tuning is completed
before deployment; inference physics_loss is read-only.
Accept-gate breaks any implicit loop: if physics_loss_real increases, adapter is REJECTED.
Loop detected: NO.
Status: PASS.

### UP-8: Spatial DCD Map + CNN Aggregator
Data flow: PC maps (cropped) + patch GC → DCD_map[16×16] → CNN aggregation head → final_score.
CNN aggregation head is trained once on calibration data, frozen at deployment.
Does DCD_map feed back into PC or GC computation? No — all models are frozen at inference.
Does CNN head output feed back into patch GC? No.
Loop detected: NO.
Status: PASS.

### UP-9: BIC Branch Complexity Matching
Data flow: GC encoder μ/log_σ² → active_latent_dims (k_eff) → BIC_gen → DCD_BIC.
k_eff is a deterministic function of the frozen GC's per-dimension KL at inference.
Does DCD_BIC feed back into GC latent dim selection? The mechanism mentions "reduce GC
latent dim from 512 to 256 if BIC_GC >> BIC_PC" — this is a MODEL CHANGE decision, not
a runtime feedback. If treated as a one-time architectural decision pre-deployment, no loop.
If treated as runtime: then at each inference, BIC output could trigger dynamic latent
dim changes → this WOULD be a harmful loop. The mechanism does not specify runtime
adaptation; it is framed as an audit tool with a one-time structural adjustment.
PASS conditional on: BIC-based latent dim adjustment is a training/architecture decision
made ONCE before deployment, not an inference-time feedback.
Loop detected: NO (conditional).
Status: PASS (with constraint).

### UP-10: Dual-Branch PRN Residual Drift Monitor
Data flow: PRN CDFs → norm_physics, norm_generator → residuals_physics, residuals_gen →
CUSUM charts → drift flag → triggers PC recalibration or GC LoRA.
KEY QUESTION: can drift detection trigger CDF updates that feed back into the residual
computation itself?
PC drift triggers "PC-CDF-only recalibration" — this UPDATES the PRN CDFs.
After update: residual_physics = physics_loss - CDF_pc.inverse(norm_physics) uses the
NEW CDF. If the new CDF is fitted on drifted data, residuals compress toward zero, which
could mask further drift. This is a SELF-MASKING LOOP:
  drift detected → CDF recalibrated → residuals shrink → drift no longer detectable.

Is this harmful? YES IF the recalibrated CDF is used immediately without a validation
gate. The drift may not be benign (it could reflect a new generator family that should
trigger LoRA, not just recalibration).
HOWEVER: the mechanism specifies PC drift → PC-CDF-only recalibration, GC drift →
existing LoRA path. These are separate triggers. The self-masking risk exists only if
PC drift is ALWAYS resolved by CDF recalibration without checking whether it coincides
with a new generator type.

VERDICT: LOOP SEED PRESENT. Not immediately harmful (recalibration is offline/gated),
but requires a validation gate: "PC recalibration must not coincide with GC OOD flag."
NOT DISQUALIFIED — loop is breakable with a guard clause.
Status: PASS (requires guard: PC recalibration gated against simultaneous GC OOD flag).

### UP-11: Gate Entropy Adversarial Shield
Data flow: PBAD gate_entropy → isotonic calibration → entropy_P_fake → OR-logic verdict.
Does verdict feed back into PBAD computation? No — PBAD is a frozen model.
Does entropy_P_fake feed back into the isotonic calibration? No — isotonic regression is
frozen at calibration time.
Does CI widening (1.5× when gate_entropy > 75th percentile on REAL verdict) affect
future entropy computation? No — CI is a post-hoc output modifier only.
Loop detected: NO.
Status: PASS.

### UP-12: JPEG Quality-Conditioned Dual-Path Physics Branch
Data flow: DCT Q estimate → routing decision → physics pipeline variant → PRN CDF bucket.
Does routing decision feed back into DCT Q estimation? No.
Does ghost_score down-weight PC in aggregation? Yes, but this is a one-way P4 modifier.
Does the Q-conditioned CDF bucket get updated based on routing results? No — CDFs are
fitted once on calibration data and frozen.
Loop detected: NO.
Status: PASS.

### UP-13: Stochastic Physics Augmentation
Data flow: random augmentations → K physics_loss values → averaged physics_loss → PRN.
Are augmentations seeded by previous inference results? No — U[...] draws are independent.
Does averaged physics_loss feed back into augmentation parameters? No.
The randomness is injection-only (input perturbation), not state-dependent.
Loop detected: NO.
Status: PASS.

### UP-14: SNCV + Model Validity Certificate
Data flow: 11-crop losses → z_physics, z_generator → DCD_sncv → in_domain flag → output.
Does in_domain flag affect PC or GC computation? No.
Does SNCV agreement monitor affect PRN CDFs? No — it flags but does not update them.
Does the validity certificate feed back into the detection score? No — certificate is
metadata appended to output, not used in score computation.
Loop detected: NO.
Status: PASS.

### UP-15: DCD Ghost Curve (Hybrid)
Data flow: image → 4 GC VAEs (64/128/256/512) → ghost_curve → ghost_score → DCD_ghost.
Do ghost_curve values feed back into GC training? No — all 4 VAEs are frozen at inference.
Does DCD_ghost affect which VAE dimension is used? No — all 4 are always run.
POTENTIAL CONCERN: DCD_ghost = ghost_score * (1 + bic_penalty). The bic_penalty uses
k_eff from gc[512]. If k_eff is high for images that are already classified FAKE by
DCD_prn, the bic_penalty amplifies an already-strong signal. This is NOT a loop — it is
score amplification. Amplification can cause overconfidence but not oscillation.
Loop detected: NO.
Status: PASS.

### UP-16: Physics-Regime Content Routing
Data flow: MobileNetV3 → regime class C → PRN CDF selection → norm_physics/norm_generator →
DCD_gated.
Does DCD_gated feed back into regime classification? No.
Does regime classification update the PRN CDFs? No — CDFs are pre-fitted per regime.
Does content-conditioned gating weight w_physics feed back into MobileNetV3? No.
Loop detected: NO.
Status: PASS.

---

## PASS 2 — EMERGENT INTERACTION LOOPS

Examines pairs/groups of candidates that could create indirect loops through shared state.

### Interaction: UP-6 (OOD Gate) + UP-10 (Drift Monitor)

UP-6 down-weights GC when OOD detected → GC branch contributes less to final_score.
UP-10 monitors GC branch residuals via PRN.
When UP-6 fires: GC effectively removed from scoring path.
Does UP-10 still receive GC residuals? Yes — UP-10 monitors raw generator_loss, not
the aggregation-weighted version. No interference.
Does GC drift monitoring in UP-10 trigger LoRA adaptation when UP-6 OOD is active?
YES — this creates a potential conflict: UP-6 says "this image is OOD for GC, down-weight
it" while UP-10 simultaneously tries to adapt GC to this distribution.
LoRA adaptation requires 1000 confirmed images, so it is not a real-time loop. But the
two mechanisms need to be coordinated: UP-6 OOD queuing and UP-10 LoRA trigger must use
the SAME confirmed-image pool to avoid double-triggering.
VERDICT: NOT a harmful loop, but a coordination requirement. Flag for implementation.

### Interaction: UP-11 (Gate Entropy) + UP-13 (Stochastic Augmentation)

UP-13 adds random augmentations before physics estimators.
Augmented images produce different gate entropy values in PBAD.
UP-11 uses gate_entropy as a detection signal.
Does augmentation noise inflate gate_entropy artificially? POTENTIALLY: random crop-pad
and gamma shifts will cause PBAD branches to disagree more on augmented inputs even for
real images — inflating entropy.
If entropy threshold T_entropy is calibrated WITHOUT augmentation, it will be systematically
lower than the entropy produced under augmentation → false FAKE entropy flags on real images.
VERDICT: UP-11 and UP-13 CANNOT both be deployed without re-calibrating T_entropy under
augmented conditions. If deployed independently, safe. If deployed together, augmentation
augments the entropy signal → threshold mismatch → false positive rate increase.
NOT a loop, but a CALIBRATION CONTAMINATION RISK. Flag: if both deployed, entropy calibration
must use augmented inputs.

### Interaction: UP-12 (JPEG Routing) + UP-16 (Content Routing)

Both implement routing layers that select different PRN CDFs.
If applied sequentially: Q-conditioned CDF selection + regime-conditioned CDF selection.
Can both select different CDFs simultaneously? Yes — they operate on different axes (quality
vs. content). The combined space is 3 quality buckets × 4 regimes = 12 CDFs.
If only 8 CDFs are fitted (UP-16's design) or 3 (UP-12's design), combining them requires
12 CDFs fitted at calibration. This is feasible but requires adequate calibration set size
per cell (~1500+ per cell from 20K total = manageable but tight for rare cells like
"Q<40 outdoor").
VERDICT: NOT a loop. Combinatorial calibration data requirement. Flag for implementation.

### Interaction: UP-10 (Drift Monitor) + UP-14 (SNCV Agreement)

UP-10 clause C: if SNCV vs. PRN agreement rate < 80%, flag CALIBRATION_STALE.
UP-14 computes SNCV agreement on each inference.
UP-10 uses rolling agreement rate to trigger CALIBRATION_STALE flag.
Does CALIBRATION_STALE trigger CDF recalibration? UP-10 specifies PC drift → CDF recal.
CALIBRATION_STALE is a softer flag — it does NOT automatically recalibrate.
Is there a loop? Only if CALIBRATION_STALE feeds back into SNCV computation, which it
does not (SNCV uses fixed crop-based self-normalization with no external state).
VERDICT: No loop. Clean interaction.

### Interaction: UP-5 (Contrastive ELBO) + UP-6 (OOD Gate)

UP-5 introduces real images into GC training as repulsors.
UP-6 Mahalanobis covariance Σ_train is fitted on calibration FAKE images.
After UP-5 training: GC latent space has been pushed away from real images. The μ
distribution of real images in the GC latent space will be MORE spread out (further from
fake-image cluster). This means Σ_train (fitted on fake-image μ) may have slightly tighter
covariance than without UP-5, making the Mahalanobis distance for novel generators even
higher → UP-6 OOD gate becomes MORE sensitive.
Is this a loop? No — the effect is one-directional (training time → inference covariance).
It is a positive interaction (UP-5 makes UP-6 more accurate), not a feedback cycle.
VERDICT: No loop. Beneficial interaction.

---

## LOOP SCREEN RESULTS

| Candidate | Pass 1 | Pass 2 | Status |
|-----------|--------|--------|--------|
| UP-1  | PASS   | Clean  | SURVIVING |
| UP-2  | PASS   | Clean  | SURVIVING |
| UP-3  | PASS   | Clean  | SURVIVING |
| UP-4  | PASS   | Clean  | SURVIVING |
| UP-5  | PASS   | Clean  | SURVIVING (flag: real-image contamination risk in contrastive batch) |
| UP-6  | PASS   | Clean  | SURVIVING |
| UP-7  | PASS   | Clean  | SURVIVING |
| UP-8  | PASS   | Clean  | SURVIVING |
| UP-9  | PASS (conditional: BIC adjustment must be pre-deployment only) | Clean | SURVIVING (conditional) |
| UP-10 | LOOP SEED (self-masking CDF recal) — breakable with guard | Coord flag (UP-6) | SURVIVING (requires guard) |
| UP-11 | PASS   | Calibration contamination if co-deployed with UP-13 | SURVIVING (note: re-calibrate if UP-13 also deployed) |
| UP-12 | PASS   | Combinatorial CDF with UP-16 | SURVIVING |
| UP-13 | PASS   | Calibration contamination on UP-11 if co-deployed | SURVIVING |
| UP-14 | PASS   | Clean  | SURVIVING |
| UP-15 | PASS   | Clean  | SURVIVING |
| UP-16 | PASS   | Combinatorial CDF with UP-12 | SURVIVING |

---

## SUMMARY

Loop-disqualified count: 0

All 16 candidates survive loop screening.

Notable flags (not disqualifications):
- UP-10: self-masking loop SEED — requires guard clause (PC recal blocked when GC OOD active)
- UP-11 + UP-13 co-deployment: entropy threshold must be re-calibrated under augmentation
- UP-9: BIC latent-dim adjustment must be pre-deployment architectural decision only
- UP-12 + UP-16 co-deployment: requires 12-cell calibration matrix (3 quality × 4 regime)

All 16 candidates proceed to Phase 4 simulation.
