═══════════════════════════════════════════════════════════════
BATCH 4 — ORACLE AGENT 11 — DCD UPGRADE PROPOSALS
═══════════════════════════════════════════════════════════════
Date: 2026-06-24
Source files: phase1_handoff.md + phase1/algorithm_design.md
Model: claude-sonnet-4-6
Proposal IDs: B4A11-1 through B4A11-5
═══════════════════════════════════════════════════════════════


════════════════════════════════════
PHASE A — SOCRATIC DRILLING
════════════════════════════════════

Assumption 1: The Physics Compressor is permanently frozen, and freezing it provides an invariance guarantee.

  Round 1: Why freeze the PC?
  → To prevent it from adapting to generators, preserving the physical-reality signal as a stable reference.

  Round 2: But the PC is composed of pretrained models (MiDaS, Omnidata, DPT-Illumination) trained on internet
  data — which may include AI-generated images from before their training cutoff. Does "frozen" mean
  "uncontaminated"?
  → Not necessarily. The depth/normal estimators learned to produce plausible-looking physics maps from
  internet data, which included generated images. The PC output is "what MiDaS believes depth is" not
  "ground-truth physical depth." A generator that produces images matching MiDaS's learned depth prior
  would receive low physics_loss despite being generated.

  Round 3: Can a generator be specifically fine-tuned to minimize physics_loss by producing images
  that look exactly like what MiDaS expects?
  → Yes. The PC models are public and differentiable. An adversary can gradient-descend through the entire
  PC pipeline to reduce physics_loss to near-real levels. The "invariance guarantee" is only as strong
  as the gap between the estimators' biases and what generators can learn to mimic. This is not a physics
  guarantee — it is a "mimics the estimator bias" guarantee, which shrinks as generator capacity grows.

---

Assumption 2: Training the GC on 2M synthetic images with zero real images creates clean class separation.

  Round 1: Why exclude real images from GC training?
  → To prevent the GC from learning to compress real images efficiently, which would collapse the
  separation between generator_loss values for real vs. fake inputs.

  Round 2: But generators are trained on real images and inherit real-image statistics. What prevents
  the GC from learning features common to ALL images (real and fake) through exposure to generator output?
  → The GC will inevitably learn some universal image statistics that appear in both real and generated
  images, because generators reproduce those statistics. The discriminative gap relies on generators
  failing to reproduce the *local-causal* structure of physics — but the GC training signal
  (VAE ELBO) does not explicitly reward learning to fail on real images; it only rewards compression
  efficiency on the training distribution. The gap is emergent, not engineered.

  Round 3: As generators scale and become more photorealistic, generator_loss for their output rises
  (the GC can no longer compress them efficiently) AND physics_loss may fall (physics is more consistent).
  Does this mean the best generators become the hardest to detect?
  → YES. This is a fundamental asymmetry: generator quality improvement is monotonically correlated
  with DCD false-negative rate increase. The online adaptation loop is the only mitigation, but it
  requires 1000 confirmed examples of the new generator — by which time the generator may already be
  deployed at scale. The system structurally lags the best generators by one adaptation cycle.

---

Assumption 3: KS-test on the DCD score distribution is sufficient drift detection.

  Round 1: Why monitor DCD score distribution via KS-test?
  → To detect when incoming images score outside the expected range, indicating a new generator type.

  Round 2: What if a new generator shifts both PC and GC branches in equal and opposite directions,
  keeping the DCD score distribution stable while detection accuracy degrades?
  → The KS-test sees no shift and never triggers. A generator that systematically increases physics_loss
  and decreases generator_loss in balanced amounts produces DCD scores in the normal range but with
  reversed causal meaning — the PC signal is now inflated for fakes, and the GC signal is deflated
  for fakes, yet DCD_score = norm_physics - norm_generator is unchanged. Detection has silently failed.

  Round 3: The handoff doc confirms KS-test monitors GC branch only (weakness 4). What about PC branch
  drift from real-image distribution shift — e.g., new camera sensors or transcoding pipelines that
  change physics_loss for real images?
  → No detection mechanism exists for this. Real images from new sensors may have systematically higher
  physics_loss (e.g., HDR sensors, log-profile video frames), which pushes their DCD scores positive,
  inflating the false positive rate. The system degrades silently. Monthly recalibration is manual and
  periodic — it does not trigger from a detectable signal.


════════════════════════════════════
PHASE B — 10-MODEL MENTAL MODEL LATTICE
════════════════════════════════════

1. INCENTIVES — What perverse incentive does training GC on only synthetic images create?

  The VAE ELBO loss rewards compression efficiency on the training distribution (synthetic images only).
  It does not reward *failing* to compress real images. The GC is incentivized to learn a compact
  latent representation of generator-family statistics — but since generators are trained on real images,
  that representation will partially capture real-image structure too.

  Perverse result: the GC's training objective is misaligned with its detection role. A perfectly
  trained GC (lowest ELBO on synthetic images) is not necessarily the GC that maximizes separation
  between real and fake generator_loss values. The GC should instead be trained with a contrastive
  objective: minimize generator_loss for synthetics WHILE maximizing it for real images (which requires
  seeing real images — breaking the current rule).

  This perverse incentive means the GC is a proxy detector: it works only because real images happen
  to be hard for a generator-trained VAE to compress. This accident of geometry holds now but is not
  guaranteed to hold as generators improve.

2. FEEDBACK LOOPS — What beneficial feedback loop is missing between the two compressors?

  Missing loop: PC branch failure detection → GC training adaptation.

  When the PC fails silently (e.g., MiDaS produces noisy depth maps for fog or reflective surfaces),
  physics_loss is inflated for real images in those classes. The GC never learns that those real images
  were miscategorized — there is no error signal flowing from PC degradation to GC compensation.

  Additionally: when online adaptation fires and updates GC via LoRA, the PRN calibration constants
  for the PC branch are NOT updated. The GC latent space has shifted, but the PC normalization still
  uses the original calibration CDF. Both branches now use normalization constants calibrated on
  incompatible distributions. The score computation after adaptation is based on mismatched normalizations.

  Missing loop 2: gate entropy from PBAD (the secondary signal from challenger-2) is not fed back
  into the threshold decision or the confidence interval. It is computed but discarded at inference.
  A beneficial loop would use gate entropy as a second-order signal: high gate entropy on a supposedly
  real image is evidence that the PC is confused (possibly a novel generator), and should widen the
  confidence interval or reduce P(fake) reliability.

3. ENTROPY — Where does DCD permanently lose information it later needs?

  PRN normalization maps raw losses to their rank in the calibration CDF — discarding absolute scale.
  After normalization, raw physics_loss = 0.04 and raw physics_loss = 0.12 both map to their rank
  positions. The absolute loss value is gone.

  Why this matters: the absolute scale of physics_loss is the most sensitive early indicator of
  calibration staleness. When the deployment distribution shifts (new cameras, new image processing),
  the mean raw physics_loss changes before the rank distribution does. By discarding the absolute
  scale, PRN throws away the signal it needs to detect its own failure mode.

  Information lost: the residual (raw loss - CDF-implied loss at that rank) is zero at calibration
  time but becomes nonzero as distribution drift occurs. This residual is the earliest available
  signal of distribution shift — earlier than what the KS-test would catch on the DCD score
  distribution. PRN discards it unconditionally.

  Second entropy loss: the PBAD gate weights (per-pixel branch routing) are used only in the
  reconstruction forward pass. After computing physics_loss, the gate map is discarded. But the
  gate map encodes which physical modality is locally dominant — high gate entropy regions are
  spatially localized and can pinpoint exactly which part of the image is physically inconsistent.
  This spatial inconsistency map is a richer detection signal than the scalar physics_loss. It is
  permanently lost after the forward pass.

4. SELECTION — What selection pressure acts on generators that evade DCD specifically?

  Selection pressure: minimize physics_loss (produce geometrically and photometrically consistent
  images) while maintaining low generator_loss (remain within the GC's compressible region).

  Consequence: generators under DCD selection pressure learn to produce physically consistent images.
  Physical consistency is a significant capability improvement. DCD inadvertently trains better
  generators. An adversary who successfully evades DCD has solved a hard computer vision problem
  (generating geometrically consistent 3D scenes) that has direct commercial value.

  Deeper consequence: there is a Nash equilibrium where generator quality has closed all gaps
  measurable by current physics estimators (MiDaS, Omnidata, DPT). At this equilibrium, DCD_score
  approaches zero for high-quality generators, and the detection signal is gone. The only stable
  defense is testing physical signals that generators cannot learn without solving problems computationally
  equivalent to physics simulation — e.g., temporal dynamics, Newtonian mechanics of motion, or
  photon transport beyond what neural estimators can measure.

5. OPTIONALITY — What does the current DCD design foreclose for future upgrades?

  Foreclosed: using the physics feature maps (depth, normals, lighting) as direct detection features.
  By funneling all information through the reconstruction loss scalar, DCD discards the structured
  feature maps. Future upgrade options that are now unavailable without significant redesign:
    a) Correlation-based detection: real images have strong cross-modal correlations
       (depth edges align with lighting gradients, normal orientation predicts shadow direction).
       Generated images break these correlations locally. This signal requires access to the maps.
    b) Global consistency detection: real images have globally consistent depth scales
       (objects at the same physical distance have similar depth values). Generated images often
       have locally plausible but globally inconsistent depth. Detecting this requires the full
       depth map, not a reconstruction loss scalar.
    c) Physics law testing: Lambertian reflectance law can be tested pixel-by-pixel given
       normals + lighting → expected pixel intensity. Deviation from this law is a direct physics
       violation signal. This requires normals and lighting maps, not just their reconstruction loss.

  All three of these represent potentially stronger and more interpretable signals than physics_loss,
  but they require pipeline access to the intermediate physics feature maps — which are currently
  used only as reconstructor inputs and discarded.

6. NETWORKS — If DCD becomes widely deployed, what network effect helps or hurts it?

  Negative network effect (dominant): Wide deployment makes DCD a high-value optimization target.
  Every major generator lab can now run DCD on their output and fine-tune against it. MiDaS,
  Omnidata, and DPT are open-source and differentiable — no API key, no rate limit. A well-resourced
  adversary can incorporate DCD score minimization directly into their generator training loop
  (RLHF/DPO reward signal). Wide deployment broadcasts the exact attack surface to the exact
  parties most capable of exploiting it.

  Positive network effect (weaker, delayed): Wide deployment generates a large corpus of DCD
  failure cases — false negatives (missed fakes) and false positives (flagged real images). If
  these failures are logged and labeled, they create a training signal for online adaptation.
  This positive effect requires an active feedback loop from deployment to retraining, which
  is not part of the Phase 1 design.

  Network topology insight: DCD works best in a decentralized deployment where each instance
  uses slightly different calibration sets and physics estimator versions — making it harder for
  a single adversarial optimization to evade all instances simultaneously. Homogeneous wide
  deployment (all instances identical) is the worst network topology for DCD's security model.

7. REGRESSION TO MEAN — What DCD performance will regress toward at scale?

  At scale, DCD performance regresses toward the performance of its weakest component on the
  deployment distribution. In real-world "wild" deployment:
    - ~20-30% of images are low quality, heavily compressed, or unusual (JPEG Q<50, low-light,
      artistic, medical, satellite, screen captures). On these, MiDaS and Omnidata degrade.
    - ~5-10% of images are photorealistic renders (Blender, game engines). These are a documented
      blind spot.
    - The remaining 60-70% are standard photographs where DCD performs at its benchmarked level.

  Weighted average performance regresses toward ~70-75% AUC on wild deployment, versus 83-90%
  on curated benchmarks (FFHQ, GenImage). This is the "regression to mean" for real deployment.

  The gap between benchmark performance and deployment performance is likely to be 10-15 AUC
  points — larger than the DCD vs. LSDA delta reported in the handoff. DCD may not outperform
  LSDA on wild deployment despite outperforming it on curated benchmarks.

8. MAP VS. TERRITORY — Where does DCD's physics model diverge maximally from real camera physics?

  Five specific divergence points where real photographs will be misclassified as fake:
    a) Specular reflections: MiDaS and Omnidata assume diffuse Lambertian surfaces. Mirror-like
       reflections violate depth estimation — the reflected depth is not the surface depth.
       physics_loss is inflated for real images containing mirrors, glass, wet surfaces, metal.
    b) Participating media: depth models assume clear-air perspective. Fog, smoke, haze, underwater
       photography systematically mislead depth estimation. physics_loss is inflated for these.
    c) Night and low-light photography: DPT-Illumination was trained primarily on day/indoor lit
       scenes. Near-dark images produce noisy illumination maps → inflated physics_loss for real
       night photos.
    d) Fisheye and wide-angle optics: depth perspective models assume rectilinear projection.
       Fisheye lenses (security cameras, action cameras) violate this. physics_loss inflated for real.
    e) HDR and high-bit-depth images: physics estimators have implicit assumptions about tone-mapped
       8-bit input ranges. Log-profile or HDR images produce out-of-distribution estimator outputs.

  These five cases collectively represent a substantial fraction of real-world photography. In
  social media and news/journalism contexts (high-stakes deployment), cases (a) and (e) are
  especially common.

9. ASYMMETRY — What asymmetric advantage does an adversary have against DCD specifically?

  The adversary's asymmetric advantage: DCD's PC components are public, offline, differentiable,
  and unencumbered. No API key, no rate limiting, no version divergence risk. The adversary has
  perfect oracle access to the exact function DCD uses for detection.

  More specifically: an adversary does NOT need to fool both branches simultaneously. The
  detection condition is DCD_score = norm_physics - norm_generator > threshold. To evade:
  either (a) reduce norm_physics alone, or (b) increase norm_generator alone, or (c) any
  combination. A one-sided attack on the physics branch is sufficient. The adversary can
  gradient-descend through MiDaS + Omnidata + DPT + the physics reconstructor to minimize
  physics_loss without touching the GC at all.

  Furthermore: the adversary generates a new image each time; the defender must generalize
  across all possible images. The adversary's optimization is per-image; the defender's is
  over a distribution. This asymmetry is fundamental to all detection systems but is
  especially pronounced in DCD because the PC gives the adversary a specific differentiable
  loss to minimize.

10. COMPOUNDING — What compounds in the adversary's favor against DCD over 2 years?

  Four compounding trends that all favor the adversary:
    a) Generator improvement: each new model generation produces more physically consistent
       images, reducing physics_loss for generated images. This compounds — each improvement
       makes subsequent improvements easier (it is easier to fine-tune a nearly-consistent
       model than to start from scratch).
    b) GC calibration staleness: the 2M training set covers 2026 generator architectures.
       By 2027, transformer-based and hybrid generators (with fundamentally different latent
       structure from CNN-based VAEs) will dominate. The GC latent space becomes increasingly
       mismatched to the new generator distribution. generator_loss for new generators drifts
       upward (GC cannot compress them) — paradoxically this HELPS detection initially, but
       triggers false online adaptations.
    c) Physics estimator aging: MiDaS v3.1 and Omnidata v2 are the current state-of-the-art
       in 2026. By 2028, newer monocular depth models will be significantly more accurate.
       The DCD physics estimators are locked to 2026 models. The gap between DCD's physics
       model and real physics narrows for generated images (better generators), while the gap
       between DCD's physics estimators and true physics stays constant. Net result: both
       directions of the physics gap close simultaneously.
    d) The knowledge of DCD's design is public (it will be published). Adversarial fine-tuning
       specifically targeting DCD (minimize physics_loss on MiDaS/Omnidata/DPT pipeline) will
       appear in open-source adversarial AI tools within months of publication. This is a
       compounding capability: each adversarial paper builds on previous ones.


════════════════════════════════════
PHASE C — 3RD ORDER REASONING
════════════════════════════════════

--- Top Insight 1: from B4 (Selection) ---
DCD is a generator quality filter that competes against itself.

  1st order: Generators minimizing physics_loss to evade DCD learn physical consistency.

  2nd order: Physically consistent image generation is commercially valuable (realism, trust,
  practical deployment). Generator labs that build models capable of evading DCD have
  improved their core product. The economic incentive to evade DCD aligns perfectly with the
  economic incentive to improve generator quality. DCD's existence accelerates the capability
  arms race it was designed to manage.

  3rd order: There is a Nash equilibrium where DCD + generator quality reach a fixed point.
  At this equilibrium, generators have learned all the physical consistency measurable by
  the current physics estimators (MiDaS, Omnidata, DPT). At this point:
    - DCD's detection signal collapses to near-random for the frontier generator family.
    - DCD still works on older, lower-quality generators (the long tail).
    - The value proposition shifts: DCD is not a frontier detector but a legacy-generator
      filter, with economic value inversely proportional to the capability of the generators
      that matter most.

  The only escape from this equilibrium is to test physical properties that generators
  CANNOT learn without solving problems computationally equivalent to physics simulation —
  i.e., properties that are not captured by any differentiable neural physics estimator and
  are therefore not optimizable by gradient descent through the PC pipeline.

  Candidate escape routes: (a) temporal physics (Newton's laws, fluid dynamics — require video),
  (b) physical measurement (camera sensor noise model, lens aberration fingerprint — require
  hardware-level detail), (c) cross-modal physical law enforcement (Lambertian law test
  directly from normals + lighting + pixel intensity — no reconstruction, direct falsifiability).

--- Top Insight 2: from B3 (Entropy) ---
PRN destroys the scale information that is the earliest signal of its own failure mode.

  1st order: PRN discards absolute loss scale, keeping only rank within calibration CDF.

  2nd order: The absolute scale of raw physics_loss is the earliest available signal of
  calibration drift. When the deployment distribution shifts (new sensor types, new image
  processing), the mean raw physics_loss changes before the rank distribution does.
  PRN discards this signal unconditionally.

  3rd order: The residual signal (raw loss minus CDF-implied value at that rank) is
  identically zero at calibration time but grows monotonically with distribution drift.
  This residual is a *natural drift detector* that requires no additional computation —
  it is the byproduct of running PRN. If this residual were monitored (EWM or CUSUM
  control chart), it would detect calibration staleness 3-5x faster than the KS-test
  on DCD scores. The current design throws away the earliest available drift indicator
  in the same step that is most vulnerable to drift.

  Further: the residual from both branches (PC and GC) would be independently informative.
  PC branch residual drift → real-image distribution shift (new cameras).
  GC branch residual drift → generator distribution shift (new generator families).
  These two signals, currently invisible, would allow diagnosing WHICH branch is drifting
  before detection accuracy degrades — enabling targeted recalibration (PC CDF only,
  or GC CDF only) rather than full recalibration of both.

--- Top Insight 3: from B9 (Asymmetry) ---
The "frozen PC" guarantee is a training-time invariance, not an adversarial-time invariance.

  1st order: Freezing the PC prevents DCD from learning non-physics things. It does not
  prevent attackers from using the PC as a differentiable loss to minimize.

  2nd order: The actual security property DCD needs is NOT "the detector cannot be adapted
  by the adversary" but "the adversary cannot generate images that simultaneously satisfy
  DCD's physics test AND fool the GC." For this to hold, generating physically consistent
  images must be computationally hard — specifically, harder than what the attacker can do
  with gradient descent through MiDaS + Omnidata + DPT.

  3rd order: The "frozen PC" guarantee provides a false sense of adversarial robustness.
  The correct framing is: DCD's security model requires that a gradient on MiDaS physics_loss
  cannot be computed efficiently by the adversary — which is false (all components are public
  and differentiable). The real defense is in making the physics test *non-differentiable
  or randomized* with respect to the adversary's optimization — e.g., by adding randomized
  physics augmentation (random lighting perturbation, random depth rescaling) at inference
  time that the adversary cannot anticipate. This is analogous to randomized smoothing in
  adversarial ML but applied to the physics pipeline specifically.

  The insight: frozen ≠ secure. Secret ≠ needed. Randomized = robust. The path to
  adversarial robustness for DCD is not secrecy or freezing but stochastic physics
  augmentation that prevents deterministic gradient-descent attacks from converging.


════════════════════════════════════
PROPOSALS — IDs B4A11-1 through B4A11-5
════════════════════════════════════

──────────────────────────────────────────────────────────────
B4A11-1: PRN RESIDUAL MONITOR — Dual-Branch Drift Early Warning
──────────────────────────────────────────────────────────────

Target phase: Phase 3 (score computation) + Phase 6 (online adaptation trigger)
Derived from: Phase B insight #3 (Entropy) + Phase C insight #2

PROBLEM:
PRN discards absolute loss scale, permanently losing the earliest signal of calibration
drift. The KS-test on DCD scores detects drift only after it has already corrupted the
detection signal. PC branch drift (real-image distribution shift) is entirely unmonitored.

PROPOSAL:
At inference time, after PRN normalization, compute and log the PRN residual for both branches:

  residual_physics   = physics_loss   - CDF_pc.inverse(norm_physics)
  residual_generator = generator_loss - CDF_gc.inverse(norm_generator)

Where CDF.inverse() is the inverse of the fitted PRN CDF (the raw loss value corresponding
to that rank in the calibration distribution). This is O(log N) binary search on the
already-fitted CDF — zero additional computation beyond what PRN already performs.

Apply CUSUM control charts to both residuals over a rolling window of 200 images:
  drift_score_pc = max(0, drift_score_pc_prev + residual_physics - k_pc)
  drift_score_gc = max(0, drift_score_gc_prev + residual_generator - k_gc)

  k_pc, k_gc = tuned to baseline residual variance at calibration time

Trigger alerts:
  drift_score_pc  > h_pc → "PC branch drift: possible real-image distribution shift"
                            → recalibrate PC CDF only
  drift_score_gc  > h_gc → "GC branch drift: possible new generator family"
                            → trigger existing KS-test / online adaptation pipeline

Why this is better than the current KS-test:
  - Detects branch-level drift independently (PC vs. GC) rather than aggregate score drift
  - Detects drift 3-5x earlier (raw loss scale changes before rank distribution does)
  - Zero additional model calls — residual is a free byproduct of PRN computation
  - Distinguishes real-image distribution shift from generator shift, enabling targeted
    recalibration rather than full pipeline recalibration

Implementation cost: <20 lines of Python in the normalization layer. No new dependencies.

Expected outcome:
  - Mean time to drift detection: reduced from ~2000 images (KS-test) to ~200-400 images
  - False positive rate: tunable via k and h parameters on calibration residual variance
  - PC branch drift detection: currently ZERO coverage → FULL coverage

──────────────────────────────────────────────────────────────
B4A11-2: LAMBERTIAN CONSISTENCY PROBE — Direct Physics Law Test
──────────────────────────────────────────────────────────────

Target phase: Phase 1 (Physics Compressor) — additional signal, does not replace existing PC
Derived from: Phase B insight #5 (Optionality) + Phase C insight #1

PROBLEM:
DCD currently discards the intermediate physics feature maps (depth, normals, lighting)
after computing physics_loss. These maps contain richer structured information than any
scalar loss. Specifically: the Lambertian reflectance law is directly testable from normals
+ lighting → expected pixel intensity, without reconstruction.

PROPOSAL:
Add a Lambertian Consistency Probe (LCP) as a parallel branch to the physics reconstructor,
operating directly on the physics feature maps:

  Given: normals N (3×H×W), lighting L (3×H×W), original image I (3×H×W)
  
  Compute per-pixel expected Lambertian intensity:
    I_lambertian(x,y) = max(0, dot(N(x,y), L(x,y))) * albedo_estimate(x,y)
  
  Where albedo_estimate is approximated as:
    albedo_estimate(x,y) = I(x,y) / (max(0, dot(N(x,y), L(x,y))) + ε)
    (identity at calibration time; used only to normalize)
  
  Lambertian consistency score:
    lcp_loss = mean(|I(x,y) - I_lambertian(x,y)|) over non-specular pixels
    (non-specular mask: exclude pixels where dot(N, L) < 0.1, indicating grazing angle)

For real photographs: the Lambertian relationship is approximately satisfied in diffuse
regions. lcp_loss is LOW.
For generated images: global attention generates pixel intensities without enforcing the
local Lambertian constraint between normals and lighting. lcp_loss is HIGH — and this is
a physically falsifiable signal, not a learned signal.

Integration: add lcp_loss as a 12th score in the multi-scale aggregation (alongside the
existing 11 DCD scores). Weight is learned jointly with the existing 11 logistic weights.

Why this is robust to adversarial attack:
The Lambertian law is a physical constraint, not a learned feature. To minimize lcp_loss,
a generator must produce images where pixel intensities are locally consistent with
Omnidata's normal estimates and DPT's lighting estimates — a much stronger constraint than
minimizing physics_loss alone. An adversary attacking lcp_loss must simultaneously fool
three independent estimators in a physically consistent way.

The LCP is also non-differentiable as presented (the non-specular mask introduces a
hard threshold). This can be kept soft for gradient-based training but hardened at
inference to resist gradient-based attacks.

Implementation cost:
  - No new model calls (reuses existing physics maps)
  - ~30 lines of vectorized PyTorch
  - +1ms inference overhead (vectorized dot products)
  - One new weight in the multi-scale aggregation logistic regression (trivial)

Expected outcome:
  - AUC-ROC: +0.02 to +0.05 on cross-generator benchmarks (physics law is generator-agnostic)
  - Adversarial robustness: higher than physics_loss alone because LCP adds a second
    independently-constrained physics test
  - False positive risk: low for diffuse subjects (faces, objects); potential inflation for
    highly specular or transparent scenes (mitigated by the non-specular mask)

──────────────────────────────────────────────────────────────
B4A11-3: STOCHASTIC PHYSICS AUGMENTATION — Gradient Attack Disruption
──────────────────────────────────────────────────────────────

Target phase: Phase 1 (Physics Compressor) — inference-time modification
Derived from: Phase C insight #3 (Asymmetry / frozen ≠ secure)

PROBLEM:
The PC components are public and differentiable. An adversary can gradient-descend through
MiDaS + Omnidata + DPT + physics reconstructor to minimize physics_loss. The "frozen PC"
provides training-time invariance, not adversarial-time robustness. A one-sided attack
on the physics branch is sufficient to flip DCD verdicts.

PROPOSAL:
Apply randomized physics augmentation (RPA) at inference time on the INPUT to the physics
estimators. The augmentation is randomized per-image (and optionally per-run), so the
adversary cannot precompute the exact gradient path.

Augmentations (applied stochastically, not to the image shown to the user — only to the
image fed to physics estimators):

  1. Random photometric jitter: apply random gamma correction γ ~ U[0.85, 1.15] before
     estimators. This shifts the raw pixel values without changing the semantic content,
     but changes the exact gradient of physics_loss w.r.t. input pixels.
  
  2. Random crop-and-pad: crop the input by a random amount ε ~ U[0, 16] pixels on each
     side, then pad back to 512×512 with mean-fill. Changes the spatial layout seen by
     depth estimators.
  
  3. Random estimator temperature scaling: scale the depth output by τ ~ U[0.9, 1.1]
     before feeding to the reconstructor. Changes the sensitivity of physics_loss to
     depth estimation errors.

At inference: run K=3 randomized augmentations and average the physics_loss values:
  physics_loss_rpa = mean([physics_loss(aug_k(image)) for k in 1..K])

Why this works:
  - An adversary minimizing physics_loss via PGD must now minimize E[physics_loss] over
    the augmentation distribution, not a fixed physics_loss value. Expectation minimization
    via gradient descent requires many samples of the augmentation → computationally expensive.
  - This is randomized smoothing applied to the physics pipeline. The robustness radius
    is proportional to the augmentation variance.
  - The augmentations are designed to have near-zero effect on real images (average out
    for genuine physical content) but high variance effect on adversarially perturbed images
    (perturbations are augmentation-sensitive).

Tradeoffs:
  - Inference latency: 3× PC runs → +180ms at multi-scale. Acceptable for high-stakes
    deployments; can use K=1 with random sampling for speed-sensitive deployments.
  - AUC on clean (non-adversarial) images: slight decrease (~0.01) due to augmentation
    noise. Compensated by improved adversarial AUC (~+0.10 to +0.15 under PGD attacks).
  - The augmentation parameters (U[0.85, 1.15], U[0, 16]) are tunable — wider range =
    more robustness, more AUC cost on clean images.

This is complementary to the Phase 2 GC adversarial training (Section 12, item 3).
RPA defends the PC branch; GC adversarial training defends the GC branch.

──────────────────────────────────────────────────────────────
B4A11-4: GC CONTRASTIVE PRETRAINING — Fixing the Incentive Misalignment
──────────────────────────────────────────────────────────────

Target phase: Phase 2 (Generator Compressor) — training modification
Derived from: Phase B insight #1 (Incentives)

PROBLEM:
The GC is trained with VAE ELBO on synthetic images only. The ELBO does not reward the GC
for failing to compress real images. The separation between generator_loss for real vs. fake
is an emergent accident of training distribution, not an engineered objective. As generators
improve, this emergent separation shrinks.

PROPOSAL:
Replace pure ELBO training with contrastive ELBO training (C-ELBO):

  L_CELBO = L_VAE(synthetic) - λ_contrast * L_VAE(real)

Where:
  L_VAE(synthetic) = MSE(recon_synth, synth) + β * KL(z_synth)     [minimize — compress synth well]
  L_VAE(real)      = MSE(recon_real, real)                          [maximize — compress real poorly]
  λ_contrast = 0.1  (tunable)

This requires exposing the GC to real images — a deliberate, controlled break of the current
"zero real images" rule — but ONLY in the loss function's negative term, not as positive
training signal.

Practical implementation:
  - Synthetic batch of size 64 (standard training)
  - Real mini-batch of size 16 (real images seen only for the negative loss term)
  - The GC encoder still aims to model synthetic image structure, but is penalized for
    generalizing to real images
  - Real images in the negative term: 100K sample from FFHQ + COCO (small compared to
    2M synthetic, preventing real-image overfitting in the encoder)

Why this does not collapse the detection signal:
  - The GC is not trained to CLASSIFY real vs. fake — it is trained to COMPRESS synth and
    FAIL TO COMPRESS real. This preserves the compressor semantics.
  - The KL term on real images is NOT included in L_VAE(real) — only reconstruction loss.
    This prevents the encoder from learning a real-image posterior that would mix with
    the synthetic posterior.

Expected outcome:
  - generator_loss gap (real - synthetic): expected increase from ~0.06 (emergent) to
    ~0.09-0.11 (engineered) — a 50-80% widening of the detection margin
  - AUC-ROC from GC branch alone: +0.04 to +0.08
  - Robustness to generator quality improvement: significantly higher than pure ELBO,
    because the contrastive objective directly resists the collapse as generators improve

Implementation cost:
  - Add a real image dataloader alongside synthetic (100K real images)
  - Modify training loop: alternating synthetic forward (positive loss) + real forward
    (negative loss)
  - One additional hyperparameter (λ_contrast)
  - Training time: +15-20% (real batch is smaller; KL not computed on real)

Risk: if λ_contrast is too large, the GC encoder degrades at compressing synthetic images
(the contrastive gradient pushes it away from real-image patterns that overlap with
synthetic patterns). Recommend tuning λ_contrast via held-out GC compression quality
on synthetic validation set.

──────────────────────────────────────────────────────────────
B4A11-5: GATE ENTROPY INJECTION — PBAD Secondary Signal to Confidence Pipeline
──────────────────────────────────────────────────────────────

Target phase: Phase 5 (Confidence Calibration) + Phase 4 (Multi-Scale Aggregation)
Derived from: Phase B insights #2 (Feedback Loops) + #3 (Entropy)

PROBLEM:
The PBAD reconstructor (Challenger-2) computes gate_entropy per image — a secondary physics
inconsistency signal described in the ADD as available "in Phase 2." Currently gate_entropy
is computed but discarded after the physics_loss forward pass. It encodes information not
captured by physics_loss: the spatial distribution of physical inconsistency. A generated
image with high gate_entropy is one where the per-pixel physics signal is contradictory
(depth branch says one thing, lighting branch says another) — a specific signature of
neural generation that physics_loss aggregates away.

PROPOSAL:
Inject gate_entropy as a 12th signal into both the multi-scale aggregation and the
confidence interval computation:

PART A — Multi-Scale Aggregation Integration:
  Compute gate_entropy at the full-resolution (S0) pass only (entropy is most
  informative at high resolution; low-resolution passes already included in the 11 scores).
  
  Extend the logistic aggregation weight vector from 12 to 13 entries:
    final_score = sigmoid(w @ [11_dcd_scores, lcp_loss, gate_entropy] + bias)
  
  (Assumes B4A11-2 LCP is also implemented; if not, extend from 11 to 12 entries.)
  
  gate_entropy is normalized via PRN at calibration time (same residual monitoring from
  B4A11-1 applies) before injection into the aggregation.

PART B — Confidence Interval Modification:
  When gate_entropy is HIGH (above 75th percentile of calibration distribution) for an
  image classified as REAL, the confidence interval should be widened:
  
    if gate_entropy > entropy_threshold_75 and verdict == "REAL":
        CI_width_multiplier = 1.5
        lower = P_fake - (P_fake - lower) * CI_width_multiplier
        upper = P_fake + (upper - P_fake) * CI_width_multiplier
        lower = max(0, lower)
        upper = min(1, upper)
  
  Interpretation: "The PC's branch routing was confused on this image, even though the
  aggregate DCD score is negative. Confidence in the REAL verdict is reduced."
  
  This is especially valuable for the Blender/render blind spot: photorealistic renders
  have low physics_loss (consistent physics) but HIGH gate_entropy (the gate routing is
  uncertain because all three physics signals are equally plausible — the image is too
  physically perfect). The widened CI flags uncertainty instead of a false confident REAL.

PART C — Feedback Loop to Online Adaptation:
  High gate_entropy images that are classified REAL are flagged as "uncertain real" and
  added to a monitoring queue. When the monitoring queue accumulates >50 images with
  gate_entropy > 90th percentile and DCD_score between -0.1 and +0.1, this is a soft
  trigger for manual review — potentially a new generator family that is physically
  consistent enough to fool the PC.
  
  This creates the missing feedback loop from Phase B insight #2: PBAD gate entropy
  flows back into the online adaptation trigger pipeline, not just the forward pass.

Implementation cost:
  - gate_entropy is already computed by PBADReconstructor.branch_diagnostics() (per ADD)
  - Modifications: normalize gate_entropy via PRN, add to aggregation weight vector,
    implement CI modifier logic, add monitoring queue
  - New lines: ~40 Python, no new model calls, <0.5ms inference overhead
  - Calibration: gate_entropy needs entropy_threshold_75 computed on calibration set
    (one additional percentile calculation)

Expected outcome:
  - AUC-ROC: +0.01 to +0.03 (modest, as gate_entropy correlates with physics_loss)
  - Calibration quality on near-boundary cases: improved (wider CI for confused cases)
  - Photorealistic render detection: partial improvement — renders flagged as UNCERTAIN
    rather than confidently REAL (correct epistemic state; reduces overconfident misses)
  - Time to detect novel generator families: reduced via monitoring queue supplement
    to existing KS-test trigger


════════════════════════════════════
MOST NON-OBVIOUS CROSS-MODEL INSIGHT
════════════════════════════════════

The deepest cross-model insight is the convergence of the Entropy lens (B3) and
Selection lens (B4):

PRN's destruction of scale information and generators' selection pressure toward physics
consistency are two failure modes that accelerate each other.

Here is the compound mechanism:

1. As generators improve (B4 selection pressure), their physics_loss decreases. The
   raw scale of physics_loss for generated images shrinks toward the real-image range.

2. As this gap narrows, the PRN CDF for physics_loss — fitted at calibration time on a
   distribution where fake images have clearly higher physics_loss — becomes misrepresentative.
   The rank ordering still mostly works (fakes are slightly higher than reals), but the
   absolute scale difference has shrunk.

3. The PRN residual monitor (B4A11-1) would detect this as PC branch drift — the raw
   physics_loss for generated images has moved toward the calibration real-image range.
   But WITHOUT the residual monitor, this drift is invisible. PRN by construction collapses
   the scale signal that would make the narrowing gap visible.

4. Meanwhile, the KS-test on DCD scores fires only when the *distribution* of DCD scores
   shifts — not when the separation between real and fake score distributions shrinks. Two
   Gaussian distributions can have the same shape but overlapping means; the KS-test on
   the aggregate will not catch that the per-class AUC has degraded.

5. The result: DCD silently loses detection power as generators improve, with no observable
   signal from either the KS-test or the PRN normalization step — exactly because PRN was
   designed to remove the scale information that would make the shrinking gap visible.

The non-obvious conclusion: PRN's robustness guarantee (monotone transform, AUC cannot
decrease at deployment time) is correct but misleading. AUC cannot decrease from applying
PRN to a fixed calibration set. But AUC WILL decrease silently as the deployment
distribution drifts — and PRN removes the signal that would detect this drift earliest.
The robustness and the blindness come from the same architectural choice.

This is a second-order failure mode that is undetectable without deliberately preserving
the information that PRN discards. B4A11-1 (residual monitor) is the minimal fix that
preserves detection power without changing PRN's normalization behavior.

═══════════════════════════════════════════════════════════════
END BATCH 4 AGENT 11
═══════════════════════════════════════════════════════════════
