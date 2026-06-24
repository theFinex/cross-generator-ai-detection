<!-- BISOCIATOR — Batch 2 Agent 8 | IDs: B2A8-1 through B2A8-4 -->

# BISOCIATOR OUTPUT — Cross-Domain Structural Analogies for DCD

---

## B2A8-1 — FRAME: MEDICINE / DIFFERENTIAL DIAGNOSIS

### Source Mechanism
Clinicians do not run all tests simultaneously and average them. They sequence tests by **information gain** (highest likelihood ratio first), then stop early when one hypothesis achieves decisive posterior probability. The key instrument is the **pre-test vs. post-test probability update** — each test either confirms or rules out a candidate diagnosis, and the clinician tracks which tests best discriminate A from B given the CURRENT evidence state, not a fixed global ordering.

Borrowed sub-mechanism: **Pathognomonic Signs** — certain findings are specific enough to be diagnostic on their own (Koplik spots = measles, period). A pathognomonic sign short-circuits the entire differential. Its complement: **Sensitive signs** that are present in disease A but absent in disease B at high frequency — these are the strongest discriminators.

### DCD Upgrade Proposal

**Sequential Scale Gating via Information-Gain Ordering**

DCD currently computes all 11 multi-scale scores unconditionally and aggregates them with learned weights. The medical analogy exposes a better approach:

1. Compute the single cheapest discriminating signal first (S0 full-resolution DCD score, ~130ms).
2. If |DCD_S0| > high_confidence_threshold (e.g., |score| > 0.60), **halt and emit verdict**. This is the pathognomonic sign case — one test is decisive.
3. If S0 is ambiguous (score in [-0.20, +0.20]), proceed to the next highest-information crops (face tight-crop or top-3 crops by gate_entropy, ~50ms additional).
4. Only if still ambiguous, run full 11-score multi-scale (~85ms additional).

This is not a speed optimization bolted on — it is a principled information-theoretic structure:
- The threshold pairs map to sensitivity/specificity tradeoffs, not arbitrary cutoffs.
- The ambiguous band ([-0.20, +0.20]) should be calibrated on the held-out set as the empirical interval where single-scale AUC drops below 0.80.
- Early-halt verdicts report tighter CI (they only occur when the single-scale score is extreme, so bootstrap variance is low).

**Secondary mechanism: gate_entropy as pathognomonic sign**

The PBAD `gate_entropy` diagnostic (already promoted) maps exactly to a pathognomonic sign: a generated image with high gate entropy means the three physics branches (depth/normals/lighting) are contradicting each other — this is structurally impossible in a real photograph. A threshold on gate_entropy alone (e.g., entropy > 1.8 nats) could function as a REAL-image excluder (ruling-out test), even before the DCD score is computed. This is the medical "rule-out" step.

**Concrete addition:** Add a `GateEntropyHalt` layer that fires before normalization if gate_entropy > threshold_out — emit FAKE with high confidence without computing GC branch at all. Saves ~40ms on strongly inconsistent generated images.

---

## B2A8-2 — FRAME: FORENSIC DOCUMENT EXAMINATION / LIKELIHOOD RATIO CALIBRATION

### Source Mechanism
Forensic document examiners (FDEs) testifying in court are required to express findings as a **calibrated likelihood ratio (LR)**: not "I believe this is a match" but "the probability of observing this evidence is X times higher if the suspect wrote this than if a random person did." The key court-admissibility requirement: **LRs must be validated on a reference population**, not just theoretically derived. The ENFSI (European Network of Forensic Science Institutes) guideline requires that reported LRs be accompanied by a **Tippett plot** — a cumulative distribution of LR values on known-same and known-different pairs — to demonstrate LR discrimination quality.

Borrowed mechanism: **Tippett plot as calibration diagnostic** + **LR range validation against reference population**.

### DCD Upgrade Proposal

**DCD_score as a validated Likelihood Ratio with Tippett-plot diagnostics**

DCD_score is structurally a log-likelihood ratio: log P(image | physics model) - log P(image | generator model). Currently it is post-processed by isotonic regression into P(fake) without any structural validation that the score itself is LR-consistent.

**Upgrade 1: Tippett plot at calibration time**

After fitting the isotonic regression on the calibration set, automatically generate a Tippett plot:
- X axis: log10(DCD_score_normalized) as a proxy for log-LR
- Y axis: cumulative proportion of real-labeled and fake-labeled calibration images exceeding each threshold
- The two curves should cross near 0 with maximum separation — if they overlap heavily, the score is under-discriminating in the ambiguous band

This plot is a one-time calibration artifact that surfaces whether the LR values are well-calibrated, not just monotone. An LR of 10 on a DCD score should mean "the evidence is 10x more likely under FAKE than REAL" — isotonic regression ensures monotonicity but not this ratio-interpretation. The Tippett plot exposes whether the ratio-interpretation holds.

**Upgrade 2: LR-range test for out-of-distribution inputs**

Forensic LRs are flagged as "outside validated range" when evidence falls outside the reference population used during validation. DCD should implement the same gate: if physics_loss_raw or generator_loss_raw falls outside the 1st–99th percentile of the calibration distribution (i.e., outside the PRN's [0.5%, 99.5%] tail clip boundary), flag the output as `ood_warning: true` in the output schema. This prevents overconfident P(fake) on degraded inputs (Limitation 1 in the ADD: JPEG Q<40) that sit outside the validated LR range.

**Concrete addition to output schema:**
```json
"lr_validated": true,
"ood_warning": false,
"tippett_percentile": 0.93
```
`tippett_percentile` = where this image's DCD score falls in the Tippett CDF for its predicted class — a score at the 93rd percentile of FAKE images is more trustworthy than one at the 51st percentile.

---

## B2A8-3 — FRAME: ARCHAEOLOGY / PROVENANCE TESTING WITH PARTIAL EVIDENCE

### Source Mechanism
Archaeological provenance testing combines multiple isotope systems (strontium, oxygen, lead) because **each isotope constrains a different dimension of origin** — no single isotope is definitive. The combination creates a multi-dimensional "fingerprint space" where competing provenance hypotheses occupy non-overlapping regions. The critical methodological insight: when evidence is partial (weathered sample, small fragment), the archaeologist does **not** average the available isotopes — they instead ask "which hypothesis is still consistent with what I CAN measure?" This is a **constraint-propagation** approach, not a signal-averaging approach.

Second mechanism: **Stratigraphic consistency** — an artifact cannot belong to layer A if it contains materials only deposited in layer B. Physical impossibility tests act as hard eliminators before probabilistic scoring.

### DCD Upgrade Proposal

**Physics Consistency Hard-Reject Layer (Stratigraphic Gate)**

Currently the physics branch produces a continuous physics_loss that enters the DCD score continuously. The archaeological analogy proposes a prior layer: **physical impossibility detection** before the loss is computed.

Specific impossibilities that can be detected deterministically from the estimator outputs:
1. **Depth-shadow contradiction**: MiDaS says surface at depth d1 is in front of surface at d2, but DPT-Illumination says shadow falls from d2 onto d1 — geometrically impossible.
2. **Normal-lighting violation**: Omnidata normal vector for a region points away from the DPT-estimated light source, but the region is brighter than its surroundings — physically impossible.
3. **Depth discontinuity without occlusion edge**: MiDaS shows a large depth step where the RGB image shows no edge — characteristic of generated images that invent plausible-looking gradients without physical support.

Each of these is a **hard constraint** — real photographs cannot violate them (within estimator noise). Generated images violate them at detectable rates because generators optimize local texture coherence, not global physical constraint.

**Implementation:**
- Add a `PhysicsConsistencyChecker` module that runs on the estimator outputs before the reconstructor.
- Output: `n_violations` (integer count of detected impossibilities) + `violation_mask` (spatial map of violated pixels).
- `n_violations > 0` does NOT immediately force FAKE (estimator errors can create false violations), but it enters the aggregation as an additional high-weight feature alongside the 11 DCD scores.
- `violation_mask` provides spatial localization of inconsistency — a valuable secondary output for forensic use cases.

**Secondary benefit:** This partially recovers the photorealistic renderer blind spot (Limitation 2). Blender Cycles images are physically consistent by construction — they will have zero violations. This allows the pipeline to route Blender-origin images to the separate rendered-vs-real branch early, rather than producing a near-zero DCD score with no explanation.

---

## B2A8-4 — FRAME: BAYESIAN MODEL COMPARISON / BAYES FACTOR THEORY ★ MOST POWERFUL

### Source Mechanism
DCD_score is structurally a **Bayes factor**: B = P(image | physics model) / P(image | generator model). Bayesian model comparison theory has 70 years of rigorous analysis of Bayes factors. The most important result for DCD: **Bayes factors are sensitive to the prior over the model parameters**. A poorly-specified model prior causes Bayes factors to favor the more diffuse (less committed) model regardless of which model actually generated the data — this is the **Lindley-Bartlett paradox**.

The precise DCD manifestation: if the physics reconstructor is trained on too few images (low-density prior over physical reconstructions), it will produce high loss even on real images because it has never seen the specific lighting/normal configuration. If the GC VAE is trained on too many diverse generators (diffuse prior), it will produce low loss on ALMOST ANYTHING because it has learned a very broad generator space. The result: DCD_score biased toward FAKE for all inputs.

The Bayesian fix: **Bayes factor robustness requires both models to be equally well-specified** (same effective complexity, same coverage of their respective data manifolds). This is called **model parsimony matching**.

Second critical result: **Savage-Dickey density ratio** — for nested models, the Bayes factor at a point can be computed as the ratio of prior to posterior at the null parameter value. This gives a way to compute local Bayes factors efficiently without full marginal likelihood integration.

### DCD Upgrade Proposal

**Branch Complexity Matching + Bayes Factor Robustness Audit**

**Upgrade 1: Model parsimony matching**

The PC and GC are currently designed with different effective capacities:
- PC physics reconstructor: ~1.2M parameters (ADD baseline), ~3.8M with PBAD
- GC VAE: ~28M parameters

A 7:1 parameter ratio means the GC has far more capacity to fit its training distribution than the PC has to fit real photographs. Under Bayesian model comparison, the more capable model will tend to produce lower loss not because it is the true model but because it overfits its training manifold. This creates a systematic bias: images at the boundary of the GC training distribution (new generators) may still score low generator_loss because the GC has spare capacity.

**Fix**: Audit effective capacity using the **Bayesian Information Criterion analog**: for each branch, compute BIC = k*log(n) - 2*log(L) on the calibration set, where k = effective parameters (estimated by Fisher information trace, not raw count). If BIC_GC >> BIC_PC, reduce GC capacity (e.g., bottleneck the latent dim from 512 to 256) or increase PC capacity (deeper reconstructor). Target: BIC within 10% between branches.

**Upgrade 2: Local Bayes Factor Map (Savage-Dickey inspired)**

The current pipeline computes a single DCD score per image (or 11 scores with multi-scale). The Savage-Dickey density ratio shows that local Bayes factors can be computed at each spatial location without full marginalization.

Implementation: compute DCD_score not at image level but at **patch level** (e.g., 16x16 grid of 32x32 patches). Each patch gets a local physics_loss and local generator_loss. The local Bayes factor map:
- Exposes WHICH regions of the image are inconsistent (forensically valuable)
- Reveals manipulation localization (partial generation — a common real-world case where a real image has a generated face composited in)
- Allows the aggregation layer to weight patches by their local Bayes factor rather than geometric average

This directly addresses a known weakness: a composite image (real background + generated face) will have a near-zero global DCD score because the physics-consistent background regions cancel the physics-inconsistent face region. Local Bayes factors surface the face region as a high-score anomaly even when the global average is uninformative.

**Upgrade 3: Marginal likelihood estimation via importance sampling (inference-time)**

The full Bayes factor is B = integral P(image | physics_params) * P(physics_params) d(physics_params) / integral P(image | gen_params) * P(gen_params) d(gen_params). The current approach uses a point estimate (single forward pass). A better estimate: run 5-10 stochastic forward passes with dropout enabled in the GC encoder (MC dropout), compute the mean and variance of generator_loss. The variance is an estimate of the marginal likelihood uncertainty. High variance = model is uncertain about this image's generator structure = lower confidence in the FAKE verdict. This adds <10ms per image and provides a theoretically grounded confidence measure that is independent of the bootstrap CI (which is calibration-set-based, not model-uncertainty-based).

**Concrete output addition:**
```json
"branch_bic_ratio": 0.97,
"local_bf_map": [[...], ...],   // 16x16 grid, float32
"gc_epistemic_uncertainty": 0.041,
"top_anomaly_patches": [[row, col, bf_score], ...]
```

---

## MOST POWERFUL BISOCIATION

**B2A8-4 (Bayesian Model Comparison) is the strongest.**

The reason: it does not propose a new feature — it reveals that the core DCD score has a structural validity problem that no amount of calibration or multi-scale extension can fix. If the GC has 7x the effective capacity of the PC, the DCD score is systematically biased toward FAKE regardless of image origin, and the isotonic regression will silently absorb this bias into a miscalibrated P(fake) that appears correct on the calibration set but fails in deployment when the generator distribution shifts.

The BIC parity audit (Upgrade 1) is a one-time check that can be done before Phase 2 begins. If the ratio is wrong, fixing it is a GC architecture change (reduce latent dim from 512 to 256), not a new subsystem. The local Bayes factor map (Upgrade 2) is the highest-value new capability: it turns DCD from a per-image binary detector into a **spatial anomaly detector** capable of locating partial manipulation — a forensic use case with 10x the commercial value of whole-image detection. The MC dropout uncertainty (Upgrade 3) provides a second confidence channel orthogonal to the bootstrap CI, directly addressing Limitation 4 (calibration staleness) by measuring model uncertainty at inference time rather than relying on a fixed calibration artifact.

Runner-up: **B2A8-1 (Sequential Scale Gating)** — the pathognomonic sign / gate_entropy halt is immediately implementable with existing PBAD output, saves ~40ms on confident detections, and is structurally sound. This should be implemented alongside B2A8-4 Upgrade 1 in the same Phase 2 iteration.
