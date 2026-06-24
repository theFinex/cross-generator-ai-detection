# Oracle Batch 2 — Agent 6: Contradiction Engineer
# ID Prefix: B2A6 | Date: 2026-06-24 | Method: TRIZ

---

## Source Material

- Handoff: phase1_handoff.md (Core theory LOCKED, PRN + PBAD promoted, 4 known weaknesses)
- ADD: phase1/algorithm_design.md (6-phase pipeline, full architecture)

---

## C1 — Physics Estimator Accuracy vs. Latency

**Contradiction:**
"Physics compressor must produce accurate, self-consistent depth/normal/lighting estimates to surface physical inconsistencies in generated images" vs. "Physics compressor must complete inference in <100ms total on a mid-range GPU."

**Classification:** Technical (improving-parameter = estimation accuracy; worsening-parameter = processing speed)

**TRIZ Principles Applied:**

1. **Principle 10 — Prior Action**: Precompute shared ViT backbone features once, then branch to MiDaS + Omnidata heads in parallel, eliminating the redundant forward pass. (ADD Section 12, item 1 — flagged but not designed.)
2. **Principle 35 — Parameter Change**: Run MiDaS at half resolution (256×256) for the crop passes where fine depth detail is less critical; reserve 512×512 only for the full-resolution S0 pass. Resolution is a parameter; the accuracy/speed tradeoff is not fixed across scales.
3. **Principle 1 — Segmentation**: Decompose the PC pipeline into a fast "coarse gate" path (depth only, ~30ms) and a full "fine" path (depth + normals + lighting, ~90ms). Route images that score clearly REAL or FAKE on the coarse gate to early exit; run full pipeline only on ambiguous cases.

**Derived Upgrade (B2A6-1): Coarse-Gate Early Exit on PC**

Design a two-stage physics pass:
- Stage A: MiDaS depth only → compute depth-only reconstruction loss (~32ms total). If norm_depth_loss > 0.85 → early FAKE verdict with high confidence; if < 0.15 → early REAL verdict. Both gates set by calibration-set percentiles.
- Stage B: Full MiDaS + Omnidata + DPT → run only when Stage A score falls in [0.15, 0.85].

Expected coverage: ~35-45% of production images exit at Stage A (high-confidence easy cases). For those images, latency drops from 90ms to 32ms.

- Target ADD phase: Phase 2 (PC Backbone Fusion, Section 12 item 1 — extend the design)
- Expected delta: -25ms mean latency on production mix; <1% AUC loss on easy cases; full AUC preserved on ambiguous cases

---

## C2 — Generator Compressor Breadth vs. Training Purity

**Contradiction:**
"Generator compressor must cover all current generator families to achieve broad cross-generator detection" vs. "Generator compressor must never be trained on real images — contamination collapses the physics/generator separation."

**Classification:** Physical (the same training corpus cannot simultaneously maximize generator diversity and maintain zero-real-image purity without a filtering guarantee)

**TRIZ Principles Applied:**

1. **Principle 24 — Intermediary**: Introduce an automated purity watchdog: a pretrained real-image classifier (e.g., a frozen CLIP ViT) that screens every image added to the GC training corpus and rejects any image with P(real) > 0.01 before it enters the training loop. The watchdog is an intermediary that decouples "corpus expansion" from "purity enforcement."
2. **Principle 10 — Prior Action**: Build a canonical "generator manifest" before training — a structured registry of generator families, version tags, and provenance metadata. Any corpus expansion requires a manifest entry with a verified-synthetic source tag. Prior curation prevents post-hoc contamination.
3. **Principle 3 — Local Quality**: Allow the GC encoder to develop family-specific feature channels (via grouped convolutions or lightweight mixture heads) rather than forcing all 11 generator families through identical filters. Local specialization per family increases breadth without increasing the risk of real-image leakage, since each head sees only its verified family's data.

**Derived Upgrade (B2A6-2): Purity Watchdog + Family-Gated Corpus Expansion**

Implement a three-layer corpus gate:
1. Source provenance check: only images with a machine-verified generator tag (from the manifest) enter the candidate pool.
2. CLIP purity screen: reject any candidate image where CLIP's real-image logit > 0.01.
3. Per-family quota enforcement: each generator family contributes at most 20% of total corpus to prevent any single family from overwhelming the shared latent space.

On the architecture side, add 11 lightweight "family residual" adapters (16-dim LoRA rank-4 each, ~50K params total) that activate based on a soft routing signal from the encoder bottleneck. This gives each family a private adjustment without expanding the base encoder.

- Target ADD phase: Phase 3 training data pipeline + GC architecture (Section 3.2, 3.3)
- Expected delta: +2-4% cross-generator AUC on unseen generator families; zero purity-breach risk; adapter overhead <1ms

---

## C3 — JPEG Robustness vs. Physics Estimator Integrity

**Contradiction:**
"DCD must be robust to JPEG compression artifacts (common in social-media forensics pipelines)" vs. "Physics estimators (MiDaS, Omnidata, DPT-Illumination) produce noisy, inconsistent outputs on JPEG Q<40, inflating physics_loss for real images and compressing DCD scores toward zero."

**Classification:** Physical (the same pixel degradation that forensic systems must tolerate is structurally harmful to the physics branch's signal — these cannot both be optimal simultaneously given the estimators' training distribution)

**TRIZ Principles Applied:**

1. **Principle 13 — The Other Way Round**: Instead of trying to make the physics estimators ignore JPEG artifacts, use JPEG artifact presence as a detection-conditioning signal. Estimate JPEG quality (fast DCT-coefficient analysis, <2ms) and adjust the calibration lookup: use a JPEG-conditioned PRN CDF (separate CDFs per quality bucket: Q<40, Q40-70, Q70-100). The problem inverts — artifact level becomes a calibration index, not a noise source.
2. **Principle 35 — Parameter Change**: Pre-apply a learned JPEG restoration filter (DNCNN or DRUNet, lightweight, ~5ms) to the image before physics estimation on detected low-quality inputs (Q<60). The physics estimators receive a denoised image; the DCD comparison still uses the original image for reconstruction loss. This parameter (input to estimators) is changed while the loss reference remains stable.
3. **Principle 28 — Mechanics Substitution**: For Q<40 inputs, substitute the physics_loss signal entirely with a frequency-domain consistency score: extract DCT residual inconsistencies between the image and a JPEG-decoded clean reference. Generated images have characteristic DCT block boundary artifacts that differ from authentic compression noise. This replaces a degraded continuous signal with a reliable alternative mechanism.

**Derived Upgrade (B2A6-3): Quality-Conditioned Dual-Path Physics Branch**

Implement a quality routing gate at the preprocessing stage:
- Estimate JPEG quality Q using DCT coefficient histogram analysis (<2ms).
- Q >= 60: run standard physics pipeline (MiDaS + Omnidata + DPT, no change).
- Q in [40, 60): apply lightweight DNCNN restoration before physics estimation; use Q-conditioned PRN CDF bucket 2.
- Q < 40: bypass Omnidata + DPT (too noisy to be informative); run MiDaS depth only + DCT-domain consistency score as the physics_loss substitute; use Q-conditioned PRN CDF bucket 3.

Three separate PRN CDFs (one per quality bucket) are fitted at calibration time from JPEG-re-compressed versions of the calibration set. No new training required for the physics estimators.

- Target ADD phase: Phase 1 preprocessing + Phase 3 normalization (Section 2, Section 4.1)
- Expected delta: AUC on JPEG Q<40 inputs: estimated +8-15% (from near-random to meaningful detection); <3ms overhead on quality estimation; no regression on Q>=60 inputs

---

## C4 — Score Discrimination at Threshold vs. Continuity of the Score

**Contradiction:**
"DCD score must discriminate reliably near the decision boundary (threshold region) where false positives and false negatives are generated" vs. "DCD score is a continuous real number; the threshold is an arbitrary calibration constant that has no structural anchor in the score's geometry."

**Classification:** Technical (improving-parameter = classification accuracy near threshold; worsening-parameter = the score is structurally unaware of where the decision boundary falls)

**TRIZ Principles Applied:**

1. **Principle 11 — Beforehand Cushioning**: Introduce a "boundary buffer zone" during calibration: instead of a single threshold, define a three-region output — REAL (score < T_low), UNCERTAIN (T_low <= score <= T_high), FAKE (score > T_high). T_low and T_high are set by the calibration-set ROC curve at target FPR=0.05 and FNR=0.05 respectively. The boundary region receives an explicit "LOW CONFIDENCE" flag rather than a forced binary verdict. This cushions the threshold's brittleness.
2. **Principle 32 — Color Changes (Optical Property Change)**: Make the score geometry "aware" of the boundary by training the logistic aggregation weights (Phase 4, Section 5.4) with a boundary-emphasized loss: upweight calibration samples within 0.1 units of the threshold (class-balanced reweighting). The aggregation layer is pushed to maximize separation specifically in the region where it matters most.
3. **Principle 25 — Self-Service**: Have the DCD system self-report score stability — compute score variance across the 11 multi-scale passes (std of the 11 raw DCD scores). High variance near the threshold = low-confidence prediction. Expose `score_std` in the output schema as a first-class field. Users (and downstream systems) can filter on `score_std > 0.15` to flag unreliable verdicts without any new model.

**Derived Upgrade (B2A6-4): Three-Region Output with Boundary-Weighted Aggregation**

Two changes:
1. Output schema update: add `verdict_confidence` field with values HIGH / MODERATE / LOW based on (a) distance from threshold and (b) `score_std` across the 11 passes. Thresholds: HIGH = |DCD_raw| > 0.2 AND score_std < 0.10; LOW = |DCD_raw| < 0.05 OR score_std > 0.20; MODERATE = otherwise.
2. Aggregation retraining: refit the 11-weight logistic aggregator (Section 5.4) with sample weights that give 3× importance to calibration samples in the |DCD_raw| < 0.15 band. No architecture change — same 12-parameter logistic model, just reweighted calibration fitting.

- Target ADD phase: Phase 4 aggregation + Phase 5 calibration (Sections 5.4, 6.4)
- Expected delta: False positive rate at threshold: estimated -20-30% relative reduction; output schema adds actionable uncertainty signal; zero latency cost (score_std computed from already-computed 11 scores)

---

## C5 — Rapid Adaptation to New Generators vs. Catastrophic Forgetting

**Contradiction:**
"Generator compressor must adapt quickly to new generator families (LoRA rank-8 fine-tune on 1000 labeled images) to maintain detection coverage" vs. "Fine-tuning risks catastrophic forgetting of previously learned generator families — reducing detection AUC on the original calibration set."

**Classification:** Technical (improving-parameter = adaptation speed to novel generators; worsening-parameter = retention of existing detection capability)

**TRIZ Principles Applied:**

1. **Principle 3 — Local Quality**: Constrain adaptation to be strictly additive and non-destructive. LoRA adapters (current design) address this partially, but the gating of multiple stacked adapters is not designed. Implement a mixture-of-experts (MoE) gate: a tiny learned router (2-layer MLP, 64 hidden units) that takes the GC encoder bottleneck features and outputs a soft weight vector over active LoRA adapters. Each adapter is fully isolated; the base GC is never updated after initial training. New generator = new LoRA slot, never a base weight update.
2. **Principle 40 — Composite Structures**: Maintain a frozen "anchor" evaluation set — 500 images per known generator family (from the original training mix), stored as fixed test partitions. Before accepting any new adapter, run a per-family AUC check across ALL known families, not just overall calibration AUC. The 3% global AUC guard (Section 7.4) can mask a large regression on one family hidden by gains on others. Per-family anchoring is a composite acceptance gate.
3. **Principle 18 — Mechanical Vibration (Periodic Action)**: Schedule a periodic "consolidation epoch" — every N new adapters accepted (e.g., N=3), run a brief distillation pass: the current ensemble (base + all accepted LoRA adapters) serves as a teacher to update a lightweight student GC. The student is evaluated on the full anchor set; if it matches the ensemble within 1% per-family AUC, it replaces the base GC for subsequent fine-tuning. This periodically resets the adapter stack complexity without forgetting.

**Derived Upgrade (B2A6-5): Per-Family Anchor Gate + MoE LoRA Router**

Three implementation changes:
1. Anchor store: at training time, freeze a 500-image per-family evaluation partition from the original GC training corpus. Store as a fixed evaluation artifact alongside the model checkpoint.
2. Acceptance gate upgrade: replace the single global 3% AUC check with per-family AUC checks. Reject adapter if ANY family shows >5% AUC regression. This is a stricter but more targeted guard.
3. MoE router: replace the current sequential LoRA stacking with a 2-layer MLP router (input = 512-dim encoder bottleneck, output = softmax over K active adapters). Router is trained jointly with each new adapter on the trigger batch. Base GC weights permanently frozen. Router overhead: <1ms.

- Target ADD phase: Phase 6 Online Adaptation (Section 7)
- Expected delta: Per-family AUC regression on known families: reduced from up to 3% global (potentially masking 8-10% single-family loss) to <5% per-family guaranteed. Adapter stack remains interpretable. Consolidation distillation every 3 adapters caps long-term complexity accumulation.

---

## Highest-Impact Contradiction Resolution

**B2A6-3 (JPEG Quality-Conditioned Dual-Path Physics Branch) is the highest-impact upgrade.**

Rationale:

The handoff explicitly lists JPEG Q<40 degradation as Known Weakness 1 — and this is not an edge case. Social media platforms (Twitter/X, WhatsApp, Facebook) transcode all uploaded images to Q40-85 range. A detector that collapses to near-random performance on the dominant real-world distribution of compressed images is a deployment-blocking flaw, not a minor accuracy gap.

The other four contradictions address real problems but operate in narrower regimes:
- B2A6-1 (latency) saves ~25ms on easy cases — useful but not blocking.
- B2A6-2 (corpus purity) prevents a risk that has not yet materialized.
- B2A6-4 (threshold boundary) refines an already-functional calibration.
- B2A6-5 (forgetting) protects against drift that occurs only after multiple adaptation cycles.

B2A6-3 directly addresses a failure mode that activates on every compressed input today, before any adaptation or deployment complexity. The TRIZ resolution (quality-conditioned routing + Q-bucketed PRN CDFs) requires no new model training, adds <3ms overhead, and is implementable in the Phase 1 preprocessing + normalization layers without architectural changes. The expected +8-15% AUC recovery on Q<40 inputs represents the difference between a usable and unusable detector on the most common forensic input class.

**Implementation priority order: B2A6-3 → B2A6-4 → B2A6-1 → B2A6-5 → B2A6-2**
