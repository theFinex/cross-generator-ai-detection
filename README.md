# Cross-Generator AI-Image Detection — A Rigorous Real-Data Study

Mohamed Alaya — ISIMG, Tunisia — [mohamed.alaya@isimg.tn](mailto:mohamed.alaya@isimg.tn)
ORCID: [0009-0002-1668-1923](https://orcid.org/0009-0002-1668-1923)

**Paper:** [paper/paper_crossgen.md](paper/paper_crossgen.md) · **PDF:** [paper/DCD_crossgen_paper.pdf](paper/DCD_crossgen_paper.pdf)

---

## What this is (and an honest history)

This repository began as "Dual Compression Divergence (DCD)", a proposed novel deepfake
detector. On **real data with corrected evaluation, that idea did not hold up** — so the work
was rebuilt into what the evidence actually supports: a rigorous empirical study of
**cross-generator generalization** in AI-generated-image detection.

The honest result, measured on a 14-generator benchmark (Stable Diffusion 1.3/1.4/2/XL, SD3,
FLUX.1-dev/schnell, DALL·E 2/3, Midjourney v5, Imagen 3, GLIDE, Firefly) under a leak-free
leave-generators-out protocol:

Single shared leave-generators-out split (seed 42), AUC via sklearn, 95% CI from 1000 bootstrap resamples:

| Detector | In-distribution AUC | Mean unseen [95% CI] | Worst generator |
|---|---|---|---|
| DCD-4 hand-crafted physics | 0.552 | 0.497 [0.43, 0.57] | **0.258** (SD2, below chance) |
| 2-D spectrum | 0.795 | 0.523 [0.46, 0.59] (chance) | 0.462 |
| ResNet18 (trained CNN) | 0.949 | 0.790 [0.74, 0.83] | 0.503 (SD2, chance) |
| One-class CLIP (real-manifold) | — | 0.702 [0.63, 0.78] | **0.611** (no collapse) |
| Frozen-CLIP probe (Ojha 2023) | 0.995 | **0.917 [0.89, 0.94]** | 0.717 |

**Findings:** (1) in-distribution accuracy does *not* predict cross-generator accuracy — a
spectral detector at 0.795 in-distribution is at chance (0.523, CI includes 0.5) on unseen
generators; (2) cross-generator failure can be *below chance* — a hand-crafted physics detector
scores 0.258 (CI under 0.5) on Stable Diffusion 2, confident fingerprint inversion; (3) only
frozen foundation features generalize (0.917); (4) a one-class real-manifold model cannot
sign-invert and so guarantees a floor (worst 0.611). We also document an AUC-orientation bug
that returns 1−AUC and silently inverts results.

**Additional experiments:** (a) **leave-one-out** over all 14 generators (train on 13) recovers
the CNN to 0.876 and the CLIP probe to 0.960 while hand-crafted detectors stay ≤0.64 — diversity
of training generators is the lever; (b) the CNN's 3-seen result is high-variance (**0.749 ± 0.018**
over 5 seeds); (c) a **cross-architecture** probe (diffusion-trained, tested on the ProGAN GAN)
shows every detector does *better* on the older GAN than on unseen diffusion (one-class 0.966,
content-domain caveat); (d) a 6th family, a **VAE-reconstruction** detector, is at chance on modern
generators (0.504); (e) **a method improvement** — feature-space extensions (DINOv2 ensemble,
generator-direction removal, one-class fusion, reconstruction fusion) all fail, but **5-crop
test-time aggregation significantly improves the frozen-CLIP probe** (0.914→**0.949** three-seen,
0.961→**0.972** LOO; paired bootstrap CI [0.028, 0.042] excludes 0), with the largest gains on
the hardest generators (DALL·E 2, SD2, SDXL); (f) **real-source sensitivity** — the CLIP probe's
false-positive rate jumps from 5% to **49%** on a second real source. Scripts: `bench/loo_eval.py`, `bench/crossarch_eval.py`,
`bench/novel_method.py`, `bench/novel_v2.py`, `bench/recon_baseline.py`, `bench/second_real.py`,
`bench/eval_with_ci.py`.

We do **not** claim a new state-of-the-art detector. This is the measurement any such claim
must survive. See [paper/REAL_DATA_FINDINGS.md](paper/REAL_DATA_FINDINGS.md) for the full audit
trail, including what was wrong with the original DCD paper.

## Reproduce

```bash
pip install -r requirements.txt
python data/build_synthbuster.py 4000            # 14-generator benchmark -> ~/Downloads/dcd_data/synthbuster
python bench/crossgen_gap.py 8 3                  # ResNet18 cross-generator collapse
python bench/realclip_knn.py                      # one-class CLIP (caches CLIP features)
python bench/clip_hybrid.py                       # frozen-CLIP probe + one-class
python bench/crossgen_baselines.py               # DCD physics + 2D spectrum, same protocol
python figures/generate_figures_crossgen.py      # figures
python generate_pdf_crossgen.py                  # build the PDF
```

Result JSONs land in `paper/bench/`. GPU recommended for the CNN/CLIP steps (RTX 5060 used).

## Layout

```
paper/
├── paper_crossgen.md            ← the honest cross-generator paper (current)
├── DCD_crossgen_paper.pdf       ← compiled PDF
├── REAL_DATA_FINDINGS.md        ← audit trail: bugs found, what failed, what holds
├── bench/                       ← all experiments + result JSONs
├── figures/                     ← figure generators + PNGs
├── src/                         ← DCD features, data gen, corrected metrics (utils.py)
└── data/                        ← dataset builders (synthbuster, JamieWithofs)
paper_final.md, generate_pdf.py  ← ORIGINAL DCD paper (superseded; kept for history)
phase1/ phase2/ phase3/          ← original algorithm-design provenance
```

## License

Code: MIT ([LICENSE](LICENSE)). Paper text and figures: CC-BY-4.0.
