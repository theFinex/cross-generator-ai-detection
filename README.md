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

| Detector | In-distribution AUC | Mean unseen AUC | Worst generator |
|---|---|---|---|
| DCD-4 hand-crafted physics | 0.556 | 0.497 | 0.258 |
| 2-D spectrum | **0.918** | **0.523** (chance) | 0.462 |
| ResNet18 (trained CNN) | 0.932 | 0.715 | **0.316** (below chance) |
| One-class CLIP (real-manifold) | — | 0.704 | **0.611** (no collapse) |
| Frozen-CLIP probe (Ojha 2023) | 0.998 | **0.917** | 0.717 |

**Findings:** (1) in-distribution accuracy does *not* predict cross-generator accuracy — a
spectral detector at 0.918 in-distribution scores 0.523 on unseen generators; (2) a trained
CNN goes *below chance* (0.316) on an unseen generator (confident fingerprint inversion);
(3) only frozen foundation features generalize (0.917); (4) a one-class real-manifold model
cannot sign-invert and so guarantees a floor (worst 0.611). We also document an AUC-orientation
bug that returns 1−AUC and silently inverts results.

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
