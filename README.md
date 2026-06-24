# Dual Compression Divergence (DCD)

**Detecting Synthetic Images via Physics-Generator Compressor Opposition**

Mohamed Alaya — ISIMG, Tunisia — [mohamed.alaya@isimg.tn](mailto:mohamed.alaya@isimg.tn)
ORCID: [0009-0002-1668-1923](https://orcid.org/0009-0002-1668-1923)

---

## What this is

DCD is a deepfake / AI-generated-image detector built on one structural claim:
a **real photograph** is efficiently explained by its *physical scene* (depth, normals,
illumination), while a **generated image** is efficiently explained by the *latent manifold
of its generator*. DCD places two opposing compressors in explicit competition and uses the
**signed difference of their reconstruction losses** as the detection signal:

```
DCD_score(x) = PRN_phy(C_phy(x)) − PRN_gen(C_gen(x))
predict FAKE if DCD_score > 0, else REAL
```

- **Physics Compressor (PC)** — reconstructs an image from frozen depth / normal / illumination
  estimators (MiDaS, Omnidata, DPT). Low loss on real images.
- **Generator Compressor (GC)** — a VAE trained on synthetic images only (zero real images).
  Low loss on generated images.
- **PRN (Percentile-Rank Normalization)** — a monotone transform guaranteeing U[0,1] marginals
  before subtraction, so AUC cannot decrease from the equalization step.

The paper documents 8 confirmed architectural upgrades (gate-entropy adversarial shield,
KL reinstatement, cross-map consistency, ISP sensor-noise channel, Mahalanobis OOD gate,
JPEG-quality routing, drift monitoring) and 8 disqualified candidates with reasons.

## Honest status

This is a **research preprint with proxy-only evaluation**. All numbers below come from a
controlled synthetic proxy, not standard benchmarks:

| Method | AUC | Acc | F1 | Latency |
|---|---|---|---|---|
| Neural DCD v2.0 | **0.278** (below chance) | 0.700 | 0.717 | 4751 ms (CPU) |
| CPU DCD (classical proxy) | 1.000 (sanity check) | 1.000 | 1.000 | 5.31 ms |
| CLIPDetector baseline | 0.651 | 0.480 | 0.649 | 184 ms |

The neural AUC of 0.278 is **below chance** and is reported transparently. We attribute it to a
calibration distribution mismatch (the proxy generator is out-of-distribution from the GC
training families), analyzed in §6.2. **The contribution of this work is the dual-compressor
architecture and its adversarial properties, not benchmark performance.** Standard-benchmark
evaluation (FaceForensics++, DFDC, GenImage) is the critical next step — see Limitations (§6.4).

## Repository layout

```
paper/
├── DCD_paper.pdf            ← the compiled paper (figures, tables, linked references)
├── paper_final.md           ← full manuscript source (Markdown)
├── generate_pdf.py          ← rebuilds the PDF (reportlab, embeds figures + tables)
├── figures/
│   ├── generate_figures.py  ← regenerates all 4 figures (matplotlib, 300 DPI)
│   └── *.png
├── tables/                  ← LaTeX result tables
├── src/
│   ├── algorithm.py         ← neural DCD reference implementation
│   ├── cpu_algorithm.py     ← training-free classical CPU proxy (94 lines, NumPy/SciPy)
│   ├── data_gen.py          ← controlled synthetic proxy generator
│   └── utils.py             ← metrics (AUC, bootstrap CI, Youden threshold)
├── bench/                   ← benchmark runners + results.json
├── ablation/                ← ablation runner
├── adversarial/             ← FGSM attack harness
└── stats/                   ← significance tests
phase1/  phase2/  phase3/    ← research provenance (algorithm design → upgrade → validation)
```

## Reproduce

```bash
pip install -r requirements.txt

# regenerate figures (300 DPI PNGs)
python paper/figures/generate_figures.py

# rebuild the PDF
python paper/generate_pdf.py

# run the CPU detector benchmark (no GPU, no training)
python paper/bench/run_cpu_benchmark.py
```

See [paper/REPRODUCE.md](paper/REPRODUCE.md) for full details.

## Citation

If you use this work, please cite it (see [CITATION.cff](CITATION.cff)). The archival version
is on Zenodo (DOI minted on release).

## License

- **Code**: MIT (see [LICENSE](LICENSE))
- **Paper / figures**: CC-BY-4.0
