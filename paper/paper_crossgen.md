# What Transfers and What Collapses: A Cross-Generator Study of AI-Generated Image Detection with Corrected Evaluation

**Mohamed Alaya** — ISIMG, Tunisia — mohamed.alaya@isimg.tn — ORCID 0009-0002-1668-1923

---

## Abstract

Detectors of AI-generated images report near-perfect accuracy, yet they are trained and tested on the same generators. We ask a sharper question: what happens on a generator the detector has never seen? We assemble a 14-generator benchmark from synthbuster-plus spanning modern systems — Stable Diffusion 1.3/1.4/2/XL, SD3, FLUX.1 (dev and schnell), DALL·E 2/3, Midjourney v5, Imagen 3, GLIDE, Adobe Firefly — and evaluate five detector families under a leak-free leave-generators-out protocol with corrected metrics. Three findings stand out. First, methods that look excellent in-distribution collapse out-of-distribution: a 2-D spectral classifier reaches AUC 0.918 in-distribution but 0.523 — chance — on unseen generators, and a fine-tuned ResNet18 drops from 0.932 to 0.715 with one generator (Stable Diffusion 2) falling to 0.316, below chance. Second, only frozen foundation-model features generalize: a linear probe on frozen CLIP features holds 0.917 mean AUC across unseen generators. Third, a one-class model of the real-image manifold cannot sign-invert by construction and so guarantees a floor — its worst generator is 0.611, where discriminative detectors go below chance. Along the way we document an evaluation pitfall: a commonly-written rank-sum AUC returns 1−AUC and silently inverts results. We release the benchmark, the corrected evaluation code, and all five baselines. We do not propose a new state-of-the-art detector; we provide the measurement that any such claim must survive.

---

## 1. Introduction

A deepfake detector is easy to build and easy to fool. Train a convolutional network on real photographs and images from a handful of generators, and it will separate them with near-perfect accuracy. Deploy it against next month's generator and accuracy falls to a coin flip. This pattern is well known [1, 8, 22], but it is usually demonstrated on older GANs. The generative landscape has changed: denoising diffusion [14] now underlies latent diffusion [15], SDXL [17], SD3 [16], FLUX, DALL·E 2 and 3 [18], Midjourney, and Imagen 3, which produce images whose artifacts differ from the StyleGAN-era fingerprints most detectors were studied on.

We run the experiment that matters for deployment. We hold out entire generators, train on the rest, and measure how far performance falls. The answer is sobering and specific.

A detector's in-distribution score says almost nothing about its cross-generator score. A 2-D spectral classifier reaches AUC 0.918 when trained and tested on the same generators and 0.523 — pure chance — on generators it did not see. The collapse is not gentle degradation; it is a different regime. Worse, a fine-tuned ResNet18 produces *below-chance* AUC (0.316) on Stable Diffusion 2: its learned fingerprint points the wrong way for that generator, so it confidently labels fakes as real.

We then ask what, if anything, generalizes. Consistent with Ojha et al. [3], frozen features from a vision-language model trained only on real-world image-text pairs transfer: a linear probe on frozen CLIP features holds 0.917 mean AUC on unseen generators. We add one structural observation. A detector that models only the distribution of real images — a one-class model — cannot sign-invert: an unseen fake either looks like a real image (and evades, regressing toward chance) or does not (and is caught), but it can never push the score *below* chance the way a discriminative fingerprint can. Empirically the one-class CLIP model never drops below 0.611 on any of the 14 generators, while the discriminative ResNet18 falls to 0.316.

Finally, we surface a methodological hazard that nearly corrupted this study. A widely-copied "AUC without sklearn" implementation sorts scores in descending order and applies an ascending-rank formula, returning 1−AUC. A perfect detector reads 0.0. Mixed with a sign convention, this silently inverts conclusions. We flag it because it is exactly the kind of error a cross-generator study — where below-chance results are real and expected — can mistake for a finding.

**Contributions.**
- We assemble and release a 14-generator cross-generator benchmark of *modern* systems (FLUX, SD3, Imagen 3, DALL·E 3, Midjourney, SDXL, …) with a leak-free leave-generators-out protocol.
- We show that in-distribution accuracy is not predictive of cross-generator accuracy: a 0.918 in-distribution spectral detector scores 0.523 out-of-distribution, and a trained CNN produces below-chance AUC on an unseen generator.
- We confirm that frozen foundation features are the only family among five that generalizes (0.917 mean), and we quantify it on modern generators.
- We give a structural argument and evidence that one-class real-manifold modeling guarantees a no-collapse floor, a property discriminative detectors lack.
- We document a concrete AUC-orientation bug and adopt a corrected, leakage-controlled protocol.

We explicitly do **not** claim a new best detector. The frozen-CLIP probe we use is from prior work; our role is to measure honestly across generators and to characterize failure.

## 2. Related Work

**Artifact and frequency detection.** Wang et al. [1] showed CNN-generated images are separable with enough augmentation. Frank et al. [10] and Durall et al. [12] tied detectability to up-sampling signatures in the frequency spectrum, and Chandrasegaran et al. [23] revisited these Fourier-spectrum discrepancies; the complementary noise-residual stream traces back to manipulation-detection work [13]. Gragnaniello et al. [8] already warned these cues degrade across generator families. Our 2-D spectral baseline is in this tradition and reproduces both its in-distribution strength and its cross-generator fragility on modern generators.

**Foundation-feature detection.** Ojha et al. [3] found that frozen CLIP [11] features, with a simple probe, generalize across generators far better than trained detectors. Cozzolino et al. [20] pushed CLIP-based detection further on out-of-distribution generators and laundered images, and self-supervised DINOv2 features [19] have been used similarly. Porcile et al. [24] showed that restricting to faces yields detectors that transfer across GAN and diffusion engines. Verdoliva [7] surveys this line. Our study uses the frozen-CLIP probe as the strong baseline and confirms its advantage holds on FLUX/SD3-era images.

**Reconstruction-based detection.** DIRE [4] scores images by diffusion reconstruction error. These methods are powerful but tie the detector to a specific inverting model, which is itself a cross-generator liability; we do not evaluate DIRE here and note it as future work.

**Benchmarks.** Early face-manipulation benchmarks such as FaceForensics++ [2] gave way to multi-generator image benchmarks; GenImage [5] and Synthbuster [9] established cross-generator evaluation at scale. We build on synthbuster-plus, which labels both real/fake and the generating model, enabling clean leave-generators-out splits, and we restrict to a balanced, modern-generator subset for controlled comparison.

**Generalization studies.** Corvi et al. [21] and others have documented the difficulty of detecting diffusion-model images. Our contribution is a controlled, five-family, leak-free comparison on recent generators with corrected metrics, plus the one-class floor argument.

## 3. Benchmark and Protocol

**Data.** We draw from synthbuster-plus, keeping real photographs (RAISE) and fakes from 14 generators: Stable Diffusion 1.3, 1.4, 2, XL; SD3-medium; FLUX.1-dev; FLUX.1-schnell; DALL·E 2; DALL·E 3; Midjourney v5; Imagen 3; GLIDE; Adobe Firefly. We sample 200 images per generator and 200 real images, center-crop to square and resize to 256×256, and store lossless PNG to avoid introducing new compression artifacts.

**Leave-generators-out protocol.** Real images are split 60/40 into a bank/train set and a held-out test set. We designate a small set of *seen* generators for training (FLUX.1-dev, FLUX.1-schnell, SD3-medium) and treat the remaining 10 as *unseen*. Discriminative detectors train on (train reals + seen-generator fakes) and are evaluated on (test reals + each unseen generator's fakes), reporting per-generator AUC. Test reals are disjoint from training reals; unseen generators never appear in training. We also report in-distribution AUC (test reals + held-out images of the seen generators).

**Corrected metrics.** We compute AUC with `sklearn.roc_auc_score`. We verified a from-scratch rank-sum implementation that had been in use returns 1−AUC (a perfect detector scores 0.0) because it ranks descending; we replaced it. We also caught a tie-induced artifact: a near-constant feature produced a spurious AUC of 0.955 under a non-tie-corrected rank-sum that was, correctly measured, 0.515. All reported numbers use tie-corrected, orientation-checked AUC.

## 4. Detectors Evaluated

We compare five families, all on the identical protocol and split.

1. **DCD-4 physics features.** Four hand-crafted classical features motivated by camera physics: a power-spectrum power-law ratio, a noise–signal (shot-noise) correlation, local noise uniformity, and a mid-frequency energy ratio; logistic classifier.
2. **2-D reduced spectrum.** The central 64×64 of the log-magnitude FFT, standardized; histogram gradient-boosting classifier. A modern stand-in for spectral-fingerprint detection.
3. **ResNet18 (trained CNN).** ImageNet-pretrained ResNet18, fine-tuned end-to-end on seen generators.
4. **Frozen-CLIP probe.** A logistic probe on frozen CLIP ViT-L/14 image embeddings (the Ojha-style baseline).
5. **One-class CLIP (real-manifold).** A Ledoit-Wolf-regularized [25] Mahalanobis model of the real-image distribution in frozen CLIP space, scoring images by off-manifold distance. It never sees a fake during fitting; every generator is unseen by construction. For a fair comparison we average it over the same 10 unseen generators as the discriminative detectors (its score over all 14 generators is statistically identical, 0.704).

## 5. Results

**The headline (Table 1).** In-distribution scores do not predict cross-generator scores. The 2-D spectral detector is the clearest case: 0.918 in-distribution, 0.523 on unseen generators — it has learned the seen generators' spectra and nothing transferable. The trained CNN degrades from 0.932 to 0.715 and produces below-chance AUC on Stable Diffusion 2 (0.316) and weak AUC on SDXL (0.610) and DALL·E 2 (0.689). Hand-crafted physics features fail even in-distribution (0.556) and sit at chance out-of-distribution (0.497).

Only frozen foundation features hold up: the CLIP probe reaches 0.917 mean unseen AUC, and its worst generator is 0.717. The one-class CLIP model is weaker on average (0.702) but never collapses — its worst generator is 0.611, and where the CNN inverts on SD2 (0.316) the one-class model scores 0.730.

**Table 1. Cross-generator detection on 14 modern generators (leave-generators-out; train on FLUX.1-dev/schnell + SD3-medium). AUC via sklearn.**

| Detector | In-distribution | Mean unseen | Worst generator | Below chance? |
|---|---|---|---|---|
| DCD-4 physics features | 0.556 | 0.497 | 0.258 | yes |
| 2-D reduced spectrum | 0.918 | 0.523 | 0.462 | no |
| ResNet18 (trained CNN) | 0.932 | 0.715 | 0.316 (SD2) | **yes** |
| One-class CLIP (real-manifold) | — | 0.702 | **0.611** | **no** |
| Frozen-CLIP probe [3] | 0.998 | **0.917** | 0.717 | no |

**Per-generator breakdown (Table 2).** The CLIP probe's difficulty concentrates on DALL·E 2 (0.717) and SD2 (0.769); it is near-perfect on DALL·E 3 (1.000), Imagen 3 (0.976), and Midjourney v5 (0.968). The CNN's failures are not the same generators — it collapses on SD2 and SDXL — confirming that which generator breaks a detector depends on the detector, and cannot be predicted from in-distribution behavior.

**Table 2. Per-generator unseen AUC (selected).**

| Generator | ResNet18 | CLIP probe | One-class CLIP |
|---|---|---|---|
| stable-diffusion-2 | 0.316 | 0.769 | 0.730 |
| stable-diffusion-xl | 0.610 | 0.945 | 0.755 |
| dalle2 | 0.689 | 0.717 | 0.644 |
| firefly | 0.715 | 0.927 | 0.611 |
| dalle3 | 0.917 | 1.000 | 0.863 |
| midjourney-v5 | 0.814 | 0.968 | 0.702 |

**Robustness probe.** On an in-distribution face benchmark (real vs. AI faces, 10k train / 3k test), the fine-tuned ResNet18 reaches 0.960 AUC and degrades gracefully under benign post-processing: JPEG q25 0.945, 0.5× resize 0.913, Gaussian blur 0.892. Robustness to common operations is therefore *not* the primary failure mode; cross-generator transfer is. Deliberate adversarial post-processing is a separate, known fragility [6] that we do not study here.

## 6. Analysis

**Why discriminative detectors collapse — and invert.** A trained detector learns the direction in feature space that separates *its* training fakes from real images. For an unseen generator whose artifacts lie along a different — sometimes opposite — direction, the score can land on the wrong side of the boundary. This is why SD2 yields 0.316 for the CNN rather than 0.5: it is not that the detector is uninformative, it is *confidently wrong*. Below-chance AUC is a signature of fingerprint inversion, not of noise.

**Why frozen features transfer.** CLIP features are optimized on hundreds of millions of real image–text pairs with no fake-detection objective. The geometry of "real photographs" they encode is generator-agnostic; distance from that geometry is a property of synthetic images regardless of which model produced them. Fine-tuning destroys this by carving the space around specific training fakes.

**The one-class floor.** A one-class model scores only "how unlike real is this?" It assigns no learned meaning to any particular fake fingerprint, so it cannot invert: the worst an unseen fake can do is resemble real images and regress the AUC toward 0.5. This is the structural reason the one-class CLIP model never drops below 0.611, while the discriminative CNN reaches 0.316. The price is lower mean AUC (0.702 vs. 0.917). A detector that must never be confidently wrong on an unseen generator — a reasonable deployment requirement — should retain a one-class component.

**The evaluation pitfall.** The rank-sum AUC bug and the tie artifact both produced plausible-looking numbers (a "below-chance" detector; a "0.955" feature) that were measurement errors. In a cross-generator setting, where genuine below-chance results occur, such bugs are uniquely dangerous because they are indistinguishable from findings without an orientation check. We recommend always validating an AUC implementation on a perfect-separation case.

## 7. Limitations

This study is deliberately diagnostic, not a new detector, and its scope is bounded. (L1) The real images come from a single source (RAISE); a one-class real model is sensitive to the real-image distribution, and a broader real set would change absolute one-class numbers. (L2) The generators are diffusion-dominated; we include no modern GANs, so "cross-generator" here is largely cross-*diffusion*. (L3) We sample 200 images per generator; absolute numbers would tighten with more data, though the qualitative gaps are large. (L4) We train on three seen generators; richer seen sets (leave-one-out over all 14) would raise discriminative numbers and are the natural next experiment. (L5) We do not evaluate reconstruction-based detectors (DIRE) or test-time adaptation. (L6) We propose no method that beats the frozen-CLIP baseline; closing the remaining gap (DALL·E 2 at 0.717) is open.

## 8. Conclusion

In-distribution accuracy is the wrong number to report for an AI-image detector. On a 14-generator benchmark of modern systems, a spectral detector that scores 0.918 in-distribution scores 0.523 on unseen generators, and a trained CNN produces below-chance AUC on a generator it did not see. Among five families, only frozen foundation features generalize (0.917), and only a one-class real-manifold model is structurally immune to confident inversion (worst-case 0.611 vs. the CNN's 0.316). We release the benchmark, the corrected evaluation, and the baselines so that future claims of generalization are measured against unseen generators, with orientation-checked metrics, rather than against the generators a detector was trained on.

## References

[1] S.-Y. Wang, O. Wang, R. Zhang, A. Owens, A. A. Efros. "CNN-generated images are surprisingly easy to spot... for now." CVPR 2020.

[2] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, M. Nießner. "FaceForensics++: Learning to detect manipulated facial images." ICCV 2019.

[3] U. Ojha, Y. Li, Y. J. Lee. "Towards universal fake image detectors that generalize across generative models." CVPR 2023.

[4] Z. Wang, J. Bao, W. Zhou, W. Wang, H. Hu, H. Chen, H. Li. "DIRE for diffusion-generated image detection." ICCV 2023. arXiv:2303.09295.

[5] M. Zhu, H. Chen, Q. Yan, et al. "GenImage: A million-scale benchmark for detecting AI-generated image." NeurIPS Datasets and Benchmarks 2023. arXiv:2306.08571.

[6] N. Carlini, H. Farid. "Evading deepfake-image detectors with white- and black-box attacks." CVPRW 2020. arXiv:2004.00622.

[7] L. Verdoliva. "Media forensics and DeepFakes: an overview." IEEE Journal of Selected Topics in Signal Processing 14(5), 2020.

[8] D. Gragnaniello, D. Cozzolino, F. Marra, G. Poggi, L. Verdoliva. "Are GAN generated images easy to detect? A critical analysis of the state-of-the-art." ICME 2021.

[9] Q. Bammey. "Synthbuster: Towards detection of diffusion model generated images." IEEE Open Journal of Signal Processing, 2024.

[10] J. Frank, T. Eisenhofer, L. Schönherr, A. Fischer, D. Kolossa, T. Holz. "Leveraging frequency analysis for deep fake image recognition." ICML 2020. arXiv:2003.08685.

[11] A. Radford, J. W. Kim, C. Hallacy, et al. "Learning transferable visual models from natural language supervision." ICML 2021. arXiv:2103.00020.

[12] R. Durall, M. Keuper, J. Keuper. "Watch your up-convolution: CNN based generative deep neural networks are failing to reproduce spectral distributions." CVPR 2020.

[13] P. Zhou, X. Han, V. I. Morariu, L. S. Davis. "Learning rich features for image manipulation detection." CVPR 2018.

[14] J. Ho, A. Jain, P. Abbeel. "Denoising diffusion probabilistic models." NeurIPS 2020. arXiv:2006.11239.

[15] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. "High-resolution image synthesis with latent diffusion models." CVPR 2022.

[16] P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, et al. "Scaling rectified flow transformers for high-resolution image synthesis." ICML 2024 (Stable Diffusion 3). arXiv:2403.03206.

[17] D. Podell, Z. English, K. Lacey, A. Blattmann, et al. "SDXL: Improving latent diffusion models for high-resolution image synthesis." ICLR 2024. arXiv:2307.01952.

[18] A. Ramesh, P. Dhariwal, A. Nichol, C. Chu, M. Chen. "Hierarchical text-conditional image generation with CLIP latents." arXiv:2204.06125, 2022 (DALL·E 2).

[19] M. Oquab, T. Darcet, T. Moutakanni, et al. "DINOv2: Learning robust visual features without supervision." TMLR 2024. arXiv:2304.07193.

[20] D. Cozzolino, G. Poggi, R. Corvi, M. Nießner, L. Verdoliva. "Raising the bar of AI-generated image detection with CLIP." CVPRW 2024. arXiv:2312.00195.

[21] R. Corvi, D. Cozzolino, G. Zingarini, G. Poggi, K. Nagano, L. Verdoliva. "On the detection of synthetic images generated by diffusion models." ICASSP 2023. arXiv:2211.00680.

[22] Z. Yan, Y. Zhang, X. Yuan, S. Lyu, B. Wu. "DeepFakeBench: A comprehensive benchmark of deepfake detection." NeurIPS Datasets and Benchmarks 2023. arXiv:2307.01426.

[23] K. Chandrasegaran, N.-T. Tran, N.-M. Cheung. "A closer look at Fourier spectrum discrepancies for CNN-generated images detection." CVPR 2021. arXiv:2103.17195.

[24] G. J. A. Porcile, J. Gindi, S. Mundra, J. R. Verbus, H. Farid. "Finding AI-generated faces in the wild." CVPRW 2024. arXiv:2311.08577.

[25] O. Ledoit, M. Wolf. "A well-conditioned estimator for large-dimensional covariance matrices." Journal of Multivariate Analysis 88(2), 2004.
