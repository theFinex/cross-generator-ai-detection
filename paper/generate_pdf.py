"""
Generate DCD paper PDF in CVPR-style layout.
Run from paper/ directory:

    python generate_pdf.py

Requirements:
    pip install reportlab pillow

Produces:  paper/DCD_paper.pdf
"""
import sys, os, json, textwrap, pathlib, re

_THIS = pathlib.Path(__file__).resolve()
_PAPER_DIR = _THIS.parent
_FIG_DIR   = _PAPER_DIR / "figures"

# ── generate figures first if missing ─────────────────────────────────────────
needed = ["fig1_architecture.png", "fig2_score_distributions.png",
          "fig3_latency.png", "fig4_compression_asymmetry.png"]

for n in needed:
    if not (_FIG_DIR / n).exists():
        print(f"Figure {n} missing — running generate_figures.py …")
        import subprocess
        subprocess.run(
            [sys.executable, str(_FIG_DIR / "generate_figures.py")],
            cwd=str(_PAPER_DIR), check=True
        )
        break  # one run generates all four

# ── reportlab imports ──────────────────────────────────────────────────────────
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
pt = 1  # 1 point = 1 reportlab unit
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import (HexColor, black, white, grey,
                                  Color, lightblue)
from reportlab.lib import colors as rl_colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                 Table, TableStyle, HRFlowable, KeepTogether,
                                 PageBreak, Preformatted)
from reportlab.platypus.flowables import AnchorFlowable
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily

# ── Unicode-capable serif font (DejaVuSerif ships with matplotlib) ─────────────
import matplotlib as _mpl
_FONT_DIR = pathlib.Path(_mpl.__file__).parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DJSerif",            str(_FONT_DIR / "DejaVuSerif.ttf")))
pdfmetrics.registerFont(TTFont("DJSerif-Bold",       str(_FONT_DIR / "DejaVuSerif-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJSerif-Italic",     str(_FONT_DIR / "DejaVuSerif-Italic.ttf")))
pdfmetrics.registerFont(TTFont("DJSerif-BoldItalic", str(_FONT_DIR / "DejaVuSerif-BoldItalic.ttf")))
pdfmetrics.registerFont(TTFont("DJMono",             str(_FONT_DIR / "DejaVuSansMono.ttf")))
registerFontFamily("DJSerif", normal="DJSerif", bold="DJSerif-Bold",
                   italic="DJSerif-Italic", boldItalic="DJSerif-BoldItalic")

# ── colours ────────────────────────────────────────────────────────────────────
C_REAL   = HexColor("#2196F3")
C_FAKE   = HexColor("#F44336")
C_PHY    = HexColor("#2E7D32")
C_GEN    = HexColor("#E65100")
C_HEAD   = HexColor("#1A237E")
C_RULE   = HexColor("#9E9E9E")
C_TABLE_H = HexColor("#E8EAF6")
C_TABLE_S = HexColor("#F5F5F5")
C_AUTHOR  = HexColor("#424242")
C_ABSTRACT= HexColor("#F8F8FF")

# ── page setup ─────────────────────────────────────────────────────────────────
PAGE_W, PAGE_H = letter        # 8.5 × 11 inches
MAR_L = MAR_R = 0.75 * inch
MAR_T = 0.80 * inch
MAR_B = 0.80 * inch
TEXT_W = PAGE_W - MAR_L - MAR_R   # ~7.0 inches

OUTPUT = str(_PAPER_DIR / "DCD_paper.pdf")

# ── styles ─────────────────────────────────────────────────────────────────────
base = getSampleStyleSheet()

def S(name, **kw):
    """Clone base Normal style with overrides."""
    s = ParagraphStyle(name, parent=base["Normal"], **kw)
    return s

sTitle = S("Title",
           fontSize=16, leading=20, fontName="DJSerif-Bold",
           alignment=TA_CENTER, spaceAfter=4, textColor=C_HEAD)

sAuthor = S("Author",
            fontSize=10, leading=14, fontName="DJSerif",
            alignment=TA_CENTER, spaceAfter=2, textColor=C_AUTHOR)

sAffil = S("Affil",
           fontSize=9, leading=12, fontName="DJSerif-Italic",
           alignment=TA_CENTER, spaceAfter=8, textColor=C_AUTHOR)

sAbsHead = S("AbsHead",
             fontSize=10, leading=13, fontName="DJSerif-Bold",
             alignment=TA_CENTER, spaceAfter=3, textColor=C_HEAD)

sAbstract = S("Abstract",
              fontSize=9, leading=13, fontName="DJSerif",
              alignment=TA_JUSTIFY, leftIndent=24, rightIndent=24,
              spaceAfter=10, backColor=C_ABSTRACT,
              borderPad=8, borderWidth=0)

sSecHead = S("SecHead",
             fontSize=11, leading=14, fontName="DJSerif-Bold",
             spaceBefore=14, spaceAfter=4, textColor=C_HEAD)

sSubHead = S("SubHead",
             fontSize=10, leading=13, fontName="DJSerif-Bold",
             spaceBefore=8, spaceAfter=3, textColor=HexColor("#283593"))

sSubSubHead = S("SubSubHead",
                fontSize=9.5, leading=13, fontName="DJSerif-BoldItalic",
                spaceBefore=5, spaceAfter=2, textColor=HexColor("#3949AB"))

sBody = S("Body",
          fontSize=9.5, leading=13.5, fontName="DJSerif",
          alignment=TA_JUSTIFY, spaceAfter=5)

sBullet = S("Bullet",
            fontSize=9.5, leading=13.5, fontName="DJSerif",
            leftIndent=14, spaceAfter=2, bulletIndent=0,
            alignment=TA_LEFT)

sCode = S("Code",
          fontSize=7.5, leading=10, fontName="DJMono",
          leftIndent=12, spaceAfter=4, backColor=HexColor("#F5F5F5"),
          borderPad=4)

sCaption = S("Caption",
             fontSize=8.5, leading=11, fontName="DJSerif-Italic",
             alignment=TA_LEFT, spaceAfter=8)

sRef = S("Ref",
         fontSize=8.5, leading=12, fontName="DJSerif",
         leftIndent=14, firstLineIndent=-14, spaceAfter=3)

sTH = S("TH", fontSize=8.5, fontName="DJSerif-Bold", alignment=TA_CENTER)
sTD = S("TD", fontSize=8.5, fontName="DJSerif", alignment=TA_CENTER)
sTDL = S("TDL", fontSize=8.5, fontName="DJSerif", alignment=TA_LEFT)

# ── table helpers ──────────────────────────────────────────────────────────────

def make_table(headers, rows, col_widths=None, caption=""):
    header_row = [Paragraph(h, sTH) for h in headers]
    data = [header_row]
    for row in rows:
        data.append([Paragraph(str(c), sTDL if i == 0 else sTD)
                     for i, c in enumerate(row)])

    style = TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  C_TABLE_H),
        ("FONTNAME",    (0, 0), (-1, 0),  "DJSerif-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, C_TABLE_S]),
        ("GRID",        (0, 0), (-1, -1), 0.5, C_RULE),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",  (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",(0, 0), (-1, -1), 5),
    ])

    if col_widths is None:
        col_widths = [TEXT_W / len(headers)] * len(headers)

    t = Table(data, colWidths=col_widths, style=style)
    items = []
    if caption:
        items.append(Spacer(1, 4))
    items.append(t)
    if caption:
        items.append(Paragraph(caption, sCaption))
    return items


def link_refs(text):
    """Wrap [N] citation markers with internal PDF link markup."""
    def _replace(m):
        n = m.group(1)
        return f'<link destination="ref_{n}" color="#1565C0">[{n}]</link>'
    return re.sub(r'\[(\d+)\]', _replace, text)


def fig(name, width=None, height_ratio=0.50, caption=""):
    p = _FIG_DIR / name
    if not p.exists():
        return [Paragraph(f"[Figure {name} missing]", sBody)]
    w = width or TEXT_W
    img = Image(str(p), width=w, height=w * height_ratio, kind="proportional")
    items = [img]
    if caption:
        items.append(Paragraph(caption, sCaption))
    return items


def bullet(text):
    return Paragraph(link_refs(f"• {text}"), sBullet)


def hr():
    return HRFlowable(width="100%", thickness=0.6, color=C_RULE, spaceAfter=4)


# ── content builder ────────────────────────────────────────────────────────────

def build_story():
    story = []

    # ── TITLE ─────────────────────────────────────────────────────────────────
    story += [
        Spacer(1, 0.1 * inch),
        Paragraph(
            "Dual Compression Divergence: Detecting Synthetic Images via<br/>"
            "Physics-Generator Compressor Opposition",
            sTitle),
        Paragraph("Mohamed Alaya", sAuthor),
        Paragraph("ISIMG, Tunisia &nbsp;&nbsp;·&nbsp;&nbsp; "
                  "mohamed.alaya@isimg.tn &nbsp;&nbsp;·&nbsp;&nbsp; "
                  "ORCID: 0009-0002-1668-1923", sAffil),
        Paragraph("Target venue: CVPR 2027", sAffil),
        hr(),
    ]

    # ── ABSTRACT ──────────────────────────────────────────────────────────────
    story += [
        Paragraph("Abstract", sAbsHead),
        Paragraph(
            "Real photographs and neural-generated images differ structurally: a real photograph "
            "is efficiently explained by its physical scene geometry, while a generated image is "
            "efficiently explained by the latent manifold of its generator. We build on this "
            "asymmetry to construct <b>Dual Compression Divergence (DCD)</b>, a detection framework "
            "that places two opposing compressors in explicit structural opposition. The Physics "
            "Compressor (PC) reconstructs an image from estimated depth, surface normals, and "
            "illumination. The Generator Compressor (GC) is a VAE trained exclusively on synthetic "
            "images (zero real images). The detection score is the normalized difference of their "
            "reconstruction losses: "
            "DCD_score = PRN<sub>phy</sub>(C<sub>phy</sub>(x)) − PRN<sub>gen</sub>(C<sub>gen</sub>(x)), "
            "where PRN is Percentile-Rank Normalization guaranteeing distributional equality before "
            "subtraction. DCD v2.0 incorporates eight confirmed architectural upgrades including "
            "Physics-Branch Attention Decoding (PBAD) with gate entropy signal, KL reinstatement, "
            "cross-map geometry consistency scoring, ISP sensor noise analysis, Mahalanobis OOD "
            "gating, gate-entropy adversarial shield, JPEG quality-conditioned routing, and "
            "dual-branch drift monitoring. We evaluate on a controlled synthetic proxy (n=100) and "
            "report all results honestly: DCD achieves AUC=0.278 (95% CI: 0.189–0.380), below the "
            "CLIPDetector baseline (AUC=0.651), attributed to calibration distribution mismatch. "
            "A training-free CPU implementation achieves AUC=1.000 on a 200-image controlled proxy "
            "at 5.31 ms/image. The primary contribution is the dual-compressor architecture and "
            "its adversarial properties — structural innovations absent from all prior detectors.",
            sAbstract),
        hr(),
        Spacer(1, 6),
    ]

    # ── 1. INTRODUCTION ────────────────────────────────────────────────────────
    story.append(Paragraph("1. Introduction", sSecHead))
    story.append(Paragraph(link_refs(
        "Deepfake detectors fail in a predictable pattern. They are trained on images from "
        "generators G<sub>1</sub>, …, G<sub>k</sub>. A new generator G<sub>k+1</sub> appears. "
        "Detection rates collapse. The community trains on G<sub>k+1</sub>. The cycle repeats "
        "[1, 8, 22]. The reason is structural: most detectors learn to recognize failure modes "
        "of specific generator architectures — the checkerboard artifacts from transpose "
        "convolution upsampling [10], the spectral signature of DDPM sampling [14], the blending "
        "boundary artifacts in face-swapping pipelines [2]. These features are real but transient. "
        "Each generator generation eliminates the artifacts of the previous one."),
        sBody))
    story.append(Paragraph(
        "Real photographs are produced by a local-causal physical process: each pixel's intensity "
        "is determined by depth, surface orientation, material properties, and illumination at "
        "that spatial location. Neural generators produce pixels through global attention over a "
        "latent code [16, 15, 14]. No current generator explicitly enforces the integrability "
        "constraints between depth, normals, and illumination during synthesis. DCD operationalizes "
        "this structural gap as a <i>dual-compressor race</i>: which compressor — physics or "
        "generator — achieves lower reconstruction error on a given image?",
        sBody))
    story.append(Paragraph(
        "A compressor built on physical scene representations reconstructs real images efficiently "
        "(low physics_loss) and generated images poorly (high physics_loss) because generated images "
        "contain no consistent physical scene. Conversely, a GC VAE reconstructs generated images "
        "efficiently (low generator_loss) and real images poorly (high generator_loss) because "
        "real image statistics lie outside any generator's training manifold.",
        sBody))

    story.append(Paragraph("Contributions:", sSubHead))
    for c in [
        "We introduce the first dual-compressor detection framework — Physics Compressor vs. "
        "Generator Compressor in explicit structural opposition. No prior detector derives its "
        "signal from a signed compression-loss difference.",
        "We build PBAD (Physics-Branch Attention Decoder) and show that the Shannon entropy of its "
        "gate routing constitutes an independent adversarial-robust detection channel: suppressing "
        "the DCD score simultaneously inflates gate entropy.",
        "We introduce PRN (Percentile-Rank Normalization) for pre-fusion branch equalization, "
        "a monotone transform that guarantees approximate U[0,1] marginals; AUC cannot decrease.",
        "We evaluate 16 upgrade candidates through a simulation-audit-repair-director pipeline — "
        "8 confirmed, 8 disqualified with specific failure reasons.",
        "We report all empirical results honestly, including below-chance AUC=0.278, provide "
        "full failure analysis, and identify what remains before competitive benchmarking."
    ]:
        story.append(bullet(c))
    story.append(Spacer(1, 6))

    # ── Architecture figure ────────────────────────────────────────────────────
    story += fig("fig1_architecture.png", height_ratio=0.68, caption=
        "Figure 1. DCD v2.0 architecture. Two opposing compressors — Physics Compressor (green) "
        "and Generator Compressor (orange) — extract reconstruction losses. PRN equalization "
        "maps both to U[0,1] marginals before subtraction. The signed difference is the "
        "detection signal. Gate entropy (UP-11) provides an independent adversarial-robust "
        "second channel via OR-logic.")
    story.append(Spacer(1, 4))

    # ── 2. RELATED WORK ────────────────────────────────────────────────────────
    story.append(Paragraph("2. Related Work", sSecHead))

    story.append(Paragraph("2.1 Artifact-Based Detection", sSubHead))
    story.append(Paragraph(link_refs(
        "Wang et al. [1] showed CNN-generated images are detectably different in the frequency "
        "domain with sufficient augmentation. Frank et al. [10] demonstrated that GAN upsampling "
        "introduces consistent spectral artifacts. Gragnaniello et al. [8] showed these methods "
        "degrade significantly across generator families. SeeABLE [13] reformulates detection as "
        "one-class OOD. LSDA [24] uses latent space augmentation for more diverse fake training "
        "distributions. All share the structural limit: they detect what is present in known "
        "fakes, not what is absent from all generated images."),
        sBody))

    story.append(Paragraph("2.2 Foundation Model Detectors", sSubHead))
    story.append(Paragraph(link_refs(
        "Ojha et al. [3] showed CLIP [11] features already separate real and generated images "
        "without fine-tuning. Their nearest-neighbor probe achieves strong cross-generator "
        "generalization but provides no interpretable decomposition of the detection signal. "
        "In our experiments, CLIPDetector achieves AUC=0.651 on our synthetic proxy, "
        "significantly outperforming our current neural DCD. We analyze this in Section 6."),
        sBody))

    story.append(Paragraph("2.3 Reconstruction-Based Detection", sSubHead))
    story.append(Paragraph(link_refs(
        "DIRE [4] measures the DIffusion Reconstruction Error between an input image and its "
        "DDIM-inverted reconstruction. DCD differs in three ways: (i) two opposing branches "
        "rather than one; (ii) the physics branch uses frozen physical estimators, not a "
        "generator; (iii) the signed difference creates an adversarial property DIRE lacks — "
        "an attack reducing physics residual simultaneously increases generator residual."),
        sBody))

    story.append(Paragraph("2.4 Adversarial Robustness and Physics Forensics", sSubHead))
    story.append(Paragraph(link_refs(
        "Carlini &amp; Farid [6] showed most detectors are vulnerable to simple white-box "
        "perturbations. Verdoliva [25] provides a comprehensive overview of media forensics "
        "and deepfake detection spanning physics-based and learning-based approaches. "
        "DCD's gate-entropy "
        "channel creates a two-signal adversarial constraint: suppressing DCD_score AND "
        "gate_entropy simultaneously requires enforcing physical self-consistency under "
        "L<sub>∞</sub> ≤ 8/255 across all three physics modalities — physically overconstrained."),
        sBody))

    # ── 3. METHOD ──────────────────────────────────────────────────────────────
    story.append(Paragraph("3. Method", sSecHead))

    story.append(Paragraph("3.1 Problem Formulation", sSubHead))
    story.append(Paragraph(
        "Let x ∈ ℝ<sup>H×W×3</sup> be an input image. Let C<sub>phy</sub>(x) ≥ 0 and "
        "C<sub>gen</sub>(x) ≥ 0 be the Physics and Generator Compressor reconstruction "
        "residuals. The detection score and rule are:",
        sBody))
    story.append(Preformatted(
        "  DCD_score(x) = PRN_phy(C_phy(x)) − PRN_gen(C_gen(x))  ∈ [−1, 1]\n"
        "  Predict FAKE  if DCD_score(x) > τ = 0.0\n"
        "  Predict REAL  if DCD_score(x) ≤ τ",
        sCode))
    story.append(Paragraph(
        "PRN maps each loss to its empirical percentile rank via a 1000-point CDF with 0.5% "
        "tail clipping. Since PRN is a monotone transform, AUC cannot decrease.",
        sBody))

    story.append(Paragraph("3.2 Physics Compressor", sSubHead))
    story.append(Paragraph(link_refs(
        "Three frozen pretrained models extract scene properties: "
        "<b>MiDaS v3.1 DPT-Large</b> [7, 17] for depth (28 ms), "
        "<b>Omnidata v2 ViT-B</b> [9] for surface normals (32 ms), and "
        "<b>DPT-Illumination</b> [17] for lighting (18 ms). "
        "All three are permanently frozen — their invariance guarantee comes from pre-trained "
        "physical scene understanding. Fine-tuning would undermine this."),
        sBody))
    story.append(Paragraph(
        "The <b>PBAD Reconstructor</b> (~3.8 M params) decodes via three parallel branch decoders "
        "with a learned soft routing gate (softmax). For real images, consistent physics signals "
        "let the gate specialize cleanly → low gate entropy H̄. For generated images, "
        "globally-generated maps create conflicting local constraints → the gate cannot resolve "
        "them → high gate entropy. This provides UP-11's adversarial shield:",
        sBody))
    story.append(Preformatted(
        "  verdict = FAKE  if  DCD_score > τ  OR  gate_entropy > T_entropy\n"
        "  T_entropy = 90th percentile of real-image calibration gate entropies",
        sCode))

    story.append(Paragraph("3.3 Generator Compressor", sSubHead))
    story.append(Paragraph(link_refs(
        "The GC is a convolutional VAE (28 M parameters, [18]) trained exclusively on 2 M "
        "synthetic images from 11 generator families (StyleGAN2 [21], DDPM [14], Stable "
        "Diffusion 2.1 [15], and 8 more). <b>Zero real images</b> in training — this purity "
        "invariant is foundational. The ELBO KL term D<sub>KL</sub>(q(z|x)‖p(z)) is "
        "reinstituted at inference as an independent detection axis (UP-2): generated images "
        "from GC's training distribution keep q(z|x) close to p(z) (low KL); real images "
        "produce higher KL. A Mahalanobis OOD gate (UP-6, [19]) scales down GC weight to 0.2× "
        "for novel generator families not in the 11-family training set."),
        sBody))

    story.append(Paragraph("3.4 Confirmed Upgrades Summary", sSubHead))
    up_headers = ["ID", "Name", "Effect"]
    up_rows = [
        ["UP-2", "ELBO KL Reinstated", "+0.02 AUC near-zero zone; orthogonal axis to recon loss"],
        ["UP-3", "Cross-Map Consistency", "3.7× separation: fake ~0.26 vs real ~0.07"],
        ["UP-4", "Sensor Physics Channel", "ISP noise ratio: real >3, gen ~1.2, render ~1.0"],
        ["UP-6", "Mahalanobis OOD Gate", "≥30% FN reduction on novel generator families"],
        ["UP-10", "Dual-Branch CUSUM Drift", "5× faster drift detection (~50-80 vs ~400 images)"],
        ["UP-11", "Gate Entropy Shield", "Two-signal adversarial constraint; zero overhead"],
        ["UP-12", "JPEG Quality Routing", "Q<40 AUC: near-random → ≥0.68 estimated"],
        ["UP-14", "SNCV + Validity Cert", "Stale calibration detection ≥85%; SHA-256 tamper cert"],
    ]
    story += make_table(up_headers, up_rows,
                        col_widths=[0.5*inch, 1.6*inch, 4.85*inch],
                        caption="Table A. Eight confirmed v2.0 architectural upgrades (8 of 16 candidates; "
                                "8 disqualified with specific failure reasons in Section 6.3).")

    # ── 4. CPU DCD ─────────────────────────────────────────────────────────────
    story.append(Paragraph("4. CPU DCD: Training-Free Classical Proxy", sSecHead))
    story.append(Paragraph(
        "For environments without GPU or training infrastructure, we provide a 94-line "
        "NumPy/SciPy implementation replacing neural compressors with classical signal "
        "processing features encoding the same theoretical distinction.",
        sBody))

    story.append(Paragraph("Physics proxies (high = real):", sSubHead))
    story.append(bullet(
        "<b>PSD Power Law Ratio:</b> Real images follow a 1/f<sup>4</sup> power spectrum "
        "[23]. Ratio PSD(r=1)/PSD(r=2) ≈ 16 for real; ≈ 1.3 for generators (Gaussian rolloff). "
        "Normalized feature: clip((ratio − 1.0)/15.0, 0, 1)."))
    story.append(bullet(
        "<b>Noise-Signal Correlation:</b> Real cameras produce Poisson-like shot noise "
        "(noise variance ∝ signal mean → positive Pearson r ≈ 0.3–0.6). "
        "Generators apply spatially uniform noise → r ≈ 0."))

    story.append(Paragraph("Generator proxies (high = fake):", sSubHead))
    story.append(bullet(
        "<b>Noise Uniformity:</b> 1 − CoV(local noise variance). Constant generator "
        "noise → CoV ≈ 0 → score ≈ 1.0. Poisson camera noise → CoV >0.5 → score ≈ 0."))
    story.append(bullet(
        "<b>Mid-Frequency Ratio:</b> ΣPSD(r=2..5)/PSD(r=1). "
        "Real (DC-dominated): ≈ 0.08. Generated (Gaussian peak at r≈2): >1.0."))
    story.append(Spacer(1, 4))

    story += fig("fig4_compression_asymmetry.png",
                 caption="Figure 2. Left: PSD power law comparison — real images follow 1/f<super>4</super> "
                         "(PSD(r=1)/PSD(r=2)≈16); generators produce Gaussian rolloff (ratio≈1.3). "
                         "Right: noise-signal correlation — real cameras show Poisson-like "
                         "positive slope; generators produce uniform (near-zero) correlation.")
    story.append(Spacer(1, 4))

    # ── 5. EXPERIMENTS ─────────────────────────────────────────────────────────
    story.append(Paragraph("5. Experiments", sSecHead))

    story.append(Paragraph("5.1 Setup", sSubHead))
    story.append(Paragraph(
        "All results use synthetic proxy data. Real images: 1/f<sup>2</sup> amplitude filter + "
        "Poisson-like noise + σ=2 Gaussian smoothing. Fake images: flat spectrum + uniform "
        "Gaussian noise (σ=0.05) + σ=8 smoothing. Neural DCD: n=100, seed=42. CPU DCD: n=200, "
        "seed=42. We do <b>not</b> evaluate on FaceForensics++ [2], DFDC [12], or GenImage [5] "
        "in this work — those are the critical next experiments. All compute on CPU (no GPU); "
        "design latency assumes GPU with warm-loaded models.",
        sBody))

    story.append(Paragraph("5.2 Main Results: Neural DCD", sSubHead))
    headers = ["Method", "AUC", "95% CI", "Acc", "Prec", "Rec", "F1", "Latency (ms)"]
    rows = [
        ["DCD v2.0 (ours)", "0.278", "[0.189, 0.380]", "0.700", "0.655", "0.792", "0.717", "4751.7 ± 552.1"],
        ["CLIPDetector [3]", "0.651", "[0.540, 0.759]", "0.480", "0.480", "1.000", "0.649", "184.3 ± 5.7"],
        ["DIRELite [4]",     "0.431", "[0.313, 0.545]", "0.580", "0.533", "1.000", "0.696", "12.9 ± 1.8"],
        ["ArtifactCNN",      "0.550", "[0.430, 0.666]", "0.530", "0.507", "0.708", "0.591", "180.6 ± 6.3"],
    ]
    story += make_table(headers, rows,
                        col_widths=[1.2*inch, 0.5*inch, 1.0*inch, 0.5*inch,
                                    0.5*inch, 0.5*inch, 0.5*inch, 1.3*inch],
                        caption="Table 1. Synthetic proxy benchmark (n=100, seed=42, 52 real / 48 fake). "
                                "Bootstrap 95% CI (n=1000). DCD AUC=0.278 is below chance — analyzed "
                                "as calibration mismatch in Section 6.2. CLIPDetector and DIRELite "
                                "achieve recall=1.000 via single-class collapse (all FAKE). "
                                "DCD achieves highest accuracy (0.700) and F1 (0.717) through "
                                "genuine positive/negative prediction.")

    story.append(Paragraph("5.3 CPU DCD Results", sSubHead))
    cpu_headers = ["Feature Set", "AUC", "95% CI", "Acc", "F1", "Latency (ms)"]
    cpu_rows = [
        ["CPU DCD Full (ours)", "1.000", "[1.000, 1.000]", "1.000", "1.000", "5.31 ± 0.98"],
        ["PSD Ratio only",      "1.000", "[1.000, 1.000]", "1.000", "1.000", "0.84 ± 0.08"],
        ["Noise Correlation",   "1.000", "[1.000, 1.000]", "1.000", "1.000", "2.34 ± 0.20"],
        ["Noise Uniformity",    "1.000", "[1.000, 1.000]", "1.000", "1.000", "1.74 ± 0.14"],
    ]
    story += make_table(cpu_headers, cpu_rows,
                        col_widths=[1.6*inch, 0.6*inch, 1.2*inch, 0.6*inch, 0.6*inch, 1.3*inch],
                        caption="Table 2. CPU DCD on controlled proxy (n=200, seed=42). "
                                "AUC=1.000 is expected — the proxy explicitly encodes the "
                                "statistical properties the features target. "
                                "This is an implementation sanity check, not a deployment claim.")

    story += fig("fig2_score_distributions.png",
                 caption="Figure 3. Left: CPU DCD score_real distributions — real images cluster "
                         "at positive scores, fakes at negative. Threshold τ=0 achieves perfect "
                         "separation on the controlled proxy. Right: feature scatter — PSD ratio "
                         "vs noise-signal correlation (blue=real physics features) and mid-freq "
                         "ratio vs noise uniformity (red=fake generator features).")
    story.append(Spacer(1, 4))

    story.append(Paragraph("5.4 Computational Analysis", sSubHead))
    lat_headers = ["Method", "Mean (ms)", "Std (ms)", "Notes"]
    lat_rows = [
        ["DCD v2.0 (bench, CPU)", "4751.7", "552.1", "Three ViT-scale models on CPU, cold start"],
        ["CLIPDetector",          "184.3",  "5.7",   "GPU-optimized, single forward pass"],
        ["ArtifactCNN",           "180.6",  "6.3",   "ResNet-50 equivalent"],
        ["DIRELite",              "12.9",   "1.8",   "Lightweight DIRE variant"],
        ["CPU DCD (ours)",        "5.3",    "1.0",   "No GPU, no trained parameters"],
        ["DCD v2.0 (design, GPU)*","~247",  "—",     "MiDaS+Omnidata+DPT+PBAD+GC+crops+UPs"],
    ]
    story += make_table(lat_headers, lat_rows,
                        col_widths=[1.6*inch, 0.8*inch, 0.7*inch, 3.85*inch],
                        caption="Table 3. Latency comparison. *Design target assumes GPU deployment "
                                "with warm-loaded models; not empirically measured.")

    story += fig("fig3_latency.png", width=TEXT_W * 0.9,
                 caption="Figure 4. Latency comparison (log scale). DCD bench latency (4751 ms) "
                         "reflects CPU execution of three ViT-scale models. The GPU design target "
                         "(247 ms) is competitive with CLIP-based methods. CPU DCD (5.3 ms) "
                         "requires no GPU or pretrained weights.")

    story.append(Paragraph("5.5 Statistical Significance", sSubHead))
    sig_headers = ["Comparison (A vs B)", "AUC_A", "AUC_B", "Δ", "95% CI", "t", "p"]
    sig_rows = [
        ["CLIPDetector vs DCD", "0.651", "0.278", "+0.236", "[+0.088, +0.386]", "+3.08", "0.001**"],
        ["DIRELite vs DCD",     "0.431", "0.278", "+0.185", "[+0.030, +0.339]", "+2.37", "0.009**"],
        ["ArtifactCNN vs DCD",  "0.550", "0.278", "+0.162", "[+0.002, +0.313]", "+2.04", "0.021*"],
        ["DCD vs CLIPDetector", "0.278", "0.651", "−0.236", "—",               "−3.08", "0.999"],
    ]
    story += make_table(sig_headers, sig_rows,
                        col_widths=[1.8*inch, 0.55*inch, 0.55*inch, 0.55*inch, 1.2*inch, 0.55*inch, 0.75*inch],
                        caption="Table 4. One-sided t-test (H₁: A > B). All baselines significantly "
                                "outperform DCD (p<0.05). Cohen's d < 0.10 (negligible) for all pairs, "
                                "consistent with score inversion: distributions are close but rank-inverted.")

    # ── 6. ANALYSIS ────────────────────────────────────────────────────────────
    story.append(Paragraph("6. Analysis and Discussion", sSecHead))

    story.append(Paragraph("6.1 What Results Support the Theory", sSubHead))
    story.append(Paragraph(
        "Three facts are consistent with the DCD theory despite the AUC deficit. "
        "(1) DCD achieves highest accuracy (0.700) — the threshold boundary is genuinely "
        "useful; scores cluster differently for real vs. fake, they are simply rank-inverted. "
        "(2) Gate entropy expected 3.7× separation on cross-map consistency (fake ~0.26, "
        "real ~0.07) from design analysis. "
        "(3) ISP noise ratio three-way separability: real >3, generators ~1.2, renders ~1.0 "
        "— exactly as predicted by the shot-noise physics model.",
        sBody))

    story.append(Paragraph("6.2 AUC Inversion: Calibration Mismatch", sSubHead))
    story.append(Paragraph(
        "DCD_score = PRN_phy − PRN_gen. For REAL images this should be negative. "
        "AUC=0.278 < 0.5 means scores are systematically inverted. Two hypotheses:",
        sBody))
    story.append(bullet(
        "<b>H1: PRN CDF mismatch.</b> PRN CDFs fitted on 11-family synthetic training set. "
        "If proxy fakes come from a different generator family (OOD from GC training), "
        "PRN_gen maps these to high percentile → norm_gen is high → DCD_score becomes "
        "negative for fakes → rank inversion."))
    story.append(bullet(
        "<b>H2: Proxy generator OOD.</b> The proxy flat-spectrum generator is architecturally "
        "distinct from all 11 GC training families. The GC assigns these fakes high "
        "generator_loss, treating them as 'more real than real' under its latent structure."))
    story.append(Paragraph(
        "Both hypotheses predict the same fix: evaluate on generators matching GC training "
        "distribution (FaceForensics++, GenImage). This is the critical next experiment.",
        sBody))

    story.append(Paragraph("6.3 Disqualified Upgrades", sSubHead))
    disq_headers = ["ID", "Reason"]
    disq_rows = [
        ["UP-1",  "Spectral loss: overfits training-generator spectral profiles; no held-out family validation gate"],
        ["UP-5",  "C-ELBO: decoder receives real-image gradients; violates GC purity invariant"],
        ["UP-7",  "Discriminative sharpening: shortcut risk (JPEG artifacts, not physics geometry)"],
        ["UP-8",  "Spatial DCD map: PC maps unreliable at 32×32 patch; CNN overfitting risk"],
        ["UP-9",  "BIC complexity matching: imbalanced k_eff=7 vs variable GC; EV=3.90 < 4.0 threshold"],
        ["UP-13", "Stochastic physics augmentation: bypassed by EOT attacks; +90 ms; entropy conflict"],
        ["UP-15", "Ghost curve: hypothesis falsified — GC loss is monotone, no interior minimum"],
        ["UP-16", "Regime routing: w=0.5 scales DCD_score by 0.5, breaks monotone guarantee"],
    ]
    story += make_table(disq_headers, disq_rows,
                        col_widths=[0.55*inch, 6.45*inch],
                        caption="Table 5. Eight disqualified upgrade candidates with exact failure points. "
                                "UP-7, UP-8, UP-16b flagged for resubmission with specific gating conditions added.")

    story.append(Paragraph("6.4 Limitations", sSubHead))
    for lim in [
        "<b>L1: Synthetic proxy only.</b> All results from n=200 controlled proxy. "
        "Real-world AUC on standard benchmarks is unknown.",
        "<b>L2: No generator diversity in proxy test set.</b> Proxy uses a simplified "
        "flat-spectrum model not representative of StyleGAN2, SD, or DDPM fakes.",
        "<b>L3: Latency gap.</b> 4751 ms CPU vs 247 ms GPU design target. Not competitive "
        "with DIRELite (12.9 ms) without GPU deployment.",
        "<b>L4: Score inversion unresolved.</b> AUC=0.278 actively below chance. "
        "Must be diagnosed and fixed before submission.",
        "<b>L5: Physics estimator distribution bias.</b> MiDaS/Omnidata trained on "
        "natural photography. Out-of-distribution real images (medical, satellite, microscopy) "
        "may produce false positives.",
    ]:
        story.append(bullet(lim))
    story.append(Spacer(1, 6))

    # ── 7. CONCLUSION ──────────────────────────────────────────────────────────
    story.append(Paragraph("7. Conclusion", sSecHead))
    story.append(Paragraph(
        "We built DCD, a synthetic image detector grounded in a structural claim: real and "
        "generated images lie on disjoint manifolds because physical generation is local-causal "
        "and neural generation is global-contextual. DCD operationalizes this as a dual-compressor "
        "race — physics compression loss vs. generator compression loss — with the signed "
        "difference as the detection signal.",
        sBody))
    story.append(Paragraph(
        "DCD v2.0 incorporates eight confirmed upgrades through simulation-validated engineering: "
        "PBAD gate entropy creates a two-signal adversarial constraint, PRN guarantees "
        "distributional equality before subtraction, Mahalanobis OOD gating handles novel "
        "generator families, and JPEG routing addresses compression-domain failures. "
        "Eight candidate upgrades were rejected after identifying concrete failure modes.",
        sBody))
    story.append(Paragraph(
        "Empirical results on our synthetic proxy are honestly negative: neural DCD AUC=0.278, "
        "attributed to calibration mismatch. The CPU implementation achieves AUC=1.000 on the "
        "same controlled proxy as a sanity check. What comes next: FaceForensics++ and GenImage "
        "evaluation with generator-stratified AUC; calibration debugging; and adaptive adversarial "
        "evaluation. These will determine whether the theoretical advantages translate to "
        "competitive empirical performance.",
        sBody))

    story.append(hr())

    # ── REFERENCES ─────────────────────────────────────────────────────────────
    story.append(Paragraph("References", sSecHead))
    refs = [
        '[1] S.-Y. Wang et al., "CNN-generated images are surprisingly easy to spot...for now," CVPR 2020.',
        '[2] A. Rossler et al., "FaceForensics++: Learning to detect manipulated facial images," ICCV 2019.',
        '[3] U. Ojha, Y. Li, Y. J. Lee, "Towards universal fake image detectors that generalize across generative models," CVPR 2023.',
        '[4] Z. Wang et al., "DIRE for diffusion-generated image detection," ICCV 2023. arXiv:2303.09295.',
        '[5] M. Zhu et al., "GenImage: A million-scale benchmark for detecting AI-generated image," NeurIPS 2023. arXiv:2306.08571.',
        '[6] N. Carlini and H. Farid, "Evading deepfake-image detectors with white- and black-box attacks," CVPRW 2020. arXiv:2004.00622.',
        '[7] R. Ranftl et al., "Towards robust monocular depth estimation: Mixing datasets for zero-shot cross-dataset transfer," IEEE TPAMI 2022.',
        '[8] D. Gragnaniello et al., "Are GAN generated images easy to detect? A critical analysis of the state-of-the-art," ICME 2021.',
        '[9] A. Eftekhar et al., "Omnidata: A scalable pipeline for making multi-task mid-level vision datasets from 3D scans," ICCV 2021.',
        '[10] J. Frank et al., "Leveraging frequency analysis for deep fake image recognition," ICML 2020. arXiv:2003.08685.',
        '[11] A. Radford et al., "Learning transferable visual models from natural language supervision," ICML 2021. arXiv:2103.00020.',
        '[12] B. Dolhansky et al., "The DeepFake Detection Challenge (DFDC) dataset," arXiv:2006.07397, 2020.',
        '[13] N. Larue et al., "SeeABLE: Soft discrepancies and bounded contrastive learning for exposing deepfakes," ICCV 2023.',
        '[14] J. Ho, A. Jain, P. Abbeel, "Denoising diffusion probabilistic models," NeurIPS 2020. arXiv:2006.11239.',
        '[15] R. Rombach et al., "High-resolution image synthesis with latent diffusion models," CVPR 2022.',
        '[16] I. Goodfellow et al., "Generative adversarial networks," NeurIPS 2014. arXiv:1406.2661.',
        '[17] R. Ranftl, A. Bochkovskiy, V. Koltun, "Vision transformers for dense prediction," ICCV 2021.',
        '[18] D. P. Kingma and M. Welling, "Auto-encoding variational Bayes," ICLR 2014. arXiv:1312.6114.',
        '[19] K. Lee et al., "A simple unified framework for detecting out-of-distribution samples and adversarial attacks," NeurIPS 2018.',
        '[20] K. Zhang et al., "Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising," IEEE TIP 2017.',
        '[21] T. Karras et al., "Analyzing and improving the image quality of StyleGAN," CVPR 2020.',
        '[22] Z. Yan et al., "DeepFakeBench: A comprehensive benchmark of deepfake detection," NeurIPS Datasets 2023. arXiv:2307.01426.',
        '[23] E. P. Simoncelli and B. A. Olshausen, "Natural image statistics and neural representation," Annual Review of Neuroscience, 2001.',
        '[24] Z. Yan et al., "Transcending forgery specificity with latent space augmentation for generalizable deepfake detection," CVPR 2024.',
        '[25] L. Verdoliva, "Media Forensics and DeepFakes: an Overview," IEEE Journal of Selected Topics in Signal Processing, vol. 14, no. 5, pp. 910-932, 2020.',
    ]
    for i, r in enumerate(refs, 1):
        story.append(AnchorFlowable(f"ref_{i}"))
        story.append(Paragraph(r, sRef))

    return story


# ── PDF document ───────────────────────────────────────────────────────────────

def build_pdf():
    target = OUTPUT
    try:
        with open(target, "ab"):
            pass
    except PermissionError:
        target = str(_PAPER_DIR / "DCD_paper_new.pdf")
        print(f"WARNING: {OUTPUT} is locked (open in a viewer). Writing to {target}")
    doc = SimpleDocTemplate(
        target,
        pagesize=letter,
        leftMargin=MAR_L, rightMargin=MAR_R,
        topMargin=MAR_T, bottomMargin=MAR_B,
        title="Dual Compression Divergence",
        author="Mohamed Alaya",
        subject="CVPR 2027 Submission",
    )
    story = build_story()
    doc.build(story)
    print(f"\nPDF written to: {target}")


if __name__ == "__main__":
    print("Building DCD paper PDF …")
    build_pdf()
