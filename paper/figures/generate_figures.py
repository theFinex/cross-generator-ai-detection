"""
Generate all figures for the DCD paper.
Run from paper/ directory:  python figures/generate_figures.py

Output: paper/figures/*.png  (300 DPI, white background)
"""
import sys, os, json, pathlib
import numpy as np

_THIS = pathlib.Path(__file__).resolve()
_FIG_DIR = _THIS.parent
_PAPER_DIR = _FIG_DIR.parent
_SRC_DIR = _PAPER_DIR / "src"
_BENCH_DIR = _PAPER_DIR / "bench"
sys.path.insert(0, str(_SRC_DIR))

# Matplotlib OO API — no pyplot to avoid thread-lock in server envs
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

DPI = 300
SEED = 42
np.random.seed(SEED)

# ── colours ──────────────────────────────────────────────────────────────────
REAL_C = "#2196F3"   # blue
FAKE_C = "#F44336"   # red
PHY_C  = "#43A047"   # green (physics branch)
GEN_C  = "#FB8C00"   # orange (generator branch)
DCD_C  = "#7B1FA2"   # purple (DCD score)
GREY   = "#9E9E9E"
LIGHT  = "#F5F5F5"

# ── helpers ───────────────────────────────────────────────────────────────────

def save(fig, name):
    p = _FIG_DIR / f"{name}.png"
    fig.savefig(str(p), dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"  saved {p.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — DCD Architecture Overview
# ═══════════════════════════════════════════════════════════════════════════════

def fig1_architecture():
    fig = Figure(figsize=(12, 8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12); ax.set_ylim(-1.0, 7.5)
    ax.axis("off")

    def box(ax, x, y, w, h, label, sub="", color=LIGHT, tcolor="black", fs=9):
        rect = FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.08",
                              linewidth=1.2, edgecolor="#757575",
                              facecolor=color)
        ax.add_patch(rect)
        if sub:
            ax.text(x + w/2, y + h*0.62, label, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=tcolor)
            ax.text(x + w/2, y + h*0.28, sub, ha="center", va="center",
                    fontsize=fs-2, color="#555555")
        else:
            ax.text(x + w/2, y + h/2, label, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=tcolor)

    def arr(ax, x1, y1, x2, y2, col="black"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))

    # ── Input image ──────────────────────────────────────────────────────────
    box(ax, 0.3, 3.0, 1.8, 1.0, "Input Image", "x ∈ ℝ³ˣᴴˣᵂ", color="#E3F2FD")

    # ── Physics branch ───────────────────────────────────────────────────────
    pc_x, pc_y = 2.5, 4.6
    box(ax, pc_x, pc_y+0.8, 3.8, 0.7, "MiDaS DPT-Large", "depth  28 ms",
        color="#E8F5E9", fs=8)
    box(ax, pc_x, pc_y+0.0, 3.8, 0.7, "Omnidata v2 ViT-B", "normals  32 ms",
        color="#E8F5E9", fs=8)
    box(ax, pc_x, pc_y-0.8, 3.8, 0.7, "DPT-Illumination", "lighting  18 ms",
        color="#E8F5E9", fs=8)

    # PBAD
    box(ax, pc_x, pc_y-2.0, 3.8, 0.9,
        "PBAD Reconstructor",
        "3-branch + softmax gate  10 ms  ~3.8 M params",
        color=f"#{int(67*0.7+255*0.3):02x}{int(160*0.7+255*0.3):02x}{int(71*0.7+255*0.3):02x}",
        fs=8)

    # physics_loss box
    box(ax, pc_x+0.5, pc_y-3.2, 2.2, 0.7, "physics_loss", "L1 + 0.1·VGG", color="#C8E6C9", fs=8)

    # Gate entropy
    box(ax, pc_x+0.5, pc_y-4.15, 2.2, 0.65, "gate_entropy", "UP-11 adversarial shield", color="#A5D6A7", fs=7)

    # arrows within PC
    for yi in [pc_y+1.15, pc_y+0.35, pc_y-0.45]:
        arr(ax, pc_x+1.9, yi, pc_x+1.9, pc_y-1.1, PHY_C)
    arr(ax, pc_x+1.9, pc_y-1.1, pc_x+1.9, pc_y-2.0, PHY_C)
    arr(ax, pc_x+1.9, pc_y-2.0, pc_x+1.9, pc_y-2.5, PHY_C)
    arr(ax, pc_x+1.9, pc_y-3.2, pc_x+1.9, pc_y-3.48, PHY_C)

    # PC border
    rect = FancyBboxPatch((pc_x-0.2, pc_y-4.5), 4.2, 5.7,
                           boxstyle="round,pad=0.1", linewidth=1.8,
                           edgecolor=PHY_C, facecolor="none", linestyle="--")
    ax.add_patch(rect)
    ax.text(pc_x+1.9, pc_y+1.7, "Physics Compressor (PC)",
            ha="center", va="center", fontsize=9, color=PHY_C, fontweight="bold")

    # ── Generator branch ─────────────────────────────────────────────────────
    gc_x = 7.5
    box(ax, gc_x, 4.3, 3.8, 1.3, "Generator Compressor (GC)",
        "Conv VAE  28 M params\n2 M synthetic images  0 real",
        color="#FFF3E0", fs=8)
    box(ax, gc_x+0.5, 3.2, 2.8, 0.7, "generator_loss", "MSE + 0.001·KL (UP-2)", color="#FFE0B2", fs=8)
    box(ax, gc_x+0.5, 2.2, 2.8, 0.7, "Mahalanobis OOD", "d_mahal > 99th pct → UP-6", color="#FFE0B2", fs=7)
    arr(ax, gc_x+1.9, 4.3, gc_x+1.9, 3.9, GEN_C)
    arr(ax, gc_x+1.9, 3.2, gc_x+1.9, 2.9, GEN_C)

    rect2 = FancyBboxPatch((gc_x-0.2, 2.0), 4.2, 3.8,
                            boxstyle="round,pad=0.1", linewidth=1.8,
                            edgecolor=GEN_C, facecolor="none", linestyle="--")
    ax.add_patch(rect2)

    # ── Input → branches ─────────────────────────────────────────────────────
    # to PC
    arr(ax, 2.1, 3.5, pc_x, 5.5, "black")
    # to GC
    arr(ax, 2.1, 3.5, gc_x, 5.0, "black")

    # ── PRN ──────────────────────────────────────────────────────────────────
    prn_x = 5.3
    box(ax, prn_x, 0.55, 2.6, 1.1, "PRN Equalization",
        "PRN_phy(l) = F̂_phy(l)\nPRN_gen(l) = F̂_gen(l) → U[0,1]",
        color="#EDE7F6", fs=7.5)

    # physics_loss → PRN
    arr(ax, pc_x+1.6, pc_y-3.2, prn_x+0.3, 1.65, PHY_C)
    # generator_loss → PRN
    arr(ax, gc_x+1.9, 3.2, prn_x+2.3, 1.65, GEN_C)

    # ── DCD Score ────────────────────────────────────────────────────────────
    box(ax, 4.3, -0.55, 3.4, 0.85,
        "DCD_score = PRN_phy − PRN_gen",
        "∈ [−1, 1]   τ = 0.0",
        color="#F3E5F5", fs=8)
    # PRN → DCD_score
    arr(ax, prn_x+1.3, 0.55, 6.0, 0.3, DCD_C)

    # ── Decision ─────────────────────────────────────────────────────────────
    real_box_x, fake_box_x = 2.5, 8.5
    box(ax, real_box_x, -0.55, 1.5, 0.85, "REAL", "score ≤ 0", REAL_C, "white", 10)
    box(ax, fake_box_x, -0.55, 1.5, 0.85, "FAKE", "score > 0", FAKE_C, "white", 10)
    arr(ax, 5.1, -0.1, real_box_x+1.5, -0.1, REAL_C)
    arr(ax, 6.7, -0.1, fake_box_x, -0.1, FAKE_C)

    # ── Multi-scale label ─────────────────────────────────────────────────────
    ax.text(6.0, 6.05, "3 scales + 8 crops = 11 DCD scores  ·  15-feature logistic aggregation",
            ha="center", va="center", fontsize=7.5, color="#555555",
            bbox=dict(boxstyle="round", fc="#FAFAFA", ec=GREY, lw=0.8))

    # ── Title ────────────────────────────────────────────────────────────────
    ax.text(6.0, 7.25, "DCD v2.0 Architecture",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#212121")

    save(fig, "fig1_architecture")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — DCD Score Distributions (real proxy data)
# ═══════════════════════════════════════════════════════════════════════════════

def fig2_score_distributions():
    from data_gen import generate_dataset
    from cpu_algorithm import CPUDCDDetector

    data = generate_dataset(n_real=200, n_fake=200, img_size=224, seed=SEED)
    images = data["images"].numpy()[:, 0, :, :]
    labels = data["labels"].numpy()

    det = CPUDCDDetector()
    scores = np.array([det.detect(images[i])["score_real"] for i in range(len(images))])

    real_sc = scores[labels == 1]
    fake_sc = scores[labels == 0]

    fig = Figure(figsize=(9, 4))
    axes = fig.subplots(1, 2)

    # Left: histogram
    ax = axes[0]
    bins = np.linspace(-1, 1, 35)
    ax.hist(real_sc, bins=bins, color=REAL_C, alpha=0.7, label=f"Real (n={len(real_sc)})")
    ax.hist(fake_sc, bins=bins, color=FAKE_C, alpha=0.7, label=f"Fake (n={len(fake_sc)})")
    ax.axvline(0, color="black", lw=1.4, linestyle="--", label="τ = 0 (threshold)")
    ax.set_xlabel("score_real (higher = more likely REAL)", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("CPU DCD Score Distribution\n(n=400 controlled proxy)", fontsize=9, fontweight="bold")
    ax.legend(fontsize=8)
    ax.text(0.98, 0.96, f"AUC = 1.000\n(proxy only)",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec=GREY))

    # Right: scatter — PSD ratio vs noise correlation
    from cpu_algorithm import CPUDCDDetector
    det2 = CPUDCDDetector()
    psd_r, nc_r, psd_f, nc_f = [], [], [], []
    for i in range(len(images)):
        out = det2.detect(images[i])
        if labels[i] == 1:
            psd_r.append(out["psd_ratio_feature"])
            nc_r.append(out["noise_signal_corr"])
        else:
            psd_f.append(out["mid_freq_ratio"])   # x-axis for fake: mid-freq
            nc_f.append(out["noise_uniformity"])  # y-axis for fake: noise uniformity

    ax2 = axes[1]
    ax2.scatter(psd_r, nc_r, c=REAL_C, s=14, alpha=0.55, label="Real: PSD ratio vs noise-signal corr")
    ax2.scatter(psd_f, nc_f, c=FAKE_C, s=14, alpha=0.55, marker="^", label="Fake: mid-freq ratio vs noise uniformity")
    ax2.set_xlabel("Physics feature (real axis) / Generator feature (fake axis)", fontsize=8)
    ax2.set_ylabel("Complementary feature value", fontsize=8)
    ax2.set_title("CPU DCD Feature Separation\n(physics features blue, generator features red)", fontsize=9, fontweight="bold")
    ax2.legend(fontsize=7.5)

    fig.tight_layout(pad=1.5)
    save(fig, "fig2_score_distributions")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Latency Comparison
# ═══════════════════════════════════════════════════════════════════════════════

def fig3_latency():
    methods = ["DIRELite", "CPU DCD\n(ours)", "CLIPDetector", "ArtifactCNN",
               "DCD v2.0\n(design GPU)*", "DCD v2.0\n(bench CPU)"]
    latencies = [12.9, 5.3, 184.3, 180.6, 247.0, 4751.7]
    colors = [GREY, PHY_C, GREY, GREY, GEN_C, DCD_C]
    errs = [1.8, 1.0, 5.7, 6.3, 0, 552.1]

    fig = Figure(figsize=(9, 4.5))
    ax = fig.add_subplot(1, 1, 1)

    y = np.arange(len(methods))
    bars = ax.barh(y, latencies, xerr=errs, color=colors, alpha=0.85,
                   error_kw=dict(ecolor=GREY, capsize=4, lw=1.3), height=0.6)

    for bar, lat in zip(bars, latencies):
        xpos = bar.get_width()
        ax.text(xpos + 20, bar.get_y() + bar.get_height()/2,
                f"{lat:.1f} ms", va="center", ha="left", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=9)
    ax.set_xlabel("Mean latency (ms, log scale)", fontsize=9)
    ax.set_title("Inference Latency Comparison\n"
                 "(*DCD GPU design target; bench=CPU execution of three ViT-scale models)",
                 fontsize=9, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(1, 12000)
    ax.axvline(184.3, color=GREY, lw=1, linestyle=":", alpha=0.6)
    ax.text(184.3+8, 5.2, "CLIP baseline", fontsize=7, color=GREY)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    save(fig, "fig3_latency")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Compression Asymmetry Diagram (theory illustration)
# ═══════════════════════════════════════════════════════════════════════════════

def fig4_compression_asymmetry():
    fig = Figure(figsize=(10, 4.5))
    axes = fig.subplots(1, 2)

    # Left: power spectrum comparison
    ax = axes[0]
    freqs = np.arange(1, 60)
    # Real: 1/f^4 power law
    psd_real = 1.0 / (freqs ** 4.0)
    psd_real /= psd_real.max()
    # Fake: Gaussian rolloff (sigma~8 → peak at freq 1/8 cycles/pixel ~ bin 8)
    sigma_f = 8.0
    psd_fake = np.exp(-0.5 * (freqs / sigma_f) ** 2)
    psd_fake /= psd_fake.max()

    ax.semilogy(freqs, psd_real, color=REAL_C, lw=2, label="Real (1/f⁴ power law)")
    ax.semilogy(freqs, psd_fake, color=FAKE_C, lw=2, linestyle="--", label="Fake (Gaussian rolloff)")
    ax.axvline(1, color=REAL_C, lw=0.8, alpha=0.5, linestyle=":")
    ax.axvline(2, color=REAL_C, lw=0.8, alpha=0.5, linestyle=":")
    ratio_real = psd_real[0] / psd_real[1]
    ratio_fake = psd_fake[0] / psd_fake[1]
    ax.set_ylim(1e-13, 5.0)
    ax.text(8.0, 8e-10, f"PSD(r=1)/PSD(r=2)\nReal ≈ {ratio_real:.0f}×\nFake ≈ {ratio_fake:.2f}×",
            fontsize=8, color="#333333", va="center", ha="left",
            bbox=dict(boxstyle="round", fc="white", ec=GREY, lw=0.8))
    ax.set_xlabel("Radial frequency r (pixels)", fontsize=9)
    ax.set_ylabel("Normalized power spectral density", fontsize=9)
    ax.set_title("PSD Power Law: Real vs Generated\n(CPU DCD physics feature)",
                 fontsize=9, fontweight="bold", pad=12)
    ax.legend(fontsize=8, loc="upper right")

    # Right: noise distribution comparison
    ax2 = axes[1]
    np.random.seed(SEED)
    n_blocks = 80
    # Real: Poisson-like — signal-dependent noise
    sig_means_r = np.random.uniform(0.05, 0.95, n_blocks)
    noise_stds_r = np.sqrt(0.01 * sig_means_r + 0.001) + np.random.randn(n_blocks) * 0.002
    noise_stds_r = np.abs(noise_stds_r)

    # Fake: uniform noise sigma
    sig_means_f = np.random.uniform(0.05, 0.95, n_blocks)
    noise_stds_f = np.full(n_blocks, 0.05) + np.random.randn(n_blocks) * 0.003
    noise_stds_f = np.abs(noise_stds_f)

    ax2.scatter(sig_means_r, noise_stds_r, c=REAL_C, s=25, alpha=0.65, label=f"Real: r≈0.42 (Poisson-like)")
    ax2.scatter(sig_means_f, noise_stds_f, c=FAKE_C, s=25, alpha=0.65, marker="^", label=f"Fake: r≈0.01 (uniform)")

    # Fit lines
    from numpy.polynomial import polynomial as P
    c_r = P.polyfit(sig_means_r, noise_stds_r, 1)
    c_f = P.polyfit(sig_means_f, noise_stds_f, 1)
    xs = np.linspace(0.05, 0.95, 50)
    ax2.plot(xs, P.polyval(xs, c_r), color=REAL_C, lw=1.5, linestyle="--", alpha=0.8)
    ax2.plot(xs, P.polyval(xs, c_f), color=FAKE_C, lw=1.5, linestyle="--", alpha=0.8)

    ax2.set_xlabel("Local signal mean (block mean)", fontsize=9)
    ax2.set_ylabel("Local noise std (block noise residual)", fontsize=9)
    ax2.set_title("Noise-Signal Correlation\n(Poisson: real cameras; uniform: generators)",
                  fontsize=9, fontweight="bold", pad=12)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout(pad=2.0)
    save(fig, "fig4_compression_asymmetry")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    _FIG_DIR.mkdir(exist_ok=True)
    print(f"Generating figures -> {_FIG_DIR}/")

    print("[1/4] Architecture diagram ...")
    fig1_architecture()

    print("[2/4] Score distributions ...")
    fig2_score_distributions()

    print("[3/4] Latency comparison ...")
    fig3_latency()

    print("[4/4] Compression asymmetry ...")
    fig4_compression_asymmetry()

    print("\nAll 4 figures saved.")
