"""
Figures for the cross-generator paper, from bench/results_ci.json (shared split + CIs).
  fig_cg1: in-distribution vs mean-unseen AUC per method, with 95% CI error bars
  fig_cg2: per-generator unseen AUC for ResNet18 / CLIP-probe / one-class (+ chance line)
Output: figures/fig_cg1_collapse.png, figures/fig_cg2_pergen.png  (300 DPI)
"""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

_FIG = pathlib.Path(__file__).resolve().parent
M = json.load(open(_FIG.parent / "bench" / "results_ci.json"))["methods"]
GREEN = "#2E7D32"; FAKE = "#F44336"; PURPLE = "#7B1FA2"; GREY = "#9E9E9E"

# ---- Figure 1: in-dist vs mean-unseen (with CI) ----
order = ["DCD-4 physics", "2-D spectrum", "ResNet18", "Frozen-CLIP probe"]
labels = ["DCD-4\nphysics", "2-D\nspectrum", "ResNet18\n(CNN)", "Frozen-CLIP\nprobe"]
in_d = [M[k]["in_distribution"] for k in order]
un = [M[k]["mean_unseen"] for k in order]
err = [[M[k]["mean_unseen"]-M[k]["mean_unseen_ci"][0] for k in order],
       [M[k]["mean_unseen_ci"][1]-M[k]["mean_unseen"] for k in order]]

fig = Figure(figsize=(8, 4.3)); ax = fig.add_subplot(111)
x = np.arange(len(order)); w = 0.38
ax.bar(x - w/2, in_d, w, label="In-distribution", color="#90CAF9", edgecolor="#1565C0")
ax.bar(x + w/2, un, w, yerr=err, capsize=4, label="Unseen generators (95% CI)",
       color="#EF9A9A", edgecolor="#B71C1C", error_kw=dict(ecolor="#5A0000", lw=1.2))
ax.axhline(0.5, color=GREY, lw=1, ls="--"); ax.text(len(order)-0.5, 0.515, "chance", fontsize=8, color=GREY, ha="right")
for i, (a, b) in enumerate(zip(in_d, un)):
    ax.text(i - w/2, a + 0.012, f"{a:.2f}", ha="center", fontsize=8)
    ax.text(i + w/2, b + 0.05, f"{b:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("AUC", fontsize=10); ax.set_ylim(0, 1.08)
ax.set_title("In-distribution accuracy does not predict cross-generator accuracy", fontsize=10, fontweight="bold")
ax.legend(fontsize=8.5, loc="upper center", ncol=2)
fig.tight_layout(); fig.savefig(_FIG / "fig_cg1_collapse.png", dpi=300, facecolor="white")
print("saved fig_cg1_collapse.png")

# ---- Figure 2: per-generator unseen AUC ----
rn = M["ResNet18"]["per_generator"]; cl = M["Frozen-CLIP probe"]["per_generator"]; oc = M["One-class CLIP"]["per_generator"]
gens = sorted(cl, key=lambda g: cl[g][0])
xx = np.arange(len(gens))
fig2 = Figure(figsize=(9, 4.5)); ax2 = fig2.add_subplot(111)
ax2.plot(xx, [cl[g][0] for g in gens], "-o", color=GREEN, lw=2, label="Frozen-CLIP probe (0.92)")
ax2.plot(xx, [rn[g][0] for g in gens], "-^", color=FAKE, lw=2, label="ResNet18 CNN (0.79)")
ax2.plot(xx, [oc[g][0] for g in gens], "-s", color=PURPLE, lw=2, label="One-class CLIP (0.70)")
ax2.axhline(0.5, color="black", lw=1.2, ls="--"); ax2.text(0, 0.46, "chance", fontsize=8)
ax2.fill_between(xx, 0.2, 0.5, color=FAKE, alpha=0.06)
ax2.set_xticks(xx); ax2.set_xticklabels(gens, rotation=40, ha="right", fontsize=8)
ax2.set_ylabel("Unseen-generator AUC", fontsize=10); ax2.set_ylim(0.2, 1.03)
ax2.set_title("Per-generator generalization: only frozen features hold; one-class never collapses",
              fontsize=10, fontweight="bold")
ax2.legend(fontsize=8.5, loc="lower right"); ax2.grid(alpha=0.25)
fig2.tight_layout(); fig2.savefig(_FIG / "fig_cg2_pergen.png", dpi=300, facecolor="white")
print("saved fig_cg2_pergen.png")

# ---- Figure 3: training-generator diversity (3-seen vs LOO) ----
LOO = json.load(open(_FIG.parent / "bench" / "results_loo.json"))["methods"]
order3 = ["DCD-4 physics", "2-D spectrum", "ResNet18", "One-class CLIP", "Frozen-CLIP probe"]
lbl3 = ["DCD-4\nphysics", "2-D\nspectrum", "ResNet18", "One-class\nCLIP", "Frozen-CLIP\nprobe"]
three = [M[k]["mean_unseen"] for k in order3]
loo = [LOO[k]["mean"] for k in order3]
fig3 = Figure(figsize=(8, 4.2)); ax3 = fig3.add_subplot(111)
x = np.arange(len(order3)); w = 0.38
ax3.bar(x - w/2, three, w, label="3 seen generators (hard)", color="#FFCC80", edgecolor="#E65100")
ax3.bar(x + w/2, loo, w, label="13 seen / leave-one-out", color="#A5D6A7", edgecolor="#2E7D32")
ax3.axhline(0.5, color=GREY, lw=1, ls="--"); ax3.text(len(order3)-0.5, 0.515, "chance", fontsize=8, color=GREY, ha="right")
for i, (a, b) in enumerate(zip(three, loo)):
    ax3.text(i - w/2, a + 0.012, f"{a:.2f}", ha="center", fontsize=8)
    ax3.text(i + w/2, b + 0.012, f"{b:.2f}", ha="center", fontsize=8)
ax3.set_xticks(x); ax3.set_xticklabels(lbl3, fontsize=9); ax3.set_ylabel("Mean unseen AUC", fontsize=10); ax3.set_ylim(0, 1.05)
ax3.set_title("Cross-generator accuracy is governed by training-generator diversity", fontsize=10, fontweight="bold")
ax3.legend(fontsize=8.5, loc="upper left")
fig3.tight_layout(); fig3.savefig(_FIG / "fig_cg3_diversity.png", dpi=300, facecolor="white")
print("saved fig_cg3_diversity.png")
