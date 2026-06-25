"""
Figures for the cross-generator paper, from the real result JSONs in bench/.
  fig_cg1: in-distribution vs mean-unseen AUC per method (the collapse)
  fig_cg2: per-generator unseen AUC for ResNet18 / CLIP-probe / one-class (+ chance line)
Output: figures/fig_cg1_collapse.png, figures/fig_cg2_pergen.png  (300 DPI)
"""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

_FIG = pathlib.Path(__file__).resolve().parent
_BENCH = _FIG.parent / "bench"

def J(name): return json.load(open(_BENCH / name))

base = J("results_crossgen_baselines.json")
gap = J("results_crossgen_gap.json")
hyb = J("results_hybrid.json")
oc = J("results_realclip.json")

REAL = "#2196F3"; FAKE = "#F44336"; GREEN = "#2E7D32"; ORANGE = "#FB8C00"; PURPLE = "#7B1FA2"; GREY = "#9E9E9E"

# ---- Figure 1: in-dist vs mean-unseen ----
methods = ["DCD-4\nphysics", "2-D\nspectrum", "ResNet18\n(CNN)", "Frozen-CLIP\nprobe"]
in_dist = [base["DCD-4 physics (logistic)"]["in_distribution_mean"],
           base["2D spectrum (HGB)"]["in_distribution_mean"],
           gap["in_distribution"]["auc"],
           float(np.mean(list(hyb["methods"]["DISC (Ojha-style)"]["in_distribution"].values())))]
unseen = [base["DCD-4 physics (logistic)"]["mean_unseen_auc"],
          base["2D spectrum (HGB)"]["mean_unseen_auc"],
          gap["mean_unseen_auc"],
          hyb["methods"]["DISC (Ojha-style)"]["mean_unseen_auc"]]

fig = Figure(figsize=(8, 4.2)); ax = fig.add_subplot(111)
x = np.arange(len(methods)); w = 0.38
ax.bar(x - w/2, in_dist, w, label="In-distribution", color="#90CAF9", edgecolor="#1565C0")
ax.bar(x + w/2, unseen, w, label="Unseen generators", color="#EF9A9A", edgecolor="#B71C1C")
ax.axhline(0.5, color=GREY, lw=1, ls="--"); ax.text(len(methods)-0.5, 0.51, "chance", fontsize=8, color=GREY, ha="right")
for i, (a, b) in enumerate(zip(in_dist, unseen)):
    ax.text(i - w/2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
    ax.text(i + w/2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=9)
ax.set_ylabel("AUC", fontsize=10); ax.set_ylim(0, 1.05)
ax.set_title("In-distribution accuracy does not predict cross-generator accuracy", fontsize=10, fontweight="bold")
ax.legend(fontsize=9, loc="upper center", ncol=2)
fig.tight_layout(); fig.savefig(_FIG / "fig_cg1_collapse.png", dpi=300, facecolor="white")
print("saved fig_cg1_collapse.png")

# ---- Figure 2: per-generator unseen AUC ----
unseen_gens = list(gap["cross_generator"].keys())
rn = [gap["cross_generator"][g]["auc"] for g in unseen_gens]
cl = [hyb["methods"]["DISC (Ojha-style)"]["per_generator"][g] for g in unseen_gens]
oc_pg = oc["results"]["mahalanobis"]["per_generator"]
oc_v = [oc_pg.get(g, np.nan) for g in unseen_gens]
order = np.argsort(rn)
gens_s = [unseen_gens[i] for i in order]
rn_s = [rn[i] for i in order]; cl_s = [cl[i] for i in order]; oc_s = [oc_v[i] for i in order]

fig2 = Figure(figsize=(9, 4.4)); ax2 = fig2.add_subplot(111)
xx = np.arange(len(gens_s))
ax2.plot(xx, cl_s, "-o", color=GREEN, lw=2, label="Frozen-CLIP probe (0.92 mean)")
ax2.plot(xx, oc_s, "-s", color=PURPLE, lw=2, label="One-class CLIP (0.70 mean)")
ax2.plot(xx, rn_s, "-^", color=FAKE, lw=2, label="ResNet18 CNN (0.72 mean)")
ax2.axhline(0.5, color="black", lw=1.2, ls="--"); ax2.text(0, 0.46, "chance", fontsize=8)
ax2.fill_between(xx, 0, 0.5, color=FAKE, alpha=0.06)
ax2.annotate("CNN below chance\n(confident inversion)", xy=(0, rn_s[0]), xytext=(1.2, 0.30),
             fontsize=8, color=FAKE, arrowprops=dict(arrowstyle="->", color=FAKE))
ax2.set_xticks(xx); ax2.set_xticklabels(gens_s, rotation=40, ha="right", fontsize=8)
ax2.set_ylabel("Unseen-generator AUC", fontsize=10); ax2.set_ylim(0.2, 1.03)
ax2.set_title("Per-generator generalization: only frozen features hold; one-class never collapses",
              fontsize=10, fontweight="bold")
ax2.legend(fontsize=8.5, loc="lower right"); ax2.grid(alpha=0.25)
fig2.tight_layout(); fig2.savefig(_FIG / "fig_cg2_pergen.png", dpi=300, facecolor="white")
print("saved fig_cg2_pergen.png")
