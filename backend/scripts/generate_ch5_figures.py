"""Generate Chapter 5 evaluation figures from chapter5_results.json."""

import json
import math
import os
import numpy as np

# Try importing matplotlib; fail clearly if missing
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
except ImportError as e:
    raise SystemExit(f"matplotlib not available: {e}")

RESULTS_FILE = os.path.join(os.path.dirname(__file__), "chapter5_results.json")
OUT_DIR = os.path.join(os.path.dirname(__file__), "ch5_figures")
os.makedirs(OUT_DIR, exist_ok=True)

with open(RESULTS_FILE) as f:
    data = json.load(f)

cells = data["sweep_cells"]

# ── helpers ──────────────────────────────────────────────────────────────────

def _out(name):
    return os.path.join(OUT_DIR, name)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: AMI_ss distribution histogram (all 9984 cells)
# ─────────────────────────────────────────────────────────────────────────────

ami_ss = [c["wordnet"]["ami"] for c in cells]

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(ami_ss, bins=80, color="#2C7BB6", edgecolor="none", alpha=0.85)
ax.axvline(0, color="black", linewidth=1.2, linestyle="--", label="AMI = 0 (chance)")
ax.set_xlabel("AMI (WordNet supersenses)", fontsize=11)
ax.set_ylabel("Number of parameter configurations", fontsize=11)
ax.set_title("AMI Distribution Across 9,984 Parameter Configurations", fontsize=12, pad=10)
ax.legend(fontsize=10)
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
# Annotate max
max_ami = max(ami_ss)
ax.annotate(f"max = {max_ami:.4f}", xy=(max_ami, 20), xytext=(max_ami + 0.0003, 200),
            arrowprops=dict(arrowstyle="->", color="red"), color="red", fontsize=9)
plt.tight_layout()
plt.savefig(_out("fig1_ami_distribution.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig1_ami_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig1_ami_distribution")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: NMI vs n_clusters scatter — illustrating cardinality inflation
#   coloured by AMI to show that NMI rises but AMI stays flat
# ─────────────────────────────────────────────────────────────────────────────

# Use cosine/min_dist=0.0 subset for cleaner illustration
subset = [c for c in cells if c["umap_metric"] == "cosine" and c["umap_min_dist"] == 0.0]
n_clusters_arr = [c["n_clusters"] for c in subset]
nmi_arr = [c["wordnet"]["nmi"] for c in subset]
ami_arr_color = [c["wordnet"]["ami"] for c in subset]

# Clamp AMI to [-0.002, 0.002] for colouring
clamp = 0.002
ami_clamped = [max(-clamp, min(clamp, v)) for v in ami_arr_color]

norm = Normalize(vmin=-clamp, vmax=clamp)
cmap = plt.cm.RdYlGn

fig, ax = plt.subplots(figsize=(8, 4.5))
sc = ax.scatter(n_clusters_arr, nmi_arr, c=ami_clamped, cmap=cmap, norm=norm,
                s=6, alpha=0.5, linewidths=0)
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label("AMI (clamped to ±0.002)", fontsize=10)
ax.set_xlabel("Number of clusters (HDBSCAN)", fontsize=11)
ax.set_ylabel("NMI (WordNet supersenses)", fontsize=11)
ax.set_title("NMI vs Cluster Count — Cosine UMAP, min_dist=0.0\n(NMI inflates with cluster count; AMI corrects for this)", fontsize=11, pad=8)
plt.tight_layout()
plt.savefig(_out("fig2_nmi_vs_nclusters.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig2_nmi_vs_nclusters.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig2_nmi_vs_nclusters")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: Silhouette vs noise_fraction heatmap by epsilon × mcs
#   For cosine/0.0/ms=3/eom — shows geometric quality landscape
# ─────────────────────────────────────────────────────────────────────────────

# Extract the grid
target_metric, target_min_dist, target_ms, target_method = "cosine", 0.0, 3, "eom"
mcs_vals = sorted(set(c["mcs"] for c in cells))
eps_vals = sorted(set(c["epsilon"] for c in cells))

sil_grid = np.full((len(eps_vals), len(mcs_vals)), np.nan)
noise_grid = np.full((len(eps_vals), len(mcs_vals)), np.nan)

for c in cells:
    if (c["umap_metric"] == target_metric and c["umap_min_dist"] == target_min_dist and
            c["ms"] == target_ms and c["method"] == target_method):
        ei = eps_vals.index(c["epsilon"])
        mi = mcs_vals.index(c["mcs"])
        if c.get("silhouette") is not None:
            sil_grid[ei, mi] = c["silhouette"]
        noise_grid[ei, mi] = c["noise_fraction"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Silhouette heatmap
im1 = ax1.imshow(sil_grid, aspect="auto", origin="lower", cmap="YlOrRd",
                 extent=[-0.5, len(mcs_vals)-0.5, -0.5, len(eps_vals)-0.5])
fig.colorbar(im1, ax=ax1, label="Silhouette score")
ax1.set_xticks(range(len(mcs_vals)))
ax1.set_xticklabels(mcs_vals, fontsize=7)
ax1.set_yticks(range(len(eps_vals)))
ax1.set_yticklabels([f"{e:.2f}" for e in eps_vals], fontsize=7)
ax1.set_xlabel("min_cluster_size", fontsize=10)
ax1.set_ylabel("cluster_selection_epsilon", fontsize=10)
ax1.set_title("Silhouette Score\n(Cosine UMAP, min_dist=0, ms=3, EOM)", fontsize=10)

# Noise fraction heatmap with 30% threshold contour
im2 = ax2.imshow(noise_grid, aspect="auto", origin="lower", cmap="Blues",
                 extent=[-0.5, len(mcs_vals)-0.5, -0.5, len(eps_vals)-0.5])
fig.colorbar(im2, ax=ax2, label="Noise fraction")
# Draw the 30% contour line
cs = ax2.contour(noise_grid, levels=[0.30], colors="red", linewidths=1.5,
                 extent=[-0.5, len(mcs_vals)-0.5, -0.5, len(eps_vals)-0.5])
ax2.clabel(cs, fmt="30%% noise", fontsize=9)
ax2.set_xticks(range(len(mcs_vals)))
ax2.set_xticklabels(mcs_vals, fontsize=7)
ax2.set_yticks(range(len(eps_vals)))
ax2.set_yticklabels([f"{e:.2f}" for e in eps_vals], fontsize=7)
ax2.set_xlabel("min_cluster_size", fontsize=10)
ax2.set_ylabel("cluster_selection_epsilon", fontsize=10)
ax2.set_title("Noise Fraction (red = 30% boundary)\n(Cosine UMAP, min_dist=0, ms=3, EOM)", fontsize=10)

plt.tight_layout()
plt.savefig(_out("fig3_silhouette_noise_heatmap.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig3_silhouette_noise_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig3_silhouette_noise_heatmap")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4: Trajectory summary bar chart — unique clusters & supersenses
# ─────────────────────────────────────────────────────────────────────────────

trajs = data["trajectories"]
categories = ["Technical", "Literary", "Factual"]
keys = ["technical", "literary", "factual"]
n_clusters_visited = [trajs[k]["unique_clusters_visited"] for k in keys]
n_supersenses = [len(trajs[k]["supersenses_visited"]) for k in keys]

x = np.arange(len(categories))
width = 0.35

fig, ax = plt.subplots(figsize=(6.5, 4))
bars1 = ax.bar(x - width/2, n_clusters_visited, width, label="Unique clusters visited",
               color="#2C7BB6", alpha=0.9)
bars2 = ax.bar(x + width/2, n_supersenses, width, label="Distinct supersenses",
               color="#D7191C", alpha=0.9)

ax.bar_label(bars1, padding=3, fontsize=10)
ax.bar_label(bars2, padding=3, fontsize=10)
ax.set_ylabel("Count", fontsize=11)
ax.set_title("Trajectory Diversity per Prompt Category\n(50 generation steps, greedy decoding)", fontsize=11, pad=8)
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11)
ax.legend(fontsize=10)
ax.set_ylim(0, 18)
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig(_out("fig4_trajectory_diversity.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig4_trajectory_diversity.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig4_trajectory_diversity")

print(f"\nAll figures written to: {OUT_DIR}")
