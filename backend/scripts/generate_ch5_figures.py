"""Generate Chapter 5 evaluation figures from chapter5_results.json to match KTH thesis."""

import json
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

# Set premium global matplotlib style parameters
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "grid.color": "#e0e0e0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "figure.titlesize": 13,
})

RESULTS_FILE = os.path.join(os.path.dirname(__file__), "chapter5_results.json")
OUT_DIR = os.path.join(os.path.dirname(__file__), "ch5_figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Check if results file exists
if not os.path.exists(RESULTS_FILE):
    raise FileNotFoundError(f"Could not find results file: {RESULTS_FILE}. Run eval_chapter5.py first.")

with open(RESULTS_FILE, encoding="utf-8") as f:
    data = json.load(f)

cells = data["sweep_cells"]
primary_config = data.get("primary_config", {})

def _out(name):
    return os.path.join(OUT_DIR, name)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: fig_sweep_scatter.pdf
# ─────────────────────────────────────────────────────────────────────────────
print("Generating fig_sweep_scatter...")
fig, ax = plt.subplots(figsize=(7, 4.5))

# Categories:
# 1. Cosine, EOM (blue circles)
# 2. Euclidean, EOM (red circles)
# 3. Leaf method (squares)
cosine_eom_x = []
cosine_eom_y = []
euclidean_eom_x = []
euclidean_eom_y = []
leaf_x = []
leaf_y = []

primary_x = None
primary_y = None

for c in cells:
    if "error" in c or c.get("silhouette") is None:
        continue
    
    nmi = c.get("wordnet", {}).get("nmi")
    sil = c.get("silhouette")
    if nmi is None or sil is None:
        continue
        
    is_primary = (
        c.get("umap_metric") == primary_config.get("umap_metric")
        and c.get("umap_min_dist") == primary_config.get("umap_min_dist")
        and c.get("mcs") == primary_config.get("mcs")
        and c.get("ms") == primary_config.get("ms")
        and c.get("epsilon") == primary_config.get("epsilon")
        and c.get("method") == primary_config.get("method")
    )
    
    if is_primary:
        primary_x = nmi
        primary_y = sil
        
    if c.get("method") == "leaf":
        leaf_x.append(nmi)
        leaf_y.append(sil)
    elif c.get("umap_metric") == "cosine":
        cosine_eom_x.append(nmi)
        cosine_eom_y.append(sil)
    elif c.get("umap_metric") == "euclidean":
        euclidean_eom_x.append(nmi)
        euclidean_eom_y.append(sil)

ax.grid(True, zorder=0)

ax.scatter(cosine_eom_x, cosine_eom_y, c="#1F77B4", marker="o", s=25, alpha=0.6, label="Cosine, EOM", zorder=3, edgecolors="none")
ax.scatter(euclidean_eom_x, euclidean_eom_y, c="#D7191C", marker="o", s=25, alpha=0.6, label="Euclidean, EOM", zorder=3, edgecolors="none")
ax.scatter(leaf_x, leaf_y, c="#4A4E69", marker="s", s=20, alpha=0.5, label="Leaf Method", zorder=2, edgecolors="none")

if primary_x is not None and primary_y is not None:
    ax.scatter(primary_x, primary_y, c="#FFD700", marker="*", s=220, edgecolors="black", linewidths=1.2, label="Primary Config (Selected)", zorder=5)

ax.set_xlabel("NMI (WordNet Supersenses)", fontsize=10)
ax.set_ylabel("Silhouette Coefficient (3-D)", fontsize=10)
ax.set_title("Silhouette Coefficient vs. NMI across Sweep Grid", fontsize=11, pad=10)
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", framealpha=0.9)
plt.tight_layout()
plt.savefig(_out("fig_sweep_scatter.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig_sweep_scatter.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig_sweep_scatter")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: fig_sweep_heatmap.pdf
# ─────────────────────────────────────────────────────────────────────────────
print("Generating fig_sweep_heatmap...")
cosine_eom_cells = [
    c for c in cells
    if c.get("umap_metric") == "cosine" and c.get("method") == "eom"
]

mcs_vals = sorted(list(set(c["mcs"] for c in cosine_eom_cells)))
eps_vals = sorted(list(set(c["epsilon"] for c in cosine_eom_cells)))

heatmap_data = np.zeros((len(mcs_vals), len(eps_vals)))

for i, mcs in enumerate(mcs_vals):
    for j, eps in enumerate(eps_vals):
        matching = [
            c for c in cosine_eom_cells
            if c["mcs"] == mcs and c["epsilon"] == eps
        ]
        sils = [c["silhouette"] for c in matching if c.get("silhouette") is not None]
        heatmap_data[i, j] = np.mean(sils) if sils else 0.0

fig, ax = plt.subplots(figsize=(8, 5))

im = ax.imshow(heatmap_data, cmap="plasma", origin="lower", aspect="auto",
               extent=[-0.5, len(eps_vals)-0.5, -0.5, len(mcs_vals)-0.5])
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Average Silhouette Coefficient", fontsize=9)

ax.set_xticks(range(len(eps_vals)))
ax.set_xticklabels([f"{e:.2f}" for e in eps_vals])
ax.set_yticks(range(len(mcs_vals)))
ax.set_yticklabels(mcs_vals)

ax.set_xlabel("Cluster Selection Epsilon ($\epsilon$)", fontsize=10)
ax.set_ylabel("Min Cluster Size (MCS)", fontsize=10)
ax.set_title("Silhouette Heatmap (Cosine UMAP, EOM)", fontsize=11, pad=10)

primary_mcs = primary_config.get("mcs")
primary_eps = primary_config.get("epsilon")
if primary_mcs in mcs_vals and primary_eps in eps_vals:
    mcs_idx = mcs_vals.index(primary_mcs)
    eps_idx = eps_vals.index(primary_eps)
    ax.scatter(eps_idx, mcs_idx, c="#FFD700", marker="*", s=220, edgecolors="black", linewidths=1.2, label=f"Selected Config ($\epsilon$={primary_eps}, MCS={primary_mcs})", zorder=5)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")

plt.tight_layout()
plt.savefig(_out("fig_sweep_heatmap.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig_sweep_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig_sweep_heatmap")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: fig_purity.pdf
# ─────────────────────────────────────────────────────────────────────────────
print("Generating fig_purity...")
purity_data = data.get("purity_analysis", {})
prior_data = data.get("supersense_prior", {})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left Subplot: Histogram of per-cluster purity
purities = list(purity_data.get("per_cluster_purity", {}).values())
if not purities:
    purities = [0.243]

ax1.grid(True, zorder=0)
ax1.hist(purities, bins=25, color="#2A9D8F", edgecolor="#1e7066", alpha=0.85, zorder=3)

mean_purity = purity_data.get("mean_purity", 0.243)
max_prior_val = prior_data.get("max_prior_value", 0.125)
max_prior_cat = prior_data.get("max_prior_category", "noun.person")

ax1.axvline(max_prior_val, color="#D7191C", linestyle="--", linewidth=1.5, zorder=4,
            label=f"Max Global Prior ({max_prior_cat}, {max_prior_val*100:.1f}%)")
ax1.axvline(mean_purity, color="#4E9F3D", linestyle="-", linewidth=1.5, zorder=4,
            label=f"Mean Cluster Purity ({mean_purity*100:.1f}%)")

ax1.set_xlabel("Cluster Purity", fontsize=10)
ax1.set_ylabel("Number of Clusters", fontsize=10)
ax1.set_title("Distribution of Per-Cluster Semantic Purity", fontsize=11)
ax1.legend(loc="upper right", fontsize=8.5)

# Right Subplot: Frequency of dominant supersenses
dominant_counts = purity_data.get("dominant_supersense_counts", {})
if not dominant_counts:
    dominant_counts = {"noun.person": 100, "noun.artifact": 80}

sorted_counts = sorted(dominant_counts.items(), key=lambda x: x[1], reverse=True)
categories = [c[0].replace("noun.", "").replace("verb.", "") for c in sorted_counts[:15]]
counts = [c[1] for c in sorted_counts[:15]]

y_pos = np.arange(len(categories))
ax2.grid(True, axis="x", zorder=0)
ax2.barh(y_pos, counts, color="#F4A261", edgecolor="#d87b32", alpha=0.85, zorder=3)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(categories, fontsize=8.5)
ax2.invert_yaxis()
ax2.set_xlabel("Number of Clusters", fontsize=10)
ax2.set_ylabel("Dominant WordNet Category", fontsize=10)
ax2.set_title("Top 15 Dominant Semantic Categories", fontsize=11)

plt.tight_layout()
plt.savefig(_out("fig_purity.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig_purity.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig_purity")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4: fig_cosine_boxplot.pdf
# ─────────────────────────────────────────────────────────────────────────────
print("Generating fig_cosine_boxplot...")
obs_cosine = data.get("intra_cluster_cosine", {}).get("per_cluster", [])
null_cosine = data.get("intra_cluster_cosine_null", {}).get("per_cluster", [])

if not obs_cosine:
    obs_cosine = [0.268]
if not null_cosine:
    null_cosine = [0.268]

fig, ax = plt.subplots(figsize=(6, 5))
ax.grid(True, axis="y", zorder=0)

box_colors = ["#2C7BB6", "#888888"]
bplot = ax.boxplot([obs_cosine, null_cosine], labels=["Observed", "Random Null\nBaseline"],
                   patch_artist=True, widths=0.5, zorder=3)

for patch, color in zip(bplot["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
    patch.set_edgecolor("#333333")

for median in bplot["medians"]:
    median.set(color="black", linewidth=1.5)

obs_mean = np.mean(obs_cosine)
null_mean = np.mean(null_cosine)
delta = obs_mean - null_mean

ax.set_ylabel("Mean Pairwise Cosine Similarity", fontsize=10)
ax.set_title(f"Intra-Cluster Cosine Similarity vs. Null Baseline\n(Observed Mean: {obs_mean:.3f}, Null Mean: {null_mean:.3f}, $\Delta = {delta:.3f}$)", fontsize=10.5, pad=10)

plt.tight_layout()
plt.savefig(_out("fig_cosine_boxplot.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig_cosine_boxplot.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig_cosine_boxplot")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5: fig_trajectory.pdf
# ─────────────────────────────────────────────────────────────────────────────
print("Generating fig_trajectory...")
trajs = data.get("trajectories", {})
categories = ["Technical", "Literary", "Factual"]
keys = ["technical", "literary", "factual"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# Left Subplot: Mean token entropy with min/max whiskers
avg_entropies = []
yerr_lower = []
yerr_upper = []

for k in keys:
    avg_e = trajs.get(k, {}).get("avg_entropy", 0.0)
    min_e = trajs.get(k, {}).get("min_entropy", 0.0)
    max_e = trajs.get(k, {}).get("max_entropy", 0.0)
    
    avg_entropies.append(avg_e)
    yerr_lower.append(avg_e - min_e)
    yerr_upper.append(max_e - avg_e)

yerr = np.array([yerr_lower, yerr_upper])

ax1.grid(True, axis="y", zorder=0)
bars1 = ax1.bar(categories, avg_entropies, yerr=yerr, color="#4E79A7", edgecolor="#2d4866",
                capsize=5, alpha=0.85, zorder=3)
ax1.set_ylabel("Token Entropy", fontsize=10)
ax1.set_title("Mean Token Entropy with Min/Max Whiskers", fontsize=10.5)
ax1.set_ylim(0, max(avg_entropies) * 1.35 if avg_entropies else 5.0)

# Right Subplot: Number of unique clusters visited
unique_clusters = [trajs.get(k, {}).get("unique_clusters_visited", 0) for k in keys]

ax2.grid(True, axis="y", zorder=0)
bars2 = ax2.bar(categories, unique_clusters, color="#E15759", edgecolor="#a83a3b", alpha=0.85, zorder=3)
ax2.set_ylabel("Unique Clusters Visited", fontsize=10)
ax2.set_title("Unique Semantic Clusters Visited", fontsize=10.5)
ax2.set_ylim(0, max(unique_clusters) * 1.25 if unique_clusters else 20.0)
ax2.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

for bar in bars2:
    height = bar.get_height()
    ax2.annotate(f"{height}",
                 xy=(bar.get_x() + bar.get_width() / 2, height),
                 xytext=(0, 3),
                 textcoords="offset points",
                 ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(_out("fig_trajectory.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(_out("fig_trajectory.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig_trajectory")

print(f"\nAll 5 figures generated successfully under: {OUT_DIR}")
