"""Create report/slide figures from results/metrics_per_instance.csv."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = pd.read_csv("results/metrics_per_instance.csv")
v = r[r.split == "val"]
names = {"baseline": "Structural baseline", "seeded_noprop": "Seed signatures (1 pass)",
         "seeded_prop": "Seed propagation (final)"}
colors = {"baseline": "#9aa0a6", "seeded_noprop": "#4c8bf5", "seeded_prop": "#1a7f37"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, strat in zip(axes, ["random", "degree"]):
    g = v[v.seed_strategy == strat].groupby(["method", "seed_pct"])["f1"].mean()
    for m in names:
        ax.plot([1, 5, 10], g[m].values, "o-", label=names[m], color=colors[m], lw=2)
    ax.set_title(f"{strat.capitalize()} seeds (Validation)")
    ax.set_xlabel("Seed proportion (%)"); ax.set_xticks([1, 5, 10]); ax.grid(alpha=.3)
axes[0].set_ylabel("Macro F1"); axes[0].legend(fontsize=8, loc="center right")
plt.tight_layout(); plt.savefig("results/fig_f1_vs_seeds.png", dpi=200)

p = v[v.method == "seeded_prop"].pivot_table(index=["family", "difficulty"],
        columns=["seed_strategy", "seed_pct"], values="f1")
fig, ax = plt.subplots(figsize=(7, 4.5))
im = ax.imshow(p.values, cmap="RdYlGn", vmin=0, vmax=1)
ax.set_xticks(range(p.shape[1])); ax.set_xticklabels([f"{s}\n{q}%" for s, q in p.columns], fontsize=8)
ax.set_yticks(range(p.shape[0])); ax.set_yticklabels([f"{f.replace('_',' ')} / {d}" for f, d in p.index], fontsize=8)
for i in range(p.shape[0]):
    for j in range(p.shape[1]):
        ax.text(j, i, f"{p.values[i,j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_title("Final method F1 by graph family x seed config (Validation)")
plt.colorbar(im, fraction=.03); plt.tight_layout(); plt.savefig("results/fig_family_heatmap.png", dpi=200)
