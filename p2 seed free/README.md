# Project 2 — Seed-free Graph De-anonymization

Recover the one-to-one node correspondence between anonymized graphs A and B
using graph structure only. No seeds are given.

## Step-by-step execution (Windows, Anaconda Prompt)

1. Put this folder inside `student_projects`, next to `02_seed_free`:
   ```
   student_projects\
     02_seed_free\student\seed_free\{train,val,test}
     p2 seed free\project2.py
   ```
2. Open Anaconda Prompt and activate the environment created for Project 1:
   ```
   cd "%USERPROFILE%\Downloads\student_projects\p2 seed free"
   conda activate privacy_projects
   ```
3. Run everything (about 1–3 minutes):
   ```
   python project2.py --data ..\02_seed_free\student\seed_free --out results
   ```
   It prints Steps 1–5 and finishes with `Done -> ...`.
   Add `--quick` to skip the tuning grid for a fast test.

## Outputs (`results\`)

| File | Contents |
|---|---|
| `test_predictions\<instance>\predictions.csv` | **Submit**: 18 files, columns `node_a,node_b` |
| `summary_overall.csv` | Macro precision / recall / F1 / coverage / runtime per method |
| `summary_by_family.csv`, `summary_by_difficulty.csv`, `summary_by_family_difficulty.csv` | Breakdowns required by the assignment |
| `metrics_per_instance.csv` | Every instance × method |
| `tuning_train.csv`, `tau_curve.csv`, `frozen_settings.json` | Show that tuning used Train/Val only and that settings were frozen before Test |
| `fig_methods_by_difficulty.png`, `fig_family_heatmap.png`, `fig_confidence_precision.png` | Figures |

## Methods

1. **Degree baseline.** Cost = |deg_A(i) − deg_B(j)|, then Hungarian.
2. **Structural baseline.** Log-degree, log mean-neighbour degree, clustering, and log 2-hop size. Features are z-scored and compared by Euclidean distance, then Hungarian.
3. **Neighbour-degree fingerprint.** For each node, a histogram of its neighbours' degrees with one bin per degree value (optionally smoothed ±1). The distance is L1 between histograms plus the degree gap, followed by Hungarian. *This separates nodes with the same degree*: two nodes of degree 60 almost never have the same multiset of neighbour degrees.
4. **Fingerprint + iterative refinement (final).** The most confident `seed_frac` of fingerprint matches (by score margin: best minus second-best) become pseudo-seeds. Each round scores pair (i, j) by the normalized number of their neighbours already matched to each other, plus `beta ×` the fingerprint score. Hungarian is re-run each round and a growing set of confident pairs becomes the new anchors. Pseudo-seeds are re-decided every round, so wrong ones can be corrected.
5. **Rejection.** Pairs with margin < `tau` are omitted, with `tau` chosen on Train+Val for macro F1.

**Rules followed:** only graph structure is used (no seed files). Hyperparameters and `tau` are chosen on Train/Val and frozen before Test. One-to-one matching is enforced by Hungarian and asserted when writing predictions.
