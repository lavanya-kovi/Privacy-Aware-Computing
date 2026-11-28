# Project 1 — Seed-based Graph De-anonymization

Recover the one-to-one node correspondence between an anonymized graph A and an
auxiliary graph B, given a small set of known seed pairs.

## Files

| File | What it does |
|---|---|
| `graphmatch.py` | Library: loading, structural features, seed similarity, propagation, Hungarian assignment, rejection, metrics |
| `run_experiments.py` | Full pipeline: tune on Train → pick threshold on Train+Val → evaluate Train/Val → write frozen Test predictions |
| `make_figures.py` | Plots for the report/slides |
| `quick.py` | 30-second sanity check on 4 Train instances |
| `results/` | All outputs (tables, figures, `frozen_settings.json`, `test_predictions/`) |

## Step-by-step execution

### 1. Set up the environment (once)
From the `01_seed_based` folder of the course zip:
```bash
conda env create -f environment.yml
conda activate privacy_projects
pip install matplotlib          # only needed for make_figures.py
```
(On Windows use the "Anaconda Prompt", then `cd` to the folder.)

### 2. Put the code next to the data
```
01_seed_based/
  student/seed_based/{train,val,test}/...
  code/            <- copy graphmatch.py, run_experiments.py, make_figures.py, quick.py here
```

### 3. Sanity check (≈30 s)
Pass your `train/` folder (defaults to `../student/seed_based/train/`):
```bash
cd code
python quick.py ../student/seed_based/train
```
You should see the structural baseline at F1 ≈ 0.06–0.17 and the seeded method at F1 = 1.000 for 5% seeds.

### 4. Run the full pipeline (≈10 min on a laptop)
```bash
python run_experiments.py --data ../student/seed_based --out results
```
It prints and saves:
- `results/tuning_train.csv`: hyperparameter grid scores (Train only)
- `results/frozen_settings.json`: chosen `n_iter`, `grow`, `beta`, `tau`
- `results/tau_curve.csv`: rejection-threshold search
- `results/metrics_per_instance.csv`: every instance × seed config × method
- `results/summary_by_config.csv`, `results/summary_by_family_5pct.csv`
- `results/test_predictions/<instance>/<strategy>_<pct>/predictions.csv`: **108 files to submit** (18 instances × 6 configs)

### 5. Make figures
```bash
python make_figures.py
```
→ `results/fig_f1_vs_seeds.png`, `results/fig_family_heatmap.png`

## Method

1. **Structural baseline.** Per-node features are log-degree, log mean-neighbour degree, clustering coefficient, and log 2-hop neighbourhood size. Features are z-scored, similarity is the negative Euclidean distance, and the Hungarian algorithm produces a one-to-one assignment. Seeds are held fixed.
2. **Seed signatures (one pass).** `W[i,j]` counts the anchor pairs `(a,b)` with `a ∈ N(i)` in A and `b ∈ N(j)` in B. It is normalized by `sqrt(deg_i · deg_j)` so hubs don't win by default, and `beta ×` the structural similarity is added as a tie-breaker. Then Hungarian.
3. **Seed propagation (final method).** After each Hungarian pass, the most confident `grow × iteration` fraction of non-seed matches is promoted to anchors and the signatures are recomputed. Confidence is the *margin*: chosen score minus best alternative in the row. Supplied seeds never change. Promoted anchors are re-decided every round, so early mistakes can be corrected.
4. **Rejection.** A pair is output only if its margin ≥ `tau`, with `tau` chosen on Train+Val to maximize macro F1. Seeds are always output.

**Rules followed:** each configuration uses only its own seed file. Hyperparameters and `tau` come only from Train/Val and are frozen before Test. Raw node IDs are never compared across graphs, and one-to-one matching is asserted when writing predictions.

## Metrics (macro-averaged over instances)
- precision = correct / submitted pairs
- recall = correct / all nodes
- F1
- coverage = submitted / all nodes
- unseeded recall = correct non-seed pairs / non-seed nodes
