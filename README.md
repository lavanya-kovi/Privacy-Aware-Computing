# CSC 8228 Privacy Aware Computing: Course Projects (Fall 2026)

**Lavanya Kovi**, MS Computer Science, Georgia State University (lkovi1@student.gsu.edu)
**Instructor:** Dr. Zhipeng Cai

This repository contains reproducible implementations, experiments and results for all four
practical privacy projects. Projects 3 and 4 are listed as alternatives in the assignment;
both were completed for extra credit.

| # | Project | Folder | Main script |
|---|---|---|---|
| 1 | Seed-based graph de-anonymization | `p1 seed based/` | `run_experiments.py` |
| 2 | Seed-free graph de-anonymization | `p2 seed free/` | `project2.py` |
| 3 | Membership inference and early stopping | `p3 membership inference/` | `project3.py` |
| 4 | Image reconstruction from ten DP model updates | `p4 dp reconstruction/` | `project4.py` |

Each folder has its own `README.md` with method details and a `results/` folder holding
tuning logs, frozen settings, metric tables, figures and the Test submissions.

> **Course data is not included.** Download the course package (`student_projects.zip`)
> and pass its folders to the scripts with `--data` / `--root`, as shown below.

---

## 1. Setup

```bash
conda env create -f environment.yml        # environment file from the course package
conda activate privacy_projects
pip install matplotlib
```

Without conda:
```bash
pip install numpy scipy pandas scikit-learn networkx matplotlib
```

Tested with Python 3.11 on Windows 10/11 (Anaconda Prompt) and Linux.

In the commands below, `<DATA>` is wherever you unzipped the course package, for example
`C:\Users\<you>\Downloads\student_projects`.

---

## 2. How to run

Run each command from inside its project folder.

### Project 1: Seed-based de-anonymization (about 10–50 min)
```bash
cd "p1 seed based"
python quick.py "<DATA>/01_seed_based/student/seed_based/train"        # 30-second sanity check
python run_experiments.py --data "<DATA>/01_seed_based/student/seed_based" --out results
python make_figures.py
```

### Project 2: Seed-free de-anonymization (about 1–10 min)
```bash
cd "p2 seed free"
python project2.py --data "<DATA>/02_seed_free/student/seed_free" --out results
```

### Project 3: Membership inference (about 1–5 min)
```bash
cd "p3 membership inference"
python project3.py --data "<DATA>/03_membership_inference/data/digits/digits.csv" --out results
```

### Project 4: DP reconstruction (about 2–5 min)
```bash
cd "p4 dp reconstruction"
python project4.py --root "<DATA>/04_dp_reconstruction" --out results
```

Every script prints its steps and ends with `Done -> <results path>`.

---

## 3. Shared experimental protocol

1. Tune only on Train/Validation (Projects 1–2) or public/attack-validation data (Projects 3–4).
2. Freeze every hyperparameter, threshold and restart rule in `results/frozen_settings.json`
   before producing Test predictions.
3. Never compare raw node IDs across graphs. Each graph is indexed independently.
4. Report macro averages; Projects 3–4 also report seeds 42/43/44 individually and as mean ± sample std.

---

## 4. Methods and key results

### Project 1: Seed-based graph de-anonymization
- **Baseline:** structural features (log degree, mean neighbour degree, clustering, 2-hop size),
  z-scored, then a Hungarian one-to-one assignment.
- **Seed signatures:** score = number of neighbours already anchored to each other, normalized
  by √(dᵢdⱼ), plus a small structural tie-breaker.
- **Final method:** iterative seed propagation. Each round, the most confident matches
  (by score margin) become anchors and the scores are recomputed; seeds stay fixed.
- **Tuned on Train:** 6 rounds, growth 0.15, β = 0.05. The rejection threshold chosen on
  Train+Validation rejects nothing.

| Validation F1 | Baseline | Seed signatures | Propagation |
|---|---|---|---|
| Random 1% / 5% / 10% | 0.10 / 0.13 / 0.18 | 0.16 / 0.44 / 0.71 | **0.90 / 1.00 / 1.00** |
| Degree 1% / 5% / 10% | 0.09 / 0.13 / 0.17 | 0.19 / 0.58 / 0.85 | **0.84 / 1.00 / 1.00** |

At 1% seeds, propagation fails only on the hard (n = 1000, 26.5% edges changed) Erdős–Rényi
(random seeds) and stochastic-block (degree seeds) graphs.

### Project 2: Seed-free graph de-anonymization
- **Baselines:** degree-only matching, and the 4 structural features from Project 1.
- **Neighbour-degree fingerprint:** a histogram of each node's neighbours' degrees, compared by L1 distance.
  This distinguishes nodes that have the same degree.
- **Final method:** the most confident 5% of fingerprint matches become pseudo-seeds, followed by
  4 rounds of propagation.

| Validation F1 | Easy | Medium | Hard | Overall |
|---|---|---|---|---|
| Degree only | 0.08 | 0.05 | 0.03 | 0.05 |
| Structural | 1.00 | 0.96 | 0.82 | 0.92 |
| Fingerprint | 1.00 | 1.00 | 0.83 | 0.94 |
| **Fingerprint + refinement** | **1.00** | **1.00** | **1.00** | **1.00** |

### Project 3: Membership inference and early stopping
- **Data:** Digits, deduplicated; stratified disjoint pools of 100 / 100 / 100 / 1,200
  (the shadow pool split into development 900 and attack-validation 300).
- **Models:** MLP (64, 32), trained either for a fixed 600 epochs or with early stopping
  (patience 10, best checkpoint restored).
- **Shadows:** 3 development shadows and 1 calibration shadow, each trained with the same procedure as the target.
- **Attacks:** a loss threshold, and a shadow-model logistic regression on output features.
  Thresholds and C are chosen on attack-validation records only.

| Mean (std), seeds 42–44 | Test acc. | AUC | TPR@5%FPR |
|---|---|---|---|
| Fixed, loss attack | 0.88 | 0.79 (0.03) | 0.10 (0.03) |
| Fixed, shadow attack | 0.88 | 0.84 (0.05) | 0.21 (0.06) |
| Early stopping (≈108 epochs), loss attack | 0.88 | 0.78 (0.04) | 0.15 (0.04) |
| Early stopping (≈108 epochs), shadow attack | 0.88 | 0.82 (0.04) | 0.15 (0.02) |

Early stopping costs no accuracy, but it reduces leakage only slightly and inconsistently.

### Project 4: Reconstruction from ten DP model updates
- **Updates:** each step's update is recovered as g̃ₜ = (θₜ − θₜ₊₁) / 0.1, for t = 0 … 9.
- **Attacks:**
  - plain gradient matching over all 10 steps, using an exact analytic gradient that includes clipping;
  - matching plus a Gaussian class-conditional public prior;
  - a public class-mean baseline.
- **Optimizer:** L-BFGS-B constrained to [0, 1]. For B = 1 with no noise, an exact W/b-ratio start is used.
- **Tuning:** the prior strength is tuned on even-indexed public validation trials and evaluated on odd-indexed ones.

| Validation MSE (B = 1) | Plain | + Prior | Public mean |
|---|---|---|---|
| No defense / clip only | **0.0000** | 0.0000 | 0.048 |
| ε = 16 / 4 / 1 | ≈0.31–0.32 | 0.048 | 0.048 |

Without noise, the private images are recovered exactly; clipping alone does not prevent this.
Under DP, no attack beats the class-mean template. Model accuracy after 10 steps falls from
0.94 to 0.21–0.70 at ε = 4, depending on batch size.

---

## 5. Test submissions

| Project | Location | Format |
|---|---|---|
| 1 | `p1 seed based/results/test_predictions/<instance>/<strategy>_<pct>/predictions.csv` | 108 CSVs, `node_a,node_b` |
| 2 | `p2 seed free/results/test_predictions/<instance>/predictions.csv` | 18 CSVs, `node_a,node_b` |
| 3 | n/a; results for all 3 seeds plus `splits_*.csv` | |
| 4 | `p4 dp reconstruction/results/test_reconstructions/prior/seed{42,43,44}/batch{1,2,4}_eps_4.npz` | 9 NPZs, key `images`, shape (trials, B, 64), values in [0, 1] |

---

## 6. Repository structure

```
Privacy-Aware-Computing/
├── README.md
├── p1 seed based/
│   ├── graphmatch.py          # library: features, seed similarity, propagation, Hungarian, metrics
│   ├── run_experiments.py     # tune -> threshold -> evaluate -> Test predictions
│   ├── make_figures.py
│   ├── quick.py
│   ├── README.md
│   └── results/
├── p2 seed free/
│   ├── project2.py
│   ├── README.md
│   └── results/
├── p3 membership inference/
│   ├── project3.py
│   ├── README.md
│   └── results/
└── p4 dp reconstruction/
    ├── project4.py
    ├── README.md
    └── results/
```

## 7. References
- Narayanan & Shmatikov, *De-anonymizing Social Networks*, IEEE S&P 2009.
- Yartseva & Grossglauser, *On the Performance of Percolation Graph Matching*, COSN 2013.
- Shokri et al., *Membership Inference Attacks against Machine Learning Models*, IEEE S&P 2017.
- Yeom et al., *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting*, CSF 2018.
- Geiping et al., *Inverting Gradients*, NeurIPS 2020 (arXiv:2003.14053).
- Bun & Steinke, *Concentrated Differential Privacy*, TCC 2016 (arXiv:1605.02065).
