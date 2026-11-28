# Project 3 — Membership Inference and Early Stopping

Decide whether a Digits sample was in a target MLP's training set, using only
the model's predicted probabilities and the sample's true label. Then test
whether early stopping reduces that leakage.

## Step-by-step execution (Windows, Anaconda Prompt)

1. Put this folder anywhere, e.g. `Downloads\PAC Projects\p3 membership inference`.
2. Open Anaconda Prompt:
   ```
   cd "%USERPROFILE%\Downloads\PAC Projects\p3 membership inference"
   conda activate privacy_projects
   ```
3. Run everything (about 1–3 minutes):
   ```
   python project3.py --data "%USERPROFILE%\Downloads\student_projects\03_membership_inference\data\digits\digits.csv" --out results
   ```
   It prints per-seed results, then a mean (std) summary, then `Done`.

## Outputs (`results\`)

| File | Contents |
|---|---|
| `summary_mean_std.csv` | **Main table**: mean and sample std over seeds 42/43/44 for each procedure × attack |
| `results_per_seed.csv` | Individual results for every seed |
| `fig_roc_curves.png` | Attack ROC curves (both attacks, both procedures, all seeds) |
| `fig_learning_curves.png` | Target train/validation loss curves, fixed vs early stopping |
| `curve_target_*.csv` | Per-epoch loss/accuracy for every target model |
| `splits_*_seed*.csv` | Record IDs in every pool and every shadow split (reproducibility, data isolation) |
| `frozen_settings.json` | All fixed settings |

## Protocol

- **Data.** Deduplicate on pixels (0 duplicates found). Stratified, disjoint pools: target train 100, target val 100, target test 100, shadow 1,200. The shadow pool is split into dev 900 and attack-val 300.
- **Models.** sklearn `MLPClassifier(64, 32)`, Adam, lr 1e-3, batch 32. A `StandardScaler` is fit on each model's own training members only.
  - *Fixed:* 600 epochs.
  - *Early stopping:* validation loss is monitored each epoch with patience 10, and the best checkpoint is restored.
- **Shadows.** There are 3 development shadows, each with 100 train / 100 val / 100 non-member samples drawn from the dev pool (reuse across shadows is allowed). One calibration shadow is trained on the 300 attack-val samples. Every shadow uses the same training procedure as the target it attacks.
- **Attack 1, loss threshold.** Score = −CE loss. The threshold maximizes TPR − FPR on calibration-shadow records and is then frozen.
- **Attack 2, shadow model.** Features are p(true class), loss, entropy, max probability, correctness and a one-hot class. The classifier is logistic regression trained on the dev-shadow records (600). C ∈ {0.01, 0.1, 1, 10} and the threshold are chosen on calibration records.
- **Attack test.** 100 target members (target train) vs 100 non-members (target test). Target val is excluded. Target labels are never used for training or tuning an attack.
- **Metrics.** ROC-AUC; TPR@5% FPR (largest empirical TPR with FPR ≤ 0.05, no interpolation); TPR/FPR at the frozen threshold; target train/test accuracy; epochs.
