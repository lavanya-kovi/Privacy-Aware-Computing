# Project 4 — Data Reconstruction from Ten Model Updates, with Differential Privacy

Recover private 8×8 Digits images from the 11 released parameter states of a
softmax classifier trained for 10 SGD steps on one private batch. Then measure
how clipping and DP noise (ε = 16, 4, 1; δ = 1e-5) stop the attack.

## Step-by-step execution (Windows, Anaconda Prompt)

1. Put this folder in `Downloads\PAC Projects\p4 dp reconstruction`.
2. Open Anaconda Prompt:
   ```
   cd "%USERPROFILE%\Downloads\PAC Projects\p4 dp reconstruction"
   conda activate privacy_projects
   ```
3. Run everything (about 2–5 minutes). `--root` points to the course's `04_dp_reconstruction` folder:
   ```
   python project4.py --root "%USERPROFILE%\Downloads\student_projects\04_dp_reconstruction" --out results
   ```
   It prints Steps 1–4 and finishes with `Done`.

## Outputs (`results\`)

| File | Contents |
|---|---|
| `test_reconstructions\prior\seed4X\batchB_eps_4.npz` | **Submit**: 9 files, key `images`, shape (trials, B, 64), values in [0, 1] |
| `test_reconstructions\plain\...`, `\public_mean\...` | The same for the other two methods (for comparison) |
| `validation_summary_mean_std.csv` | **Main table**: MSE and PSNR (mean, std over seeds 42/43/44) per batch × defense × method |
| `validation_per_seed.csv`, `validation_per_image.csv` | Individual seed and image results |
| `utility_public_calibration_acc_by_step.csv` | Model accuracy on public calibration images after steps 0–10 |
| `tuning_prior_factor.csv`, `frozen_settings.json` | Prior-strength tuning (public validation only) and frozen settings |
| `fig_mse_by_defense.png` | MSE vs defense strength, per batch size and method |
| `fig_examples_B1.png` | Original / plain / prior / public-mean reconstructions for each defense |
| `fig_convergence.png` | Optimization objective vs L-BFGS iteration |

## Method

- **Observed updates.** g̃ₜ = (θₜ − θₜ₊₁) / 0.1 for each of the 10 steps (not the endpoint difference).
- **Gradient model.** For image x with label y: e = softmax(Wx + b) − onehot(y), ∇W = e xᵀ, ∇b = e. Each example's 650-dimensional gradient is clipped to norm C when clipping is on, and the batch gradient is the mean.
- **Plain gradient matching.** Minimize Σₜ ½‖G(X; θₜ) − g̃ₜ‖² over images X ∈ [0, 1]^(B×64), with the observed θₜ as fixed inputs. Uses L-BFGS-B with an **exact analytic gradient, including the clipping term** (verified against finite differences, relative error ~1e-10).
- **Prior attack.** Adds `factor · max(σ², 1e-4) · ½ Σ (x − μ_y)² / var_y` using class-conditional pixel means and variances from the 800 public images. factor = 1 is the Bayes MAP weighting. The factor is chosen from {0.03 … 10} on even-indexed public-validation trials only, then frozen.
- **Public-mean baseline.** Outputs the public class-mean image for each known label.
- **Initializations.** Class mean (prior) or 0.5 (plain), plus 2 random starts. For B = 1 with no noise, the exact init ∇W[y] / ∇b[y] is used. The restart is selected by lowest attack objective, never by ground truth.
- **Evaluation.** Odd-indexed (held-out) public-validation trials; MSE and PSNR = 10·log₁₀(1/MSE) after label-constrained Hungarian alignment; optimizer seeds 42/43/44.

**Rules followed:** only `public.npz` and the validation files are used. Test trajectories are attacked one trial at a time with frozen settings and are never combined. The full Digits/MIA data is not used.
