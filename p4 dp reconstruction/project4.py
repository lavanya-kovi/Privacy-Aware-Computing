"""Project 4 - Image reconstruction from ten consecutive (DP) model updates.

Model: softmax linear classifier, theta = [W (10x64, row-major), b (10)].
For one example x with label y:  e = softmax(Wx+b) - onehot(y)
    grad_W = e x^T,   grad_b = e
Training step (released): theta_{t+1} = theta_t - lr * ( mean_i clip(g_i) + noise )
Attacker recovers each update  g~_t = (theta_t - theta_{t+1}) / lr,  t = 0..9.

Attacks
  public_mean : output the public class-mean image (ignores the updates).
  plain       : min_X  sum_t 0.5 * || G(X; theta_t) - g~_t ||^2
  prior       : plain + factor * sigma_eff^2 * 0.5 * sum_i (x_i - mu_y)^2 / var_y
                (Gaussian MAP: Bayes-optimal weighting is factor = 1)
Optimization: L-BFGS-B with box [0,1] and an exact analytic gradient (incl.
the per-example clipping). B = 1 with no noise: the W/b ratio gives an exact init.

Run
  python project4.py --root <path to 04_dp_reconstruction> --out results
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize

SEEDS = [42, 43, 44]
SCENARIOS = ["non_private", "clip_only", "eps_16", "eps_4", "eps_1"]
BATCHES = [1, 2, 4]
FACTORS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
SIGMA2_FLOOR = 1e-4      # keeps a (weak) prior active when sigma = 0
N_RANDOM_RESTARTS = 2


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_npz(path):
    d = np.load(path)
    out = {k: d[k] for k in d.files}
    for k in ("lr", "clip", "epsilon_total", "sigma_per_step"):
        out[k] = float(out[k])
    return out


def public_prior(root):
    p = np.load(Path(root) / "public.npz")
    X, y = p["images"], p["labels"]
    mu = np.stack([X[y == c].mean(0) for c in range(10)])
    var = np.stack([X[y == c].var(0) for c in range(10)]) + 1e-2   # floor: avoid zero-variance pixels
    return mu, var


def split_theta(states):
    """states (11, 650) -> W (11,10,64), b (11,10)."""
    return states[:, :640].reshape(-1, 10, 64), states[:, 640:]


def observed_updates(states, lr):
    """g~_t = (theta_t - theta_{t+1}) / lr for t = 0..9 (NOT the endpoint difference)."""
    return (states[:-1] - states[1:]) / lr          # (10, 650)


# ----------------------------------------------------------------------
# Gradient model and its derivative w.r.t. the candidate images
# ----------------------------------------------------------------------
def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def batch_gradients(X, y, W, b, clip):
    """Per-step batch gradient for candidate images X (B,64) at all 10 thetas.

    Returns G (T,650) and the per-example pieces needed for backprop.
    """
    B = X.shape[0]
    Y = np.eye(10)[y]                                         # (B,10)
    P = softmax(np.einsum("tkd,bd->tbk", W, X) + b[:, None, :])   # (T,B,10)
    E = P - Y[None]                                           # (T,B,10)
    xn2 = (X ** 2).sum(1) + 1.0                               # (B,)
    en2 = (E ** 2).sum(-1)                                    # (T,B)
    norm = np.sqrt(en2 * xn2[None])                           # ||g_i|| per step/example
    if np.isnan(clip):
        c = np.ones_like(norm)
    else:
        c = np.minimum(1.0, clip / np.maximum(norm, 1e-12))
    GW = np.einsum("tb,tbk,bd->tkd", c, E, X) / B             # (T,10,64)
    Gb = np.einsum("tb,tbk->tk", c, E) / B                    # (T,10)
    G = np.concatenate([GW.reshape(len(W), -1), Gb], axis=1)  # (T,650)
    return G, (P, E, c, norm, xn2, en2)


def match_loss_and_grad(X, y, W, b, g_obs, clip):
    """L = sum_t 0.5 ||G_t(X) - g~_t||^2 and dL/dX (exact)."""
    B = X.shape[0]
    G, (P, E, c, norm, xn2, en2) = batch_gradients(X, y, W, b, clip)
    R = G - g_obs                                             # (T,650)
    L = 0.5 * (R ** 2).sum()
    RW, Rb = R[:, :640].reshape(-1, 10, 64), R[:, 640:]
    # f_i = <R_W, e_i x_i^T> + <R_b, e_i>;  df/dx = R_W^T e + W^T S (R_W x + R_b),  S = diag(p) - pp^T
    u = np.einsum("tkd,bd->tbk", RW, X) + Rb[:, None, :]      # (T,B,10) = R_W x + R_b
    Su = P * u - P * (P * u).sum(-1, keepdims=True)           # S u
    df = np.einsum("tkd,tbk->tbd", RW, E) + np.einsum("tkd,tbk->tbd", W, Su)
    f = (E * u).sum(-1)                                       # (T,B)
    grad = c[..., None] * df
    if not np.isnan(clip):
        clipped = norm > clip                                 # c = C/n there
        SE = P * E - P * (P * E).sum(-1, keepdims=True)       # S e
        dn = (xn2[None, :, None] * np.einsum("tkd,tbk->tbd", W, SE)
              + en2[..., None] * X[None]) / np.maximum(norm, 1e-12)[..., None]
        dc = -(clip / np.maximum(norm, 1e-12) ** 2)[..., None] * dn
        grad = grad + np.where(clipped[..., None], f[..., None] * dc, 0.0)
    return L, grad.sum(0) / B


# ----------------------------------------------------------------------
# Attacks
# ----------------------------------------------------------------------
def reconstruct(states, labels, lr, clip, sigma, mu, var, method, factor, rng, maxiter=300):
    W, b = split_theta(states)
    W, b = W[:-1], b[:-1]                     # theta_0..theta_9 evaluate g_0..g_9
    g_obs = observed_updates(states, lr)
    B = len(labels)
    if method == "public_mean":
        return mu[labels].copy(), None
    lam = 0.0 if method == "plain" else factor * max(sigma ** 2, SIGMA2_FLOOR)
    M, V = mu[labels], var[labels]

    def obj(flat):
        X = flat.reshape(B, 64)
        L, g = match_loss_and_grad(X, labels, W, b, g_obs, clip)
        if lam > 0:
            D = (X - M) / V
            L += lam * 0.5 * ((X - M) * D).sum()
            g = g + lam * D
        return L, g.ravel()

    inits = []
    if B == 1 and sigma == 0:                 # exact analytic start: grad_W[y] / grad_b[y]
        y = labels[0]
        gw, gb = g_obs[0, :640].reshape(10, 64), g_obs[0, 640:]
        inits.append(np.clip(gw[y] / gb[y], 0, 1)[None])
    if method == "prior":
        inits.append(M.copy())
    else:
        inits.append(np.full((B, 64), 0.5))
    for _ in range(N_RANDOM_RESTARTS):
        inits.append(rng.uniform(0, 1, (B, 64)))

    best, trace = None, None
    for X0 in inits:
        hist = []
        r = minimize(obj, X0.ravel(), jac=True, method="L-BFGS-B", bounds=[(0, 1)] * (B * 64),
                     options={"maxiter": maxiter}, callback=lambda xk: hist.append(obj(xk)[0]))
        if best is None or r.fun < best.fun:          # select restart by objective only (no truth)
            best, trace = r, hist
    return best.x.reshape(B, 64), trace


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def aligned_mse(rec, orig, labels):
    """Per-image MSE after label-constrained Hungarian alignment within the batch."""
    B = len(labels)
    cost = ((rec[:, None, :] - orig[None, :, :]) ** 2).mean(-1)
    cost = cost + 1e9 * (labels[:, None] != labels[None, :])
    r, c = linear_sum_assignment(cost)
    return cost[r, c]


def psnr(mse):
    return 10 * np.log10(1.0 / np.maximum(mse, 1e-12))


def utility_curve(states, X_eval, y_eval):
    W, b = split_theta(states)
    return [float((np.argmax(X_eval @ W[t].T + b[t], 1) == y_eval).mean()) for t in range(len(W))]


# ----------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------
def run_file(d, mu, var, method, factor, seed, trials=None, keep_traces=False):
    rng = np.random.default_rng(seed)
    idx = range(len(d["states"])) if trials is None else trials
    recs, mses, traces = [], [], []
    for i in idx:
        rec, tr = reconstruct(d["states"][i], d["labels"][i], d["lr"], d["clip"], d["sigma_per_step"],
                              mu, var, method, factor, rng)
        recs.append(rec)
        if "originals" in d:
            mses.append(aligned_mse(rec, d["originals"][i], d["labels"][i]))
        if keep_traces and tr:
            traces.append(tr)
    return np.array(recs), (np.concatenate(mses) if mses else None), traces


def tune_factors(root, mu, var):
    """Choose the prior factor per (batch, scenario) on EVEN validation trials only."""
    rows = []
    for B in BATCHES:
        for sc in SCENARIOS:
            d = load_npz(Path(root) / "validation" / f"batch{B}_{sc}.npz")
            even = list(range(0, len(d["states"]), 2))
            for f in FACTORS:
                _, mse, _ = run_file(d, mu, var, "prior", f, seed=0, trials=even)
                rows.append({"batch": B, "scenario": sc, "factor": f, "tune_mse": float(mse.mean())})
            best = min((r for r in rows if r["batch"] == B and r["scenario"] == sc), key=lambda r: r["tune_mse"])
            print(f"  B={B} {sc:11s} factor={best['factor']}  (tuning MSE {best['tune_mse']:.4f})", flush=True)
    return pd.DataFrame(rows)


def make_figures(root, mu, var, factors, val_df, traces, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) MSE vs scenario per batch size and method
    s = val_df.groupby(["batch", "scenario", "method"])["mse"].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, B in zip(axes, BATCHES):
        for m, lab in [("plain", "Plain gradient matching"), ("prior", "Gradient matching + prior"),
                       ("public_mean", "Public class mean")]:
            v = s[(s.batch == B) & (s.method == m)].set_index("scenario").loc[SCENARIOS]["mse"].clip(lower=1.5e-6)
            ax.plot(range(len(SCENARIOS)), v.values, "o-", label=lab, lw=2)
        ax.set_xticks(range(len(SCENARIOS))); ax.set_xticklabels(["none", "clip", "ε=16", "ε=4", "ε=1"])
        ax.set_title(f"Batch size {B}"); ax.set_yscale("log"); ax.set_ylim(1e-6, 1); ax.grid(alpha=.3)
        ax.set_xlabel("Defense (left = weakest)")
    axes[0].set_ylabel("Reconstruction MSE (log; floor = exact recovery)"); axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / "fig_mse_by_defense.png", dpi=200); plt.close()

    # 2) Example reconstructions (B=1, held-out trial 1)
    fig, axes = plt.subplots(len(SCENARIOS), 4, figsize=(5.2, 1.4 * len(SCENARIOS)))
    for r, sc in enumerate(SCENARIOS):
        d = load_npz(Path(root) / "validation" / f"batch1_{sc}.npz")
        rng = np.random.default_rng(42)
        imgs = [d["originals"][1, 0]]
        for m in ("plain", "prior", "public_mean"):
            rec, _ = reconstruct(d["states"][1], d["labels"][1], d["lr"], d["clip"], d["sigma_per_step"],
                                 mu, var, m, factors[(1, sc)], rng)
            imgs.append(rec[0])
        for c, (im, t) in enumerate(zip(imgs, ["Original", "Plain", "Prior", "Public mean"])):
            axes[r, c].imshow(im.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(t, fontsize=8)
        axes[r, 0].set_ylabel({"non_private": "none", "clip_only": "clip", "eps_16": "ε=16",
                               "eps_4": "ε=4", "eps_1": "ε=1"}[sc], fontsize=8)
    plt.suptitle("Public validation example (B=1)", fontsize=9)
    plt.tight_layout(); plt.savefig(out / "fig_examples_B1.png", dpi=200); plt.close()

    # 3) Convergence traces
    fig, ax = plt.subplots(figsize=(6, 4))
    for (B, sc, m), tr in traces.items():
        if tr:
            ax.plot(np.array(tr[0]) / max(tr[0][0], 1e-12), label=f"B={B} {sc} {m}")
    ax.set_yscale("log"); ax.set_xlabel("L-BFGS iteration"); ax.set_ylabel("Objective / initial")
    ax.set_title("Optimization behavior (first held-out trial)"); ax.grid(alpha=.3); ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(out / "fig_convergence.png", dpi=200); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to the 04_dp_reconstruction folder")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(exist_ok=True)
    mu, var = public_prior(root)
    p = np.load(root / "public.npz")
    Xcal, ycal = p["calibration_images"], p["calibration_labels"]

    print("Step 1: tuning the prior factor on EVEN public-validation trials")
    t0 = time.time()
    tune_df = tune_factors(root, mu, var)
    tune_df.to_csv(out / "tuning_prior_factor.csv", index=False)
    best = tune_df.loc[tune_df.groupby(["batch", "scenario"])["tune_mse"].idxmin()]
    factors = {(int(r.batch), r.scenario): float(r.factor) for r in best.itertuples()}
    frozen = {"prior_factor": {f"batch{B}_{sc}": f for (B, sc), f in factors.items()},
              "sigma2_floor": SIGMA2_FLOOR, "optimizer": "L-BFGS-B, box [0,1], maxiter 300",
              "restarts": f"{'class mean (prior) or 0.5 (plain)'} + {N_RANDOM_RESTARTS} random; exact W/b ratio init for B=1, sigma=0",
              "restart_selection": "lowest attack objective (no ground truth)",
              "prior": "class-conditional pixel mean/variance from 800 public images (+0.01 variance floor)",
              "submission_method": "prior"}
    (out / "frozen_settings.json").write_text(json.dumps(frozen, indent=2))
    print(f"  tuning took {time.time() - t0:.0f}s")

    print("Step 2: evaluating on ODD (held-out) public-validation trials, optimizer seeds 42/43/44")
    rows, util_rows, traces = [], [], {}
    for B in BATCHES:
        for sc in SCENARIOS:
            d = load_npz(root / "validation" / f"batch{B}_{sc}.npz")
            odd = list(range(1, len(d["states"]), 2))
            for seed in SEEDS:
                for m in ("plain", "prior", "public_mean"):
                    _, mse, tr = run_file(d, mu, var, m, factors[(B, sc)], seed, trials=odd,
                                          keep_traces=(seed == 42 and B == 1))
                    rows += [{"batch": B, "scenario": sc, "seed": seed, "method": m, "mse": v, "psnr": psnr(v)}
                             for v in mse]
                    if tr:
                        traces[(B, sc, m)] = tr
            for i in range(len(d["states"])):
                u = utility_curve(d["states"][i], Xcal, ycal)
                util_rows += [{"batch": B, "scenario": sc, "trial": i, "step": t, "acc": a} for t, a in enumerate(u)]
            r = pd.DataFrame([x for x in rows if x["batch"] == B and x["scenario"] == sc])
            msg = "  ".join(f"{m}={r[r.method == m].mse.mean():.4f}" for m in ("plain", "prior", "public_mean"))
            print(f"  B={B} {sc:11s} MSE  {msg}", flush=True)
    val = pd.DataFrame(rows)
    val.to_csv(out / "validation_per_image.csv", index=False)
    per_seed = val.groupby(["batch", "scenario", "method", "seed"])[["mse", "psnr"]].mean()
    per_seed.round(5).to_csv(out / "validation_per_seed.csv")
    summ = per_seed.groupby(["batch", "scenario", "method"]).agg(["mean", "std"]).round(5)
    summ.to_csv(out / "validation_summary_mean_std.csv")
    util = pd.DataFrame(util_rows).groupby(["batch", "scenario", "step"])["acc"].mean().unstack("step").round(3)
    util.to_csv(out / "utility_public_calibration_acc_by_step.csv")

    print("Step 3: frozen settings -> hidden Test observations (eps=4)")
    for seed in SEEDS:
        for f in sorted((root / "observations" / f"seed{seed}").glob("*.npz")):
            d = load_npz(f)
            B = d["labels"].shape[1]
            sc = f.stem.split("_", 1)[1]
            for m in ("prior", "plain", "public_mean"):
                rec, _, _ = run_file(d, mu, var, m, factors[(B, sc)], seed)
                rec = np.clip(np.nan_to_num(rec, nan=0.5), 0, 1)
                assert rec.shape == (len(d["states"]), B, 64)
                dest = out / "test_reconstructions" / m / f"seed{seed}"
                dest.mkdir(parents=True, exist_ok=True)
                np.savez(dest / f"{f.stem}.npz", images=rec)
            print(f"  seed{seed}/{f.name}: {len(d['states'])} trials written", flush=True)

    print("Step 4: figures")
    make_figures(root, mu, var, factors, val, traces, out)
    print("Done ->", out.resolve())


if __name__ == "__main__":
    main()
