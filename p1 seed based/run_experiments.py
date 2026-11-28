"""Run the full Project 1 pipeline.

Steps
  1. tune   : grid-search hyperparameters on TRAIN (all 6 seed configs)
  2. thresh : choose rejection threshold tau on TRAIN+VAL margins
  3. eval   : report Train and Validation metrics (baseline, seeded w/o
              propagation, full seeded method) per seed configuration
  4. predict: freeze settings, write Test predictions for every instance x config

Usage:  python run_experiments.py --data <path to student/seed_based> --out results
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from graphmatch import (apply_rejection, evaluate, load_instance, load_seeds,
                        match_baseline, match_seeded, to_dataframe)

CONFIGS = [(s, p) for s in ("random", "degree") for p in ("01", "05", "10")]


def instances(root, split):
    return [load_instance(p) for p in sorted((Path(root) / split).iterdir()) if p.is_dir()]


def run_method(method, inst, sa, sb, params):
    if method == "baseline":
        return match_baseline(inst, sa, sb)
    if method == "seeded_noprop":
        return match_seeded(inst, sa, sb, n_iter=0, beta=params["beta"])
    return match_seeded(inst, sa, sb, **params)


def tune(train, grid):
    """Mean F1 over all train instances and the 6 seed configs, no rejection."""
    rows = []
    for n_iter, grow, beta in grid:
        params = dict(n_iter=n_iter, grow=grow, beta=beta)
        f1s = []
        for inst in train:
            for strat, pct in CONFIGS:
                sa, sb = load_seeds(inst, strat, pct)
                m, conf, _ = match_seeded(inst, sa, sb, **params)
                f1s.append(evaluate(inst, np.arange(len(m)), m, sa)["f1"])
        rows.append({**params, "mean_f1": float(np.mean(f1s))})
        print("  tune", params, "F1=%.4f" % rows[-1]["mean_f1"], flush=True)
    return pd.DataFrame(rows)


def choose_tau(insts, params):
    """Pick tau maximizing macro F1 on the given (Train/Val) instances."""
    cache = []
    for inst in insts:
        for strat, pct in CONFIGS:
            sa, sb = load_seeds(inst, strat, pct)
            m, conf, _ = match_seeded(inst, sa, sb, **params)
            cache.append((inst, sa, m, conf))
    finite = np.concatenate([c[3][np.isfinite(c[3])] for c in cache])
    candidates = np.unique(np.quantile(finite, np.linspace(0, 0.5, 26)))
    candidates = np.concatenate([[-np.inf], candidates])
    best = (-1, -np.inf)
    curve = []
    for tau in candidates:
        f1 = np.mean([evaluate(inst, *apply_rejection(m, conf, sa, tau), sa)["f1"]
                      for inst, sa, m, conf in cache])
        curve.append({"tau": float(tau), "macro_f1": float(f1)})
        if f1 > best[0]:
            best = (f1, tau)
    return float(best[1]), pd.DataFrame(curve)


def evaluate_split(insts, split, params, tau):
    rows = []
    for inst in insts:
        meta = inst["meta"]
        for strat, pct in CONFIGS:
            sa, sb = load_seeds(inst, strat, pct)
            for method in ("baseline", "seeded_noprop", "seeded_prop"):
                t0 = time.time()
                m, conf, _ = run_method(method, inst, sa, sb, params)
                runtime = time.time() - t0
                t = tau if method == "seeded_prop" else -np.inf
                a, b = apply_rejection(m, conf, sa, t)
                r = evaluate(inst, a, b, sa)
                rows.append({"split": split, "instance": inst["name"],
                             "family": meta["family"], "difficulty": meta["difficulty"],
                             "n": meta["n_a"], "seed_strategy": strat, "seed_pct": int(pct),
                             "method": method, "runtime_s": runtime, **r})
    return pd.DataFrame(rows)


def predict_test(test, params, tau, out_dir):
    out_dir = Path(out_dir)
    for inst in test:
        for strat, pct in CONFIGS:
            sa, sb = load_seeds(inst, strat, pct)       # ONLY this config's seed file
            m, conf, _ = match_seeded(inst, sa, sb, **params)
            a, b = apply_rejection(m, conf, sa, tau)
            df = to_dataframe(inst, a, b)
            d = out_dir / inst["name"] / f"{strat}_{pct}"
            d.mkdir(parents=True, exist_ok=True)
            df.to_csv(d / "predictions.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    print("Loading data ...")
    train, val, test = (instances(args.data, s) for s in ("train", "val", "test"))
    print(f"  train={len(train)} val={len(val)} test={len(test)}")

    print("Step 1: tuning on Train")
    grid = list(itertools.product([0, 3, 6], [0.15, 0.3], [0.0, 0.05, 0.2]))
    grid = [g for g in grid if not (g[0] == 0 and g[1] != 0.15)]   # grow irrelevant if n_iter=0
    tune_df = tune(train, grid)
    tune_df.to_csv(out / "tuning_train.csv", index=False)
    best = tune_df.sort_values("mean_f1", ascending=False).iloc[0]
    params = dict(n_iter=int(best.n_iter), grow=float(best.grow), beta=float(best.beta))
    print("  selected", params)

    print("Step 2: rejection threshold on Train+Val")
    tau, curve = choose_tau(train + val, params)
    curve.to_csv(out / "tau_curve.csv", index=False)
    print("  tau =", tau)

    frozen = {"params": params, "tau": tau}
    (out / "frozen_settings.json").write_text(json.dumps(frozen, indent=2))

    print("Step 3: evaluating Train and Validation")
    res = pd.concat([evaluate_split(train, "train", params, tau),
                     evaluate_split(val, "val", params, tau)])
    res.to_csv(out / "metrics_per_instance.csv", index=False)
    summary = (res.groupby(["split", "method", "seed_strategy", "seed_pct"])
               [["precision", "recall", "f1", "coverage", "unseeded_recall", "runtime_s"]]
               .mean().round(4))
    summary.to_csv(out / "summary_by_config.csv")
    fam = (res[res.seed_pct == 5].groupby(["split", "method", "family", "difficulty"])
           [["f1", "unseeded_recall"]].mean().round(4))
    fam.to_csv(out / "summary_by_family_5pct.csv")
    print(summary.loc["val"])

    print("Step 4: writing frozen Test predictions")
    predict_test(test, params, tau, out / "test_predictions")
    print("Done ->", out.resolve())


if __name__ == "__main__":
    main()
