"""Project 2 - Seed-free Graph De-anonymization (single file).

Methods compared
  degree       : baseline - match by degree only (Hungarian)
  structural   : 4 structural features (degree, mean neighbour degree,
                 clustering, 2-hop size) - same baseline as Project 1
  fingerprint  : neighbour-degree histogram fingerprint (distinguishes nodes
                 with equal degree by *who* their neighbours are)
  refined      : fingerprint match -> most confident pairs become pseudo-seeds
                 -> iterative seed propagation (final method)

Run
  python project2.py --data <path to 02_seed_free/student/seed_free> --out results
  add --quick for a small tuning grid (fast test)
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def load_instance(path):
    """Load a graph pair. Node ids are indexed separately in A and B;
    raw identifier values are never compared across graphs."""
    path = Path(path)
    nodes_a = pd.read_csv(path / "nodes_a.csv")["node_id"].to_numpy()
    nodes_b = pd.read_csv(path / "nodes_b.csv")["node_id"].to_numpy()
    idx_a = {v: i for i, v in enumerate(nodes_a)}
    idx_b = {v: i for i, v in enumerate(nodes_b)}

    def adj(f, idx, n):
        e = pd.read_csv(f)
        M = np.zeros((n, n), dtype=np.float32)
        s, t = e["source"].map(idx).to_numpy(), e["target"].map(idx).to_numpy()
        M[s, t] = 1.0
        M[t, s] = 1.0
        np.fill_diagonal(M, 0.0)
        return M

    inst = {"name": path.name, "path": path,
            "meta": json.loads((path / "metadata.json").read_text()),
            "nodes_a": nodes_a, "nodes_b": nodes_b, "idx_a": idx_a, "idx_b": idx_b,
            "A": adj(path / "edges_a.csv", idx_a, len(nodes_a)),
            "B": adj(path / "edges_b.csv", idx_b, len(nodes_b))}
    gt = path / "ground_truth.csv"
    inst["truth"] = pd.read_csv(gt) if gt.exists() else None
    return inst


def instances(root, split):
    return [load_instance(p) for p in sorted((Path(root) / split).iterdir()) if p.is_dir()]


# ----------------------------------------------------------------------
# Node features (no correspondences used)
# ----------------------------------------------------------------------
def structural_features(M):
    deg = M.sum(1)
    mean_nbr_deg = (M @ deg) / np.maximum(deg, 1)
    tri = np.einsum("ij,ji->i", M @ M, M) / 2.0
    possible = deg * (deg - 1) / 2.0
    clustering = np.divide(tri, possible, out=np.zeros_like(tri), where=possible > 0)
    two_hop = ((M @ M + M) > 0).sum(1) - 1
    return np.column_stack([np.log1p(deg), np.log1p(mean_nbr_deg), clustering,
                            np.log1p(np.maximum(two_hop, 0))])


def zscore_similarity(FA, FB):
    F = np.vstack([FA, FB])
    mu, sd = F.mean(0), F.std(0) + 1e-9
    return -cdist((FA - mu) / sd, (FB - mu) / sd)


def neighbour_degree_histograms(M, max_deg):
    """Row i = histogram of the degrees of i's neighbours (one bin per degree).

    Two nodes with the same degree usually have different neighbour-degree
    multisets, so this separates nodes that degree alone cannot.
    """
    deg = M.sum(1).astype(int)
    onehot = np.zeros((M.shape[0], max_deg + 1), dtype=np.float32)
    onehot[np.arange(M.shape[0]), deg] = 1.0
    return M @ onehot


def fingerprint_similarity(A, B, smooth=1):
    """Negative L1 distance between neighbour-degree histograms.

    `smooth` merges adjacent degree bins so a neighbour whose degree changed
    by +-1 because of a perturbed edge still lands in (nearly) the same bin.
    A small degree-difference penalty is added.
    """
    max_deg = int(max(A.sum(1).max(), B.sum(1).max()))
    HA = neighbour_degree_histograms(A, max_deg)
    HB = neighbour_degree_histograms(B, max_deg)
    if smooth > 0:
        k = np.ones(2 * smooth + 1, dtype=np.float32)
        HA = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, HA)
        HB = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, HB)
    D = cdist(HA, HB, "cityblock")
    deg_gap = np.abs(A.sum(1)[:, None] - B.sum(1)[None, :])
    return -(D + deg_gap)


# ----------------------------------------------------------------------
# Assignment + confidence
# ----------------------------------------------------------------------
def hungarian(S, fixed_a=np.array([], int), fixed_b=np.array([], int)):
    n = S.shape[0]
    m = -np.ones(n, dtype=int)
    m[fixed_a] = fixed_b
    free_a = np.setdiff1d(np.arange(n), fixed_a)
    free_b = np.setdiff1d(np.arange(S.shape[1]), fixed_b)
    if len(free_a):
        r, c = linear_sum_assignment(S[np.ix_(free_a, free_b)], maximize=True)
        m[free_a[r]] = free_b[c]
    return m


def margin_confidence(S, m):
    """Chosen score minus the best *other* score in the row (vectorized)."""
    n = S.shape[0]
    chosen = S[np.arange(n), m]
    top2 = -np.sort(-np.partition(S, -2, axis=1)[:, -2:], axis=1)   # [best, second]
    best_alt = np.where(np.isclose(top2[:, 0], chosen), top2[:, 1], top2[:, 0])
    return chosen - best_alt


def normalise(S):
    return (S - S.mean()) / (S.std() + 1e-9)


# ----------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------
def match_degree(inst, **_):
    dA, dB = inst["A"].sum(1), inst["B"].sum(1)
    S = -np.abs(dA[:, None] - dB[None, :])
    m = hungarian(S)
    return m, margin_confidence(S, m)


def match_structural(inst, **_):
    S = zscore_similarity(structural_features(inst["A"]), structural_features(inst["B"]))
    m = hungarian(S)
    return m, margin_confidence(S, m)


def match_fingerprint(inst, smooth=1, **_):
    S = fingerprint_similarity(inst["A"], inst["B"], smooth)
    m = hungarian(S)
    return m, margin_confidence(S, m)


def match_refined(inst, smooth=1, seed_frac=0.1, n_iter=4, grow=0.25, beta=0.05):
    """Fingerprint match -> pseudo-seeds -> iterative seed propagation.

    1. Fingerprint similarity + Hungarian gives an initial matching.
    2. The `seed_frac` most confident pairs (largest margin) become pseudo-seeds.
    3. Repeated rounds: similarity = normalized count of shared matched
       neighbours (as in Project 1) + beta * fingerprint similarity; Hungarian;
       promote a growing set of confident matches to anchors.
    Pseudo-seeds are NOT fixed: every pair is re-decided each round, so a
    wrong pseudo-seed can be corrected.
    """
    A, B = inst["A"], inst["B"]
    n = A.shape[0]
    deg_a, deg_b = A.sum(1), B.sum(1)
    F = normalise(fingerprint_similarity(A, B, smooth))
    m = hungarian(F)
    conf = margin_confidence(F, m)
    top = np.argsort(-conf)[:max(2, int(seed_frac * n))]
    norm = np.sqrt(np.outer(np.maximum(deg_a, 1), np.maximum(deg_b, 1)))
    S = F
    for it in range(n_iter):
        W = (A[:, top] @ B[:, m[top]].T) / norm
        S = normalise(W) + beta * F
        m = hungarian(S)
        conf = margin_confidence(S, m)
        k = int(min(n, np.ceil(n * min(1.0, seed_frac + grow * (it + 1)))))
        top = np.argsort(-conf)[:k]
    return m, conf


METHODS = {"degree": match_degree, "structural": match_structural,
           "fingerprint": match_fingerprint, "refined": match_refined}


# ----------------------------------------------------------------------
# Rejection, output, metrics
# ----------------------------------------------------------------------
def apply_rejection(m, conf, tau):
    a = np.where(conf >= tau)[0]
    return a, m[a]


def to_dataframe(inst, a_idx, b_idx):
    df = pd.DataFrame({"node_a": inst["nodes_a"][a_idx], "node_b": inst["nodes_b"][b_idx]})
    assert df["node_a"].is_unique and df["node_b"].is_unique, "one-to-one violated"
    return df


def evaluate(inst, a_idx, b_idx):
    truth = inst["truth"]
    t = np.full(len(inst["nodes_a"]), -1)
    t[truth["node_a"].map(inst["idx_a"]).to_numpy()] = truth["node_b"].map(inst["idx_b"]).to_numpy()
    n = len(t)
    n_pred, n_corr = len(a_idx), int((t[a_idx] == b_idx).sum())
    p = n_corr / n_pred if n_pred else 0.0
    r = n_corr / n
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "coverage": n_pred / n}


def correct_mask(inst, m):
    truth = inst["truth"]
    t = np.full(len(inst["nodes_a"]), -1)
    t[truth["node_a"].map(inst["idx_a"]).to_numpy()] = truth["node_b"].map(inst["idx_b"]).to_numpy()
    return t == m


# ----------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------
def tune(train, grid):
    rows = []
    for smooth, seed_frac, n_iter, beta in grid:
        params = dict(smooth=smooth, seed_frac=seed_frac, n_iter=n_iter, beta=beta)
        f1 = np.mean([evaluate(i, np.arange(len(m)), m)["f1"]
                      for i in train for m, _ in [match_refined(i, **params)]])
        rows.append({**params, "mean_f1": float(f1)})
        print("  tune", params, "F1=%.4f" % f1, flush=True)
    return pd.DataFrame(rows)


def choose_tau(insts, params):
    cache = [(i, *match_refined(i, **params)) for i in insts]
    finite = np.concatenate([c[2] for c in cache])
    cands = np.concatenate([[-np.inf], np.unique(np.quantile(finite, np.linspace(0, 0.5, 26)))])
    curve = []
    for tau in cands:
        f1 = np.mean([evaluate(i, *apply_rejection(m, c, tau))["f1"] for i, m, c in cache])
        curve.append({"tau": float(tau), "macro_f1": float(f1)})
    curve = pd.DataFrame(curve)
    return float(curve.loc[curve.macro_f1.idxmax(), "tau"]), curve


def evaluate_split(insts, split, params, tau):
    rows, conf_rows = [], []
    for inst in insts:
        meta = inst["meta"]
        for name, fn in METHODS.items():
            t0 = time.time()
            m, conf = fn(inst, **params)
            runtime = time.time() - t0
            t = tau if name == "refined" else -np.inf
            r = evaluate(inst, *apply_rejection(m, conf, t))
            rows.append({"split": split, "instance": inst["name"], "family": meta["family"],
                         "difficulty": meta["difficulty"], "n": meta["n_a"], "method": name,
                         "runtime_s": runtime, **r})
            if name in ("fingerprint", "refined"):
                ok = correct_mask(inst, m)
                conf_rows.append(pd.DataFrame({"split": split, "instance": inst["name"],
                                               "method": name, "confidence": conf, "correct": ok}))
    return pd.DataFrame(rows), pd.concat(conf_rows)


def predict_test(test, params, tau, out_dir):
    for inst in test:
        m, conf = match_refined(inst, **params)
        df = to_dataframe(inst, *apply_rejection(m, conf, tau))
        d = Path(out_dir) / inst["name"]
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / "predictions.csv", index=False)


def make_figures(res, conf, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["degree", "structural", "fingerprint", "refined"]
    labels = ["Degree only", "Structural (4 feats)", "Nbr-degree fingerprint", "Fingerprint + refinement"]
    v = res[res.split == "val"]

    # 1) macro F1 by method and difficulty
    piv = v.pivot_table(index="difficulty", columns="method", values="f1").loc[["easy", "medium", "hard"], order]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(3)
    w = 0.2
    for k, (mname, lab) in enumerate(zip(order, labels)):
        ax.bar(x + (k - 1.5) * w, piv[mname].values, w, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(["easy (300)", "medium (600)", "hard (1000)"])
    ax.set_ylabel("Macro F1 (Validation)"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1)); ax.grid(axis="y", alpha=.3)
    ax.set_title("Seed-free matching: method comparison by difficulty")
    plt.tight_layout(); plt.savefig(out / "fig_methods_by_difficulty.png", dpi=200); plt.close()

    # 2) family x difficulty heatmap for final method
    p = v[v.method == "refined"].pivot_table(index="family", columns="difficulty", values="f1")[["easy", "medium", "hard"]]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    im = ax.imshow(p.values, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(p.columns)
    ax.set_yticks(range(len(p))); ax.set_yticklabels([s.replace("_", " ") for s in p.index])
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            ax.text(j, i, f"{p.values[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Final method F1 (Validation)")
    plt.colorbar(im, fraction=.04); plt.tight_layout(); plt.savefig(out / "fig_family_heatmap.png", dpi=200); plt.close()

    # 3) precision vs confidence (is the margin a useful signal?)
    c = conf[(conf.split == "val")]
    fig, ax = plt.subplots(figsize=(6, 4))
    for mname, lab in [("fingerprint", "Fingerprint"), ("refined", "Fingerprint + refinement")]:
        cc = c[c.method == mname].sort_values("confidence", ascending=False)
        cum = cc["correct"].cumsum().to_numpy() / np.arange(1, len(cc) + 1)
        ax.plot(np.arange(1, len(cc) + 1) / len(cc), cum, label=lab)
    ax.set_xlabel("Fraction of pairs kept (most confident first)")
    ax.set_ylabel("Precision of kept pairs"); ax.set_ylim(0, 1.02); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Confidence vs precision (Validation)")
    plt.tight_layout(); plt.savefig(out / "fig_confidence_precision.png", dpi=200); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)

    print("Loading data ...")
    train, val, test = (instances(args.data, s) for s in ("train", "val", "test"))
    print(f"  train={len(train)} val={len(val)} test={len(test)}")

    print("Step 1: tuning on Train")
    if args.quick:
        grid = [(1, 0.1, 4, 0.05)]
    else:
        grid = list(itertools.product([0, 1], [0.05, 0.1, 0.2], [2, 4], [0.05, 0.2]))
    tune_df = tune(train, grid)
    tune_df.to_csv(out / "tuning_train.csv", index=False)
    b = tune_df.sort_values("mean_f1", ascending=False).iloc[0]
    params = dict(smooth=int(b.smooth), seed_frac=float(b.seed_frac), n_iter=int(b.n_iter), beta=float(b.beta))
    print("  selected", params)

    print("Step 2: rejection threshold on Train+Val")
    tau, curve = choose_tau(train + val, params)
    curve.to_csv(out / "tau_curve.csv", index=False)
    print("  tau =", tau)
    (out / "frozen_settings.json").write_text(json.dumps({"params": params, "tau": tau}, indent=2))

    print("Step 3: evaluating Train and Validation")
    r1, c1 = evaluate_split(train, "train", params, tau)
    r2, c2 = evaluate_split(val, "val", params, tau)
    res, conf = pd.concat([r1, r2]), pd.concat([c1, c2])
    res.to_csv(out / "metrics_per_instance.csv", index=False)
    cols = ["precision", "recall", "f1", "coverage", "runtime_s"]
    overall = res.groupby(["split", "method"])[cols].mean().round(4)
    overall.to_csv(out / "summary_overall.csv")
    res.groupby(["split", "method", "family", "difficulty"])[cols].mean().round(4).to_csv(out / "summary_by_family_difficulty.csv")
    res.groupby(["split", "method", "family"])[cols].mean().round(4).to_csv(out / "summary_by_family.csv")
    res.groupby(["split", "method", "difficulty"])[cols].mean().round(4).to_csv(out / "summary_by_difficulty.csv")
    print(overall)

    print("Step 4: writing frozen Test predictions")
    predict_test(test, params, tau, out / "test_predictions")

    print("Step 5: figures")
    make_figures(res, conf, out)
    print("Done ->", out.resolve())


if __name__ == "__main__":
    main()
