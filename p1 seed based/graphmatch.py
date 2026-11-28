"""Project 1: Seed-based graph de-anonymization.

Core library: loading instances, structural features, seed-based
similarity with iterative propagation, one-to-one assignment (Hungarian),
confidence-based rejection, and evaluation metrics.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def load_instance(path):
    """Load one graph pair. Returns a dict with adjacency matrices and maps.

    Node ids are mapped to row indices 0..n-1 *separately* in A and B; we
    never compare raw identifier values across the two graphs.
    """
    path = Path(path)
    nodes_a = pd.read_csv(path / "nodes_a.csv")["node_id"].to_numpy()
    nodes_b = pd.read_csv(path / "nodes_b.csv")["node_id"].to_numpy()
    idx_a = {v: i for i, v in enumerate(nodes_a)}
    idx_b = {v: i for i, v in enumerate(nodes_b)}

    def adj(edges_file, idx, n):
        e = pd.read_csv(edges_file)
        M = np.zeros((n, n), dtype=np.float32)
        s = e["source"].map(idx).to_numpy()
        t = e["target"].map(idx).to_numpy()
        M[s, t] = 1.0
        M[t, s] = 1.0
        np.fill_diagonal(M, 0.0)
        return M

    inst = {
        "name": path.name,
        "path": path,
        "meta": json.loads((path / "metadata.json").read_text()),
        "nodes_a": nodes_a,
        "nodes_b": nodes_b,
        "idx_a": idx_a,
        "idx_b": idx_b,
        "A": adj(path / "edges_a.csv", idx_a, len(nodes_a)),
        "B": adj(path / "edges_b.csv", idx_b, len(nodes_b)),
    }
    gt = path / "ground_truth.csv"
    inst["truth"] = pd.read_csv(gt) if gt.exists() else None
    return inst


def load_seeds(inst, strategy, pct):
    """strategy in {'random','degree'}, pct in {'01','05','10'} -> index arrays."""
    df = pd.read_csv(inst["path"] / f"seeds_{strategy}_{pct}.csv")
    sa = df["node_a"].map(inst["idx_a"]).to_numpy()
    sb = df["node_b"].map(inst["idx_b"]).to_numpy()
    return sa, sb


# ----------------------------------------------------------------------
# Structural features (no seeds needed)
# ----------------------------------------------------------------------
def structural_features(M):
    """Degree, mean neighbour degree, clustering coefficient, 2-hop size.

    Computed with matrix algebra so 1,000-node graphs take milliseconds.
    """
    deg = M.sum(1)
    safe = np.maximum(deg, 1)
    mean_nbr_deg = (M @ deg) / safe
    tri = np.einsum("ij,ji->i", M @ M, M) / 2.0          # triangles per node
    possible = deg * (deg - 1) / 2.0
    clustering = np.divide(tri, possible, out=np.zeros_like(tri), where=possible > 0)
    two_hop = ((M @ M + M) > 0).sum(1) - 1                # nodes within 2 hops
    F = np.column_stack([np.log1p(deg), np.log1p(mean_nbr_deg),
                         clustering, np.log1p(np.maximum(two_hop, 0))])
    return F


def feature_similarity(FA, FB):
    """Negative standardized Euclidean distance between A-rows and B-rows."""
    F = np.vstack([FA, FB])
    mu, sd = F.mean(0), F.std(0) + 1e-9
    ZA, ZB = (FA - mu) / sd, (FB - mu) / sd
    d2 = (ZA ** 2).sum(1)[:, None] + (ZB ** 2).sum(1)[None, :] - 2 * ZA @ ZB.T
    return -np.sqrt(np.maximum(d2, 0))


# ----------------------------------------------------------------------
# Assignment helpers
# ----------------------------------------------------------------------
def hungarian(S, fixed_a, fixed_b):
    """One-to-one assignment maximizing S over non-fixed nodes.

    Fixed pairs (seeds / anchors) are kept and removed from the problem.
    Returns full mapping array m (m[i] = j) and per-node score.
    """
    n = S.shape[0]
    m = -np.ones(n, dtype=int)
    m[fixed_a] = fixed_b
    free_a = np.setdiff1d(np.arange(n), fixed_a)
    free_b = np.setdiff1d(np.arange(S.shape[1]), fixed_b)
    if len(free_a):
        sub = S[np.ix_(free_a, free_b)]
        r, c = linear_sum_assignment(sub, maximize=True)
        m[free_a[r]] = free_b[c]
    return m


def margin_confidence(S, m, free_a):
    """Confidence = chosen score minus the best alternative in the row.

    A large margin means the node's evidence clearly points to one partner.
    """
    conf = np.full(S.shape[0], np.inf)
    for i in free_a:
        row = S[i]
        chosen = row[m[i]]
        if row.size > 1:
            other = np.partition(row, -2)[-2:]          # two largest
            best_alt = other[0] if other[1] == chosen else other[1]
        else:
            best_alt = 0.0
        conf[i] = chosen - best_alt
    return conf


# ----------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------
def match_baseline(inst, seeds_a, seeds_b):
    """Structural-feature matching. Seeds are kept fixed but not used as evidence."""
    S = feature_similarity(structural_features(inst["A"]), structural_features(inst["B"]))
    m = hungarian(S, seeds_a, seeds_b)
    free = np.setdiff1d(np.arange(len(m)), seeds_a)
    return m, margin_confidence(S, m, free), S


def seed_similarity(A, B, anc_a, anc_b, deg_a, deg_b):
    """Count of shared matched neighbours: |N(i) ∩ anchors| mapped into N(j).

    W[i, j] = sum_k A[i, anc_a[k]] * B[j, anc_b[k]]
    Normalized by sqrt(deg_i * deg_j) so high-degree nodes do not win by default.
    """
    W = A[:, anc_a] @ B[:, anc_b].T
    norm = np.sqrt(np.outer(np.maximum(deg_a, 1), np.maximum(deg_b, 1)))
    return W, W / norm


def match_seeded(inst, seeds_a, seeds_b, n_iter=6, grow=0.25, beta=0.05):
    """Seed propagation with iterative Hungarian refinement.

    1. Start anchors = supplied seeds.
    2. Similarity = normalized count of anchor-neighbour agreements
       + beta * structural-feature similarity (tie breaker).
    3. Hungarian on all non-seed nodes.
    4. Promote the most confident fraction of new matches to anchors and repeat;
       anchor set grows like a percolation process.
    Seeds are never changed; promoted anchors are re-decided each round.
    """
    A, B = inst["A"], inst["B"]
    deg_a, deg_b = A.sum(1), B.sum(1)
    struct = feature_similarity(structural_features(A), structural_features(B))
    struct = (struct - struct.mean()) / (struct.std() + 1e-9)

    n = A.shape[0]
    free = np.setdiff1d(np.arange(n), seeds_a)
    anc_a, anc_b = seeds_a.copy(), seeds_b.copy()
    for it in range(n_iter):
        W, Wn = seed_similarity(A, B, anc_a, anc_b, deg_a, deg_b)
        S = Wn + beta * struct
        m = hungarian(S, seeds_a, seeds_b)
        conf = margin_confidence(S, m, free)
        # promote top `k` confident free nodes (k grows each round)
        k = int(min(len(free), np.ceil(len(free) * grow * (it + 1))))
        top = free[np.argsort(-conf[free])[:k]]
        anc_a = np.concatenate([seeds_a, top])
        anc_b = np.concatenate([seeds_b, m[top]])
    # final pass with the largest anchor set
    W, Wn = seed_similarity(A, B, anc_a, anc_b, deg_a, deg_b)
    S = Wn + beta * struct
    m = hungarian(S, seeds_a, seeds_b)
    conf = margin_confidence(S, m, free)
    return m, conf, S


# ----------------------------------------------------------------------
# Rejection + output
# ----------------------------------------------------------------------
def apply_rejection(m, conf, seeds_a, tau):
    """Keep seeds always; keep a predicted pair only if confidence >= tau."""
    keep = conf >= tau
    keep[seeds_a] = True
    a = np.where(keep)[0]
    return a, m[a]


def to_dataframe(inst, a_idx, b_idx):
    df = pd.DataFrame({"node_a": inst["nodes_a"][a_idx], "node_b": inst["nodes_b"][b_idx]})
    assert df["node_a"].is_unique and df["node_b"].is_unique, "one-to-one violated"
    return df


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def evaluate(inst, a_idx, b_idx, seeds_a):
    """Precision, recall, F1, coverage, and recall on unseeded nodes."""
    truth = inst["truth"]
    t = np.full(len(inst["nodes_a"]), -1)
    t[truth["node_a"].map(inst["idx_a"]).to_numpy()] = truth["node_b"].map(inst["idx_b"]).to_numpy()
    n = len(t)
    correct = (t[a_idx] == b_idx)
    n_pred, n_corr = len(a_idx), int(correct.sum())
    precision = n_corr / n_pred if n_pred else 0.0
    recall = n_corr / n
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    seed_set = set(seeds_a.tolist())
    unseeded = np.array([a not in seed_set for a in a_idx], dtype=bool)
    unseeded_recall = (correct & unseeded).sum() / (n - len(seed_set))
    return {"precision": precision, "recall": recall, "f1": f1,
            "coverage": n_pred / n, "unseeded_recall": unseeded_recall}
