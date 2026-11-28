"""Project 3 - Membership Inference and Early Stopping (single file).

Pipeline per seed (42, 43, 44) and per training procedure (fixed / early stopping):
  1. Deduplicate, then stratified disjoint pools:
       target_train 100 | target_val 100 | target_test 100 | shadow 1200
     shadow -> dev 900 (attack training) + attack_val 300 (calibration)
  2. Target MLP (64, 32): fixed 600 epochs  vs  early stopping (patience 10,
     restore best validation-loss checkpoint).
  3. Three development shadow models (100 train / 100 val / 100 non-members,
     sampled from the dev pool) + one calibration shadow on attack_val,
     trained with the SAME procedure as the target being attacked.
  4. Attack 1 (loss threshold): score = -CE loss, threshold chosen on the
     calibration shadow, then frozen.
     Attack 2 (shadow model): logistic regression on output features, trained
     on dev-shadow records; C and threshold chosen on calibration records.
  5. Attack test: 100 target members (target_train) vs 100 non-members
     (target_test). target_val is excluded (used for model selection).

Run:  python project3.py --data <path to 03_membership_inference/data/digits/digits.csv> --out results
"""
import argparse
import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEEDS = [42, 43, 44]
MAX_EPOCHS = 600
PATIENCE = 10
HIDDEN = (64, 32)
BATCH = 32
LR = 1e-3
CLASSES = np.arange(10)
EPS = 1e-12


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_data(csv):
    df = pd.read_csv(csv)
    pix = [c for c in df.columns if c.startswith("pixel_")]
    before = len(df)
    df = df.drop_duplicates(subset=pix, keep="first").reset_index(drop=True)
    print(f"  loaded {before} rows, {before - len(df)} duplicate images removed")
    return df["record_id"].to_numpy(), df[pix].to_numpy(float), df["income"].to_numpy(int)


def strat_take(idx, y, n, rng):
    """Take a stratified subset of size n from idx; return (taken, rest)."""
    taken, rest = train_test_split(idx, train_size=n, stratify=y[idx],
                                   random_state=int(rng.integers(1 << 31)))
    return np.sort(taken), np.sort(rest)


def make_pools(y, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    t_train, rest = strat_take(idx, y, 100, rng)
    t_val, rest = strat_take(rest, y, 100, rng)
    t_test, rest = strat_take(rest, y, 100, rng)
    shadow, _unused = strat_take(rest, y, 1200, rng)
    dev, att_val = strat_take(shadow, y, 900, rng)
    pools = dict(target_train=t_train, target_val=t_val, target_test=t_test,
                 shadow_dev=dev, attack_val=att_val)
    # sanity: disjointness
    all_ids = np.concatenate([t_train, t_val, t_test, dev, att_val])
    assert len(all_ids) == len(set(all_ids.tolist())), "pools overlap"
    return pools, rng


def three_way(pool, y, rng):
    """Split a pool into 100 train / 100 val / 100 non-member (stratified)."""
    sub, _ = (pool, None) if len(pool) == 300 else strat_take(pool, y, 300, rng)
    tr, rest = strat_take(sub, y, 100, rng)
    va, nm = strat_take(rest, y, 100, rng)
    return tr, va, nm


# ----------------------------------------------------------------------
# Model training
# ----------------------------------------------------------------------
def ce_loss(model, scaler, X, y):
    p = model.predict_proba(scaler.transform(X))
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + EPS)))


def train_mlp(X, y, tr, va, procedure, seed):
    """Train an MLP with per-epoch logging. Preprocessing fit on tr only."""
    scaler = StandardScaler().fit(X[tr])
    Xtr = scaler.transform(X[tr])
    model = MLPClassifier(hidden_layer_sizes=HIDDEN, batch_size=BATCH,
                          learning_rate_init=LR, random_state=seed, shuffle=True)
    curve, best, best_loss, wait = [], None, np.inf, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.partial_fit(Xtr, y[tr], classes=CLASSES)
        tl, vl = ce_loss(model, scaler, X[tr], y[tr]), ce_loss(model, scaler, X[va], y[va])
        curve.append({"epoch": epoch, "train_loss": tl, "val_loss": vl,
                      "train_acc": model.score(Xtr, y[tr]),
                      "val_acc": model.score(scaler.transform(X[va]), y[va])})
        if procedure == "early_stopping":
            if vl < best_loss - 1e-6:
                best_loss, best, wait = vl, copy.deepcopy(model), 0
                best_epoch = epoch
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
    if procedure == "early_stopping":
        model = best
    else:
        best_epoch = MAX_EPOCHS
    return model, scaler, pd.DataFrame(curve), best_epoch


# ----------------------------------------------------------------------
# Attack features
# ----------------------------------------------------------------------
def output_features(model, scaler, X, y):
    p = model.predict_proba(scaler.transform(X))
    p_true = p[np.arange(len(y)), y]
    loss = -np.log(p_true + EPS)
    entropy = -(p * np.log(p + EPS)).sum(1)
    feats = pd.DataFrame({"p_true": p_true, "loss": loss, "entropy": entropy,
                          "max_prob": p.max(1), "correct": (p.argmax(1) == y).astype(float)})
    onehot = pd.get_dummies(pd.Categorical(y, categories=CLASSES), prefix="cls").astype(float)
    return pd.concat([feats, onehot], axis=1)


def attack_records(model, scaler, X, y, members, nonmembers):
    f = pd.concat([output_features(model, scaler, X[members], y[members]),
                   output_features(model, scaler, X[nonmembers], y[nonmembers])], ignore_index=True)
    lab = np.r_[np.ones(len(members)), np.zeros(len(nonmembers))]
    return f, lab


def youden_threshold(labels, scores):
    """Threshold maximizing TPR - FPR on validation records."""
    fpr, tpr, thr = roc_curve(labels, scores, drop_intermediate=False)
    j = np.argmax(tpr - fpr)
    return float(thr[j]) if np.isfinite(thr[j]) else float(np.max(scores))


def tpr_at_fpr(labels, scores, max_fpr=0.05):
    """Largest empirical TPR with FPR <= max_fpr (no interpolation; ties kept together)."""
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return float(tpr[fpr <= max_fpr].max())


def rates_at(labels, scores, thr):
    pred = scores >= thr
    return float(pred[labels == 1].mean()), float(pred[labels == 0].mean())


# ----------------------------------------------------------------------
# One seed x one procedure
# ----------------------------------------------------------------------
def run(X, y, ids, seed, procedure, out):
    pools, rng = make_pools(y, seed)

    # --- target
    target, t_scaler, t_curve, t_epoch = train_mlp(X, y, pools["target_train"], pools["target_val"], procedure, seed)
    t_curve.to_csv(out / f"curve_target_{procedure}_seed{seed}.csv", index=False)
    train_acc = target.score(t_scaler.transform(X[pools["target_train"]]), y[pools["target_train"]])
    test_acc = target.score(t_scaler.transform(X[pools["target_test"]]), y[pools["target_test"]])

    # --- development shadows (may reuse dev samples; never use attack_val)
    split_rows = [{"pool": k, "record_id": int(ids[i])} for k, v in pools.items() for i in v]
    feats, labs = [], []
    for s in range(3):
        tr, va, nm = three_way(pools["shadow_dev"], y, rng)
        m, sc, _, _ = train_mlp(X, y, tr, va, procedure, seed * 100 + s)
        f, l = attack_records(m, sc, X, y, tr, nm)
        feats.append(f); labs.append(l)
        split_rows += [{"pool": f"shadow{s}_{k}", "record_id": int(ids[i])}
                       for k, v in (("train", tr), ("val", va), ("nonmember", nm)) for i in v]
    F_train, L_train = pd.concat(feats, ignore_index=True), np.concatenate(labs)

    # --- calibration shadow on the independent attack_val pool
    tr, va, nm = three_way(pools["attack_val"], y, rng)
    cal, cal_sc, _, _ = train_mlp(X, y, tr, va, procedure, seed * 100 + 99)
    F_val, L_val = attack_records(cal, cal_sc, X, y, tr, nm)
    split_rows += [{"pool": f"calib_{k}", "record_id": int(ids[i])}
                   for k, v in (("train", tr), ("val", va), ("nonmember", nm)) for i in v]
    pd.DataFrame(split_rows).to_csv(out / f"splits_{procedure}_seed{seed}.csv", index=False)

    # --- attack test records: target members vs target-test non-members
    F_test, L_test = attack_records(target, t_scaler, X, y, pools["target_train"], pools["target_test"])

    results, rocs = [], {}
    # Attack 1: loss threshold
    thr = youden_threshold(L_val, -F_val["loss"].to_numpy())
    s_test = -F_test["loss"].to_numpy()
    tpr, fpr = rates_at(L_test, s_test, thr)
    results.append({"attack": "loss_threshold", "threshold": thr, "attack_val_auc": roc_auc_score(L_val, -F_val["loss"]),
                    "auc": roc_auc_score(L_test, s_test), "tpr_at_5fpr": tpr_at_fpr(L_test, s_test),
                    "test_tpr_at_thr": tpr, "test_fpr_at_thr": fpr})
    rocs["loss_threshold"] = roc_curve(L_test, s_test)

    # Attack 2: shadow-model logistic regression; choose C on attack_val AUC
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(F_train, L_train)
        auc_v = roc_auc_score(L_val, clf.predict_proba(F_val)[:, 1])
        if best is None or auc_v > best[0]:
            best = (auc_v, C, clf)
    auc_v, C, clf = best
    thr = youden_threshold(L_val, clf.predict_proba(F_val)[:, 1])
    s_test = clf.predict_proba(F_test)[:, 1]
    tpr, fpr = rates_at(L_test, s_test, thr)
    results.append({"attack": "shadow_lr", "threshold": thr, "C": C, "attack_val_auc": auc_v,
                    "auc": roc_auc_score(L_test, s_test), "tpr_at_5fpr": tpr_at_fpr(L_test, s_test),
                    "test_tpr_at_thr": tpr, "test_fpr_at_thr": fpr})
    rocs["shadow_lr"] = roc_curve(L_test, s_test)

    for r in results:
        r.update(seed=seed, procedure=procedure, target_epochs=t_epoch,
                 target_train_acc=train_acc, target_test_acc=test_acc)
    return results, rocs, t_curve


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def make_figures(all_rocs, curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    colors = {"fixed": "#d62728", "early_stopping": "#1f77b4"}
    for ax, attack in zip(axes, ["loss_threshold", "shadow_lr"]):
        for (proc, seed), r in all_rocs.items():
            fpr, tpr, _ = r[attack]
            ax.plot(fpr, tpr, color=colors[proc], alpha=0.8, lw=1.5,
                    label=f"{proc.replace('_', ' ')} (seed {seed})", ls="-" if seed == 42 else ("--" if seed == 43 else ":"))
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.axvline(0.05, color="gray", lw=0.8, ls="--")
        ax.set_title({"loss_threshold": "Loss-threshold attack", "shadow_lr": "Shadow-model attack"}[attack])
        ax.set_xlabel("False positive rate"); ax.grid(alpha=.3)
    axes[0].set_ylabel("True positive rate"); axes[1].legend(fontsize=7, loc="lower right")
    plt.suptitle("Attack ROC curves on target attack-Test (100 members vs 100 non-members)")
    plt.tight_layout(); plt.savefig(out / "fig_roc_curves.png", dpi=200); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, seed in zip(axes, SEEDS):
        for proc, c in colors.items():
            cv = curves[(proc, seed)]
            ax.plot(cv.epoch, cv.train_loss, color=c, lw=1.5, label=f"{proc.replace('_', ' ')} train")
            ax.plot(cv.epoch, cv.val_loss, color=c, lw=1.5, ls="--", label=f"{proc.replace('_', ' ')} val")
        ax.set_yscale("log"); ax.set_title(f"Target learning curves, seed {seed}")
        ax.set_xlabel("Epoch"); ax.grid(alpha=.3)
    axes[0].set_ylabel("Cross-entropy loss (log scale)"); axes[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out / "fig_learning_curves.png", dpi=200); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to digits.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)

    print("Loading data ...")
    ids, X, y = load_data(args.data)

    settings = {"hidden_layers": HIDDEN, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                "batch_size": BATCH, "learning_rate": LR, "optimizer": "adam", "seeds": SEEDS,
                "pools": {"target_train": 100, "target_val": 100, "target_test": 100,
                          "shadow_dev": 900, "attack_val": 300},
                "n_dev_shadows": 3, "threshold_rule": "max(TPR-FPR) on calibration-shadow records",
                "shadow_attack": "StandardScaler + LogisticRegression, C in {0.01,0.1,1,10} chosen on attack_val AUC",
                "attack_features": ["p_true", "loss", "entropy", "max_prob", "correct", "class one-hot"]}
    (out / "frozen_settings.json").write_text(json.dumps(settings, indent=2))

    rows, all_rocs, curves = [], {}, {}
    for seed in SEEDS:
        for proc in ("fixed", "early_stopping"):
            print(f"Seed {seed} | {proc} ...", flush=True)
            res, rocs, cv = run(X, y, ids, seed, proc, out)
            rows += res
            all_rocs[(proc, seed)] = rocs
            curves[(proc, seed)] = cv
            for r in res:
                print(f"   {r['attack']:15s} AUC={r['auc']:.3f} TPR@5%FPR={r['tpr_at_5fpr']:.2f} "
                      f"train_acc={r['target_train_acc']:.2f} test_acc={r['target_test_acc']:.2f} epochs={r['target_epochs']}")

    res = pd.DataFrame(rows)
    cols = ["procedure", "attack", "seed", "target_epochs", "target_train_acc", "target_test_acc",
            "auc", "tpr_at_5fpr", "test_tpr_at_thr", "test_fpr_at_thr", "threshold", "attack_val_auc", "C"]
    res[cols].to_csv(out / "results_per_seed.csv", index=False)
    metrics = ["target_epochs", "target_train_acc", "target_test_acc", "auc", "tpr_at_5fpr",
               "test_tpr_at_thr", "test_fpr_at_thr"]
    summ = res.groupby(["procedure", "attack"])[metrics].agg(["mean", "std"]).round(4)   # std = sample std (ddof=1)
    summ.to_csv(out / "summary_mean_std.csv")
    print("\nMean (sample std) over seeds 42/43/44:")
    for (proc, att), r in summ.iterrows():
        print(f"  {proc:15s} {att:15s} " + "  ".join(f"{m}={r[(m,'mean')]:.3f}({r[(m,'std')]:.3f})"
                                                     for m in ["target_test_acc", "auc", "tpr_at_5fpr"]))
    make_figures(all_rocs, curves, out)
    print("Done ->", out.resolve())


if __name__ == "__main__":
    main()
