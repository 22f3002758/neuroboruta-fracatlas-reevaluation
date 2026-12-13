"""Ensemble of feature-set heads on FracAtlas, same 30 splits and head as the better-model notebook.

Usage: python ensemble.py <features_dir> <out_dir> [n_runs]
Nothing is fitted on the test part: base heads, ensemble weights, temperature and threshold
all use the training part (and its internal validation slice) only.
"""
import os, sys, itertools, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon

import glob, json
FEAT_DIR = os.path.dirname(glob.glob("/kaggle/input/**/features/ft_convnext_t.npz", recursive=True)[0])
SEL = json.load(open(glob.glob("/kaggle/input/**/uc_p95_selected.json", recursive=True)[0]))
OUT, RUNS = "/kaggle/working/ensemble_uc", 30
print("features:", FEAT_DIR, "| UC-p95 features:", {k: len(v) for k, v in SEL.items()})
SEED, HEAD_MLPS, HEAD_HIDDEN, HEAD_VAL, ECE_BINS = 42, 3, (256,), 0.2, 10
SETS = ["ft_convnext_t", "dinov2_b", "convnext_b", "raddino"]
os.makedirs(OUT, exist_ok=True)

# ---- same helpers as the notebook ----
def ece_oe(y, p, bins=ECE_BINS):
    pred = (p >= 0.5).astype(int); conf = np.where(pred == 1, p, 1 - p); acc = (pred == y).astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1); ece = oe = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            w, a, c = m.mean(), acc[m].mean(), conf[m].mean()
            ece += w * abs(a - c); oe += w * c * max(c - a, 0.0)
    return ece, oe
def wf1(y, pred): return f1_score(y, pred, average="weighted", zero_division=0)
def metrics(y, p, thr=0.5):
    ece, oe = ece_oe(y, p)
    return {"f1": wf1(y, (p >= thr).astype(int)), "f1_at_05": wf1(y, (p >= 0.5).astype(int)),
            "f1_fractured": f1_score(y, (p >= thr).astype(int), zero_division=0),
            "accuracy": accuracy_score(y, (p >= thr).astype(int)), "auroc": roc_auc_score(y, p),
            "ece": ece, "oe": oe, "brier": float(np.mean((p - y) ** 2)), "threshold": thr}
def balanced(X, y, rng):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    extra = rng.choice(i1, len(i0) - len(i1), replace=True) if len(i0) > len(i1) else np.array([], int)
    idx = rng.permutation(np.concatenate([i0, i1, extra])); return X[idx], y[idx]
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sigmoid(z): return 1 / (1 + np.exp(-z))
def fit_temp(z, y):
    nll = lambda t: -np.mean(y * np.log(sigmoid(z / t) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z / t) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
def best_thr(y, p): return float(max(np.arange(0.05, 0.96, 0.01), key=lambda t: wf1(y, (p >= t).astype(int))))

def head_val_test(Xtr, ytr, Xte, seed):
    """Notebook head, but returns calibrated logits on its validation slice AND on the test part."""
    rng = np.random.default_rng(seed)
    a, v = train_test_split(np.arange(len(ytr)), test_size=HEAD_VAL, stratify=ytr, random_state=seed)
    sc = StandardScaler().fit(Xtr[a]); A, V, T = sc.transform(Xtr[a]), sc.transform(Xtr[v]), sc.transform(Xte)
    Ab, yb = balanced(A, ytr[a], rng)
    models = [MLPClassifier(HEAD_HIDDEN, alpha=1e-3, early_stopping=True, max_iter=300, random_state=seed + k).fit(Ab, yb)
              for k in range(HEAD_MLPS)]
    models.append(LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(A, ytr[a]))
    prob = lambda M: np.mean([m.predict_proba(M)[:, 1] for m in models], axis=0)
    zv, zt = logit(prob(V)), logit(prob(T)); t = fit_temp(zv, ytr[v])
    return zv / t, zt / t, v

def combine(zv, zt, yv):
    """Average calibrated logits, re-calibrate and pick a threshold on the validation slice."""
    t = fit_temp(zv, yv); pv, pt = sigmoid(zv / t), sigmoid(zt / t)
    return pt, best_thr(yv, pv), pv

# ---- data ----
F = {}
for s in SETS:
    d = np.load(os.path.join(FEAT_DIR, f"{s}.npz"), allow_pickle=True); F[s] = d
ids0, y = F[SETS[0]]["ids"], F[SETS[0]]["y"]
for s in SETS: assert (F[s]["ids"] == ids0).all() and (F[s]["y"] == y).all(), s
X = {s: F[s]["X"].astype(np.float32) for s in SETS}
for s, idx in SEL.items(): X["uc:" + s] = X[s][:, idx]       # UC-Boruta (fixed, p95) selected features
ALL = SETS + ["uc:" + s for s in SEL]

COMBOS = {"ft+dino": ["ft_convnext_t", "dinov2_b"], "ft+cnb": ["ft_convnext_t", "convnext_b"],
          "ft+dino+cnb": ["ft_convnext_t", "dinov2_b", "convnext_b"], "all4": SETS,
          "uc:ft+dino": ["uc:ft_convnext_t", "uc:dinov2_b"], "uc:ft+cnb": ["uc:ft_convnext_t", "uc:convnext_b"],
          "uc:ft+dino+cnb": ["uc:ft_convnext_t", "uc:dinov2_b", "uc:convnext_b"],
          "ucft+dino+cnb": ["uc:ft_convnext_t", "dinov2_b", "convnext_b"]}
TRIPLES = ["ft+dino+cnb", "uc:ft+dino+cnb", "ucft+dino+cnb"]
WGRID = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=3) if abs(sum(w) - 1) < 1e-6]

def one_run(r):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
    seed = SEED + r; rows = []
    Z = {s: head_val_test(X[s][tr], y[tr], X[s][te], seed) for s in ALL}
    v = Z[SETS[0]][2]; yv, yt = y[tr][v], y[te]
    def add(name, pt, thr, n):
        row = metrics(yt, pt, thr); row.update(method=name, run=r, n_features=n); rows.append(row)
    for s in ALL:  # single heads (same as notebook's AllFeatures)
        pt, thr, _ = combine(Z[s][0], Z[s][1], yv); add(s, pt, thr, X[s].shape[1])
    for name, ss in COMBOS.items():  # equal-weight logit average
        pt, thr, _ = combine(np.mean([Z[s][0] for s in ss], 0), np.mean([Z[s][1] for s in ss], 0), yv)
        add(f"avg:{name}", pt, thr, sum(X[s].shape[1] for s in ss))
    for tname in TRIPLES:  # weights chosen by validation log-loss
        ss = COMBOS[tname]
        def vloss(w):
            z = sum(wi * Z[s][0] for wi, s in zip(w, ss)); p = sigmoid(z / fit_temp(z, yv))
            return -np.mean(yv * np.log(p + 1e-9) + (1 - yv) * np.log(1 - p + 1e-9))
        w = min(WGRID, key=vloss)
        pt, thr, _ = combine(sum(wi * Z[s][0] for wi, s in zip(w, ss)), sum(wi * Z[s][1] for wi, s in zip(w, ss)), yv)
        add(f"wavg:{tname}", pt, thr, sum(X[s].shape[1] for s in ss)); rows[-1]["weights"] = "/".join(f"{x:.1f}" for x in w)
    for tname in ["ft+dino+cnb", "uc:ft+dino+cnb"]:  # one head on concatenated features
        ss = COMBOS[tname]; Xc = np.hstack([X[s] for s in ss]); zv, zt, _ = head_val_test(Xc[tr], y[tr], Xc[te], seed)
        pt, thr, _ = combine(zv, zt, yv); add(f"concat:{tname}", pt, thr, Xc.shape[1])
    return rows

t0 = time.time()
res = Parallel(n_jobs=int(os.environ.get("ENS_JOBS", 4)), verbose=5)(delayed(one_run)(r) for r in range(RUNS))
runs = pd.DataFrame([row for rr in res for row in rr]); runs.to_csv(os.path.join(OUT, "ensemble_runs.csv"), index=False)
print(f"done in {(time.time() - t0) / 60:.1f} min")

cols = ["f1", "f1_at_05", "f1_fractured", "auroc", "ece", "oe", "brier"]
summ = runs.groupby("method")[cols].mean(); summ.insert(1, "f1_sd", runs.groupby("method")["f1"].std())
summ = summ.sort_values("f1", ascending=False); summ.to_csv(os.path.join(OUT, "ensemble_summary.csv"))
print(summ.round(4).to_string())

tests = []
for ref in ["ft_convnext_t", "uc:ft_convnext_t"]:
    base = runs[runs.method == ref].set_index("run").sort_index()
    for m in runs.method.unique():
        if m == ref or m in ALL and m not in ("uc:ft_convnext_t",): continue
        o = runs[runs.method == m].set_index("run").loc[base.index]
        row = {"vs": ref, "method": m}
        for c in ["f1", "ece", "brier"]:
            d = o[c] - base[c]; row[f"{c} diff"] = d.mean(); row[f"{c} p"] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        tests.append(row)
tests = pd.DataFrame(tests)
for c in ["f1", "ece", "brier"]:
    tests[f"{c} adj p"] = np.minimum(tests[f"{c} p"] * tests.groupby("vs")["method"].transform("count"), 1)
tests.to_csv(os.path.join(OUT, "ensemble_tests.csv"), index=False)
print(tests[["vs", "method"] + [c for c in tests.columns if "diff" in c or "adj" in c]].round(4).to_string(index=False))
for t in TRIPLES: print(t, runs.loc[runs.method == f"wavg:{t}", "weights"].value_counts().head(3).to_dict())
