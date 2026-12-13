"""UC-Boruta fix: binomial test null matched to the shadow percentile. Local CPU, same splits/head as the notebook.
Usage: python uc_fix.py <features_dir> <kaggle_v2_better_results> <out_dir>
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from scipy.optimize import minimize_scalar
from scipy.stats import binom, wilcoxon

import glob
def find(name):
    return sorted(glob.glob(f"/kaggle/input/**/{name}.npz", recursive=True))[0]
FPATH = {s: find(s) for s in ["ft_convnext_t", "dinov2_b", "convnext_b", "raddino", "ft_convnext_s", "ft_convnext_t512"]}
OLD_SEL = json.load(open(glob.glob("/kaggle/input/**/uc_p95_selected.json", recursive=True)[0]))
OUT = "/kaggle/working/ens5"; os.makedirs(OUT, exist_ok=True)
print(FPATH)
SEED, SEL_SPLIT_SEED, EVAL_RUNS = 42, 42, 30
UC_MAX_ITER, UC_ENSEMBLE, UC_ALPHA, UC_WEIGHTS, C_NOISE = 50, 3, 0.05, (0.6, 0.2, 0.2), 3
HEAD_MLPS, HEAD_HIDDEN, HEAD_VAL, ECE_BINS = 3, (256,), 0.2, 10
NEW_SETS = ["ft_convnext_s", "ft_convnext_t512"]   # null hit rate = 1 - perc/100

def ece_oe(y, p, bins=ECE_BINS):
    pred = (p >= 0.5).astype(int); conf = np.where(pred == 1, p, 1 - p); acc = (pred == y).astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1); ece = oe = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            w, a, c = m.mean(), acc[m].mean(), conf[m].mean(); ece += w * abs(a - c); oe += w * c * max(c - a, 0.0)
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
def head_fit_predict(Xtr, ytr, Xte, seed):
    rng = np.random.default_rng(seed)
    a, v = train_test_split(np.arange(len(ytr)), test_size=HEAD_VAL, stratify=ytr, random_state=seed)
    sc = StandardScaler().fit(Xtr[a]); A, V, T = sc.transform(Xtr[a]), sc.transform(Xtr[v]), sc.transform(Xte)
    Ab, yb = balanced(A, ytr[a], rng)
    models = [MLPClassifier(HEAD_HIDDEN, alpha=1e-3, early_stopping=True, max_iter=300, random_state=seed + k).fit(Ab, yb)
              for k in range(HEAD_MLPS)]
    models.append(LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(A, ytr[a]))
    prob = lambda M: np.mean([m.predict_proba(M)[:, 1] for m in models], axis=0)
    zv, zt = logit(prob(V)), logit(prob(T))
    nll = lambda t: -np.mean(ytr[v] * np.log(sigmoid(zv / t) + 1e-9) + (1 - ytr[v]) * np.log(1 - sigmoid(zv / t) + 1e-9))
    temp = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x; pv = sigmoid(zv / temp)
    thr = max(np.arange(0.05, 0.96, 0.01), key=lambda t: wf1(ytr[v], (pv >= t).astype(int)))
    return sigmoid(zt / temp), float(thr)

def noisy_shadows(X, C, rng):
    return np.column_stack([rng.permutation(X[:, j] + C * rng.normal(0, X[:, j].std(), len(X))) for j in range(X.shape[1])])
def minmax(v): lo, hi = v.min(), v.max(); return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

def decide(hits, n_iter, status, alpha, p0):
    """FIX: binomial test against the real chance hit rate p0 = 1 - perc/100 (was always 0.5)."""
    tent = status == 0
    if not tent.any(): return status
    a = alpha / tent.sum()
    p_acc = binom.sf(hits - 1, n_iter, p0); p_rej = binom.cdf(hits, n_iter, p0)
    status = status.copy(); status[tent & (p_acc < a)] = 1; status[tent & (p_rej < a)] = -1
    return status

def uc_boruta(X, y, perc, log):
    """Same as the notebook's run_uc_boruta, except the null rate p0 in the test and the final keep rule."""
    n, d = X.shape; p0 = 1 - perc / 100
    hits, status = np.zeros(d, int), np.zeros(d, int)
    for it in range(UC_MAX_ITER):
        if not (status == 0).any(): break
        t = time.time(); rng = np.random.default_rng(SEED + it)
        act = np.where(status >= 0)[0]; k = len(act)
        D = np.hstack([X[:, act], noisy_shadows(X[:, act], C_NOISE, rng)])
        a, v = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=SEED + it)
        sc = StandardScaler().fit(D[a]); A, V = sc.transform(D[a]), sc.transform(D[v]); yv = y[v]
        Ab, yb = balanced(A, y[a], rng)
        ens = [MLPClassifier((64,), alpha=1e-3, early_stopping=True, max_iter=200, random_state=SEED + 100 * it + e).fit(Ab, yb)
               for e in range(UC_ENSEMBLE)]
        pr = lambda M: np.mean([m.predict_proba(M)[:, 1] for m in ens], axis=0)
        p = pr(V); b_bs, b_ece, b_f1 = np.mean((p - yv) ** 2), ece_oe(yv, p)[0], wf1(yv, (p >= .5).astype(int))
        dmg = np.zeros((3, 2 * k))
        for j in range(2 * k):
            col = V[:, j].copy(); V[:, j] = rng.permutation(col); q = pr(V); V[:, j] = col
            dmg[:, j] = [np.mean((q - yv) ** 2) - b_bs, ece_oe(yv, q)[0] - b_ece, b_f1 - wf1(yv, (q >= .5).astype(int))]
        score = sum(w * minmax(r) for w, r in zip(UC_WEIGHTS, dmg))
        hits[act] += score[:k] > np.percentile(score[k:], perc)
        status = decide(hits, it + 1, status, UC_ALPHA, p0)
        if it % 10 == 0:
            log(f"round {it + 1}: accepted {(status == 1).sum()}, rejected {(status == -1).sum()}, "
                f"tentative {(status == 0).sum()} ({time.time() - t:.0f}s)")
    n_it = it + 1
    # FIX: keep accepted, plus tentative features whose hit rate is above chance (was: above 50%)
    keep = (status == 1) | ((status == 0) & (hits / n_it > p0))
    return np.where(keep)[0].tolist(), {"accepted": int((status == 1).sum()), "tentative_kept": int(keep.sum() - (status == 1).sum()),
                                        "rounds": n_it}

def job(fs, vname, perc):
    sp = os.path.join(OUT, f"{fs}__{vname}.json")
    if os.path.exists(sp): return json.load(open(sp))
    d = np.load(FPATH[fs], allow_pickle=True); X, y = d["X"].astype(np.float64), d["y"]
    a, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEL_SPLIT_SEED)
    lf = open(os.path.join(OUT, f"{fs}__{vname}.log"), "w")
    log = lambda s: (lf.write(s + "\n"), lf.flush())
    t = time.time(); sel, info = uc_boruta(X[a], y[a], perc, log)
    log(f"selected {len(sel)} of {X.shape[1]} in {(time.time() - t) / 60:.1f} min {info}")
    rows = []
    for r in range(EVAL_RUNS):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
        p, thr = head_fit_predict(X[tr][:, sel], y[tr], X[te][:, sel], SEED + r)
        row = metrics(y[te], p, thr); row.update(feature_set=fs, method=vname, run=r, n_features=len(sel)); rows.append(row)
    res = {"feature_set": fs, "method": vname, "selected": sel, "info": info, "runs": rows,
           "minutes": (time.time() - t) / 60}
    json.dump(res, open(sp, "w")); log(f"done in {res['minutes']:.1f} min"); lf.close()
    return res


# ===== Part 1: fixed UC-Boruta (p95, chosen before any of these runs) on the two new feature sets =====
t0 = time.time()
res = Parallel(n_jobs=2, verbose=5)(delayed(job)(fs, "UC-p95", 95) for fs in NEW_SETS)
SEL = dict(OLD_SEL); SEL.update({r["feature_set"]: r["selected"] for r in res})
json.dump(SEL, open(os.path.join(OUT, "uc_p95_selected_all5.json"), "w"))
print(f"UC-Boruta done in {(time.time() - t0) / 60:.1f} min:", {k: len(v) for k, v in SEL.items()})

# ===== Part 2: ensemble over 5 feature sets (same 30 splits, same head; nothing fitted on test) =====
import itertools
def fit_temp(z, y):
    nll = lambda t: -np.mean(y * np.log(sigmoid(z / t) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z / t) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
def best_thr(y, p): return float(max(np.arange(0.05, 0.96, 0.01), key=lambda t: wf1(y, (p >= t).astype(int))))
def head_val_test(Xtr, ytr, Xte, seed):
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
    t = fit_temp(zv, yv); return sigmoid(zt / t), best_thr(yv, sigmoid(zv / t))

BASE = ["ft_convnext_s", "ft_convnext_t512", "ft_convnext_t", "dinov2_b", "convnext_b"]
F = {s: np.load(FPATH[s], allow_pickle=True) for s in BASE}
y = F[BASE[0]]["y"]
for s in BASE: assert (F[s]["ids"] == F[BASE[0]]["ids"]).all() and (F[s]["y"] == y).all(), s
X = {s: F[s]["X"].astype(np.float32) for s in BASE}
for s in BASE: X["uc:" + s] = X[s][:, SEL[s]]
ALL = list(X)
U = lambda *n: ["uc:" + s for s in n]
COMBOS = {
    "uc:ft+dino+cnb (previous best)": U("ft_convnext_t", "dinov2_b", "convnext_b"),
    "uc:fts+dino+cnb": U("ft_convnext_s", "dinov2_b", "convnext_b"),
    "uc:fts+ft512+dino+cnb": U("ft_convnext_s", "ft_convnext_t512", "dinov2_b", "convnext_b"),
    "uc:fts+ft+dino+cnb": U("ft_convnext_s", "ft_convnext_t", "dinov2_b", "convnext_b"),
    "uc:all5": U(*BASE),
    "uc:3 fine-tuned": U("ft_convnext_s", "ft_convnext_t512", "ft_convnext_t"),
    "all5 (all features)": BASE,
}
def grid(k): return [w for w in itertools.product(np.round(np.arange(0, 1.01, 0.1), 1), repeat=k) if abs(sum(w) - 1) < 1e-6]
GRIDS = {k: grid(k) for k in (3, 4, 5)}

def one_run(r):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
    seed = SEED + r; rows = []
    Z = {s: head_val_test(X[s][tr], y[tr], X[s][te], seed) for s in ALL}
    v = Z[ALL[0]][2]; yv, yt = y[tr][v], y[te]
    def add(name, pt, thr, n, **kw):
        row = metrics(yt, pt, thr); row.update(method=name, run=r, n_features=n, **kw); rows.append(row)
    for s in ALL:
        pt, thr = combine(Z[s][0], Z[s][1], yv); add(s, pt, thr, X[s].shape[1])
    for name, ss in COMBOS.items():
        n = sum(X[s].shape[1] for s in ss)
        pt, thr = combine(np.mean([Z[s][0] for s in ss], 0), np.mean([Z[s][1] for s in ss], 0), yv); add("avg:" + name, pt, thr, n)
        def vloss(w):
            z = sum(wi * Z[s][0] for wi, s in zip(w, ss)); p = sigmoid(z / fit_temp(z, yv))
            return -np.mean(yv * np.log(p + 1e-9) + (1 - yv) * np.log(1 - p + 1e-9))
        w = min(GRIDS[len(ss)], key=vloss)
        pt, thr = combine(sum(wi * Z[s][0] for wi, s in zip(w, ss)), sum(wi * Z[s][1] for wi, s in zip(w, ss)), yv)
        add("wavg:" + name, pt, thr, n, weights="/".join(f"{x:.1f}" for x in w))
    return rows

t0 = time.time()
out = Parallel(n_jobs=4, verbose=5)(delayed(one_run)(r) for r in range(EVAL_RUNS))
runs = pd.DataFrame([row for rr in out for row in rr]); runs.to_csv(os.path.join(OUT, "ens5_runs.csv"), index=False)
print(f"ensemble done in {(time.time() - t0) / 60:.1f} min")
cols = ["f1", "f1_at_05", "f1_fractured", "auroc", "ece", "oe", "brier"]
summ = runs.groupby("method")[cols].mean(); summ.insert(1, "f1_sd", runs.groupby("method")["f1"].std())
summ.insert(0, "features", runs.groupby("method")["n_features"].first())
summ = summ.sort_values("f1", ascending=False); summ.to_csv(os.path.join(OUT, "ens5_summary.csv"))
pd.set_option("display.width", 250); print(summ.round(4).to_string())

from scipy.stats import ttest_1samp
tests = []
for ref in ["wavg:uc:ft+dino+cnb (previous best)", "uc:ft_convnext_s", "ft_convnext_s"]:
    b = runs[runs.method == ref].set_index("run").sort_index()
    for m in summ.index[:12]:
        if m == ref: continue
        o = runs[runs.method == m].set_index("run").loc[b.index]; row = {"vs": ref, "method": m}
        for c in ["f1", "ece", "brier"]:
            d = o[c] - b[c]; row[f"{c} diff"] = d.mean(); row[f"{c} p"] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        tests.append(row)
tests = pd.DataFrame(tests)
for c in ["f1", "ece", "brier"]:
    tests[f"{c} adj p"] = np.minimum(tests[f"{c} p"] * tests.groupby("vs")["method"].transform("count"), 1)
tests.to_csv(os.path.join(OUT, "ens5_tests.csv"), index=False)
print(tests[["vs", "method", "f1 diff", "f1 adj p", "ece diff", "ece adj p", "brier diff", "brier adj p"]].round(4).to_string(index=False))
best = summ.index[0]; bf = runs[runs.method == best].f1
print(f"BEST {best}: F1 {bf.mean():.4f} | splits above paper 0.9229: {(bf > 0.9229).sum()}/30 | t-test vs 0.9229: p={ttest_1samp(bf, 0.9229).pvalue:.2e}")
for name in COMBOS: print(name, runs.loc[runs.method == "wavg:" + name, "weights"].value_counts().head(3).to_dict())
