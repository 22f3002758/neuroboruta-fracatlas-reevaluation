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
