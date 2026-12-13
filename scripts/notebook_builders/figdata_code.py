
import os, glob, json, time, gc
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, recall_score
from scipy.optimize import minimize_scalar

SMOKE = os.environ.get("FD_SMOKE") == "1"
KAGGLE = os.path.isdir("/kaggle/input")
IN = "/kaggle/input" if KAGGLE else os.environ.get("FD_IN", ".")
OUT = "/kaggle/working/figdata" if KAGGLE else os.environ.get("FD_OUT", "fd_smoke"); os.makedirs(OUT, exist_ok=True)
RUNS = 2 if SMOKE else 30
SEED, HEAD_MLPS, HEAD_HIDDEN, HEAD_VAL, ECE_BINS = 42, 3, (256,), 0.2, 10
SETS = ["ft_convnext_s", "ft_convnext_t512", "ft_convnext_t", "dinov2_b", "convnext_b"]
BACKBONES = ["EfficientNetB0"]
NB_METHODS = ["NeuroBoruta", "AllFeatures"]
BUDGET_H = 11.0; T0 = time.time(); hours = lambda: (time.time() - T0) / 3600
def find(p):
    h = sorted(glob.glob(os.path.join(IN, "**", p), recursive=True)); assert h, p; return h[0]

# ---------- metrics (same definitions as every earlier run) ----------
def ece_oe(y, p, bins=ECE_BINS):
    pred = (p >= 0.5).astype(int); conf = np.where(pred == 1, p, 1 - p); acc = (pred == y).astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1); ece = oe = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            w, a, c = m.mean(), acc[m].mean(), conf[m].mean(); ece += w * abs(a - c); oe += w * c * max(c - a, 0.0)
    return ece, oe
def wf1(y, pred): return f1_score(y, pred, average="weighted", zero_division=0)
def metrics(y, p, thr):
    pred = (p >= thr).astype(int); ece, oe = ece_oe(y, p)
    return {"f1": wf1(y, pred), "f1_fractured": f1_score(y, pred, zero_division=0), "accuracy": accuracy_score(y, pred),
            "sensitivity": recall_score(y, pred, pos_label=1, zero_division=0),
            "specificity": recall_score(y, pred, pos_label=0, zero_division=0),
            "auroc": roc_auc_score(y, p), "ece": ece, "oe": oe, "brier": float(np.mean((p - y) ** 2)),
            "threshold": thr, "mean_conf": float(np.mean(np.maximum(p, 1 - p)))}
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sigmoid(z): return 1 / (1 + np.exp(-z))
def fit_temp(z, y):
    nll = lambda t: -np.mean(y * np.log(sigmoid(z / t) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z / t) + 1e-9))
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
def best_thr(y, p): return float(max(np.arange(0.05, 0.96, 0.01), key=lambda t: wf1(y, (p >= t).astype(int))))
def balanced(X, y, rng):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    extra = rng.choice(i1, len(i0) - len(i1), replace=True) if len(i0) > len(i1) else np.array([], int)
    idx = rng.permutation(np.concatenate([i0, i1, extra])); return X[idx], y[idx]

# ================= Part 1: our pipeline =================
def head_raw(Xtr, ytr, Xte, seed, balance=True):
    """The pipeline's head (3 MLPs + logistic regression), returning RAW logits on its validation slice and the test part."""
    rng = np.random.default_rng(seed)
    a, v = train_test_split(np.arange(len(ytr)), test_size=HEAD_VAL, stratify=ytr, random_state=seed)
    sc = StandardScaler().fit(Xtr[a]); A, V, T = sc.transform(Xtr[a]), sc.transform(Xtr[v]), sc.transform(Xte)
    Ab, yb = balanced(A, ytr[a], rng) if balance else (A, ytr[a])
    models = [MLPClassifier(HEAD_HIDDEN, alpha=1e-3, early_stopping=True, max_iter=300, random_state=seed + k).fit(Ab, yb)
              for k in range(HEAD_MLPS)]
    models.append(LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced" if balance else None).fit(A, ytr[a]))
    prob = lambda M: np.mean([m.predict_proba(M)[:, 1] for m in models], axis=0)
    return logit(prob(V)), logit(prob(T)), v


def summ(df, keys, pcols):
    rows = []
    for k, g in df.groupby(keys):
        for c in pcols:
            m = metrics(g.y.values, g[c].values, 0.5); rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), col=c, **m))
    return pd.DataFrame(rows)
def bins_table(df, keys, pcols):
    rows = []
    for k, g in df.groupby(keys):
        for c in pcols:
            p, y = g[c].values, g.y.values; pred = (p >= 0.5).astype(int); conf = np.maximum(p, 1 - p)
            idx = np.minimum((conf * ECE_BINS).astype(int), ECE_BINS - 1)
            for b in range(ECE_BINS):
                m = idx == b
                rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), col=c, bin=b, lo=b / ECE_BINS, hi=(b + 1) / ECE_BINS,
                                 n=int(m.sum()), mean_conf=float(conf[m].mean()) if m.any() else np.nan,
                                 accuracy=float((pred[m] == y[m]).mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)
def ts_ref(name):
    h = glob.glob(f"/kaggle/input/**/ts/{name}", recursive=True) if KAGGLE else glob.glob(os.path.join("results", "**", "ts", name), recursive=True)
    return pd.read_csv(h[0]) if h else None

# ================= Part 1: our pipeline =================
p1 = os.path.join(OUT, "part1_probs.csv.gz")
if os.path.exists(p1):
    P1, M1 = pd.read_csv(p1), pd.read_csv(os.path.join(OUT, "part1_temps.csv")); print("part 1 resumed")
else:
    F = {s: np.load(find(f"{s}.npz"), allow_pickle=True) for s in SETS}
    y = F[SETS[0]]["y"].astype(int); ids = F[SETS[0]]["ids"]
    for s in SETS: assert (F[s]["ids"] == ids).all() and (F[s]["y"] == y).all(), s
    X = {s: F[s]["X"].astype(np.float32) for s in SETS}
    def one_run(r):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
        Z = {s: head_raw(X[s][tr], y[tr], X[s][te], SEED + r) for s in SETS}
        v = Z[SETS[0]][2]; yv = y[tr][v]
        rec, meta = {"run": r, "row": te, "image_id": ids[te], "y": y[te]}, []
        for s in SETS:
            zv, zt = Z[s][0], Z[s][1]; t = fit_temp(zv, yv)
            rec[f"{s}__A"], rec[f"{s}__B"] = sigmoid(zt), sigmoid(zt / t)
            meta.append(dict(run=r, model=s, temperature=t, threshold_C=best_thr(yv, sigmoid(zv / t))))
        rec["ensemble5__A"] = sigmoid(np.mean([Z[s][1] for s in SETS], 0))
        ts = {s: fit_temp(Z[s][0], yv) for s in SETS}
        zv = np.mean([Z[s][0] / ts[s] for s in SETS], 0); zt = np.mean([Z[s][1] / ts[s] for s in SETS], 0)
        t2 = fit_temp(zv, yv); rec["ensemble5__B"] = sigmoid(zt / t2)
        meta.append(dict(run=r, model="ensemble5", temperature=t2, threshold_C=best_thr(yv, sigmoid(zv / t2))))
        return pd.DataFrame(rec), meta
    t = time.time()
    res = Parallel(n_jobs=4 if KAGGLE else 2, verbose=5)(delayed(one_run)(r) for r in range(RUNS))
    P1 = pd.concat([d for d, _ in res], ignore_index=True); M1 = pd.DataFrame([m for _, ms in res for m in ms])
    P1.to_csv(p1, index=False, float_format="%.6f"); M1.to_csv(os.path.join(OUT, "part1_temps.csv"), index=False)
    print(f"part 1 done in {(time.time() - t) / 60:.1f} min")
pc1 = [c for c in P1.columns if "__" in c]
S1 = summ(P1, ["run"], pc1).groupby("col")[["f1", "ece", "brier", "sensitivity", "specificity"]].mean().round(4)
S1.to_csv(os.path.join(OUT, "part1_check.csv")); print(S1.to_string())
B1 = bins_table(P1.assign(all=0), ["all"], pc1).drop(columns="all"); B1.to_csv(os.path.join(OUT, "part1_reliability_bins.csv"), index=False)
ref = ts_ref("part1_runs.csv")
if ref is not None:
    for c in ["ensemble5__A", "ensemble5__B", "ft_convnext_t__B"]:
        mdl, v = c.split("__"); r = ref[(ref.model == mdl) & ref.version.str.startswith(v) & (ref.run < RUNS)]
        print(f"check {c}: F1 {S1.loc[c, 'f1']:.4f} vs temperature-scaling run {r.f1.mean():.4f}; ECE {S1.loc[c, 'ece']:.4f} vs {r.ece.mean():.4f}")

# ================= Part 2: the paper's setup =================
if SMOKE or not KAGGLE:
    print("smoke/local: part 2 skipped (needs TensorFlow on Kaggle)")
else:
    import tensorflow as tf, keras
    from keras import layers
    BATCH, EVAL_EPOCHS, EVAL_PATIENCE = 64, 1000, 30
    def class_weights(y):
        n, c = len(y), np.bincount(y, minlength=2); return {k: n / (2.0 * c[k]) for k in range(2)}
    def build_mlp(d, units):
        m = keras.Sequential([keras.Input((d,))] + [layers.Dense(u, activation="relu") for u in units]
                             + [layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"], jit_compile=False); return m
    def fit_eval(Xtr, ytr, Xte, units, seed):
        """Replication's fit_eval, with the last-20% validation slice made explicit so its predictions can be kept."""
        keras.backend.clear_session(); keras.utils.set_random_seed(seed)
        sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr).astype("float32"), sc.transform(Xte).astype("float32")
        cut = int(len(Xtr) * 0.8)
        m = build_mlp(Xtr.shape[1], units)
        m.fit(Xtr[:cut], ytr[:cut], epochs=EVAL_EPOCHS, batch_size=BATCH, validation_data=(Xtr[cut:], ytr[cut:]),
              class_weight=class_weights(ytr),
              callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=EVAL_PATIENCE, restore_best_weights=True)], verbose=0)
        pv, pt = m.predict(Xtr[cut:], verbose=0).ravel(), m.predict(Xte, verbose=0).ravel()
        del m; keras.backend.clear_session(); gc.collect()
        return pv, pt, ytr[cut:]


    p2 = os.path.join(OUT, "part2_probs.csv")
    P2 = pd.read_csv(p2) if os.path.exists(p2) else pd.DataFrame(); M2 = []
    done = set(zip(P2.get("method", []), P2.get("run", [])))
    bb = BACKBONES[0]
    Xb = np.load(find(f"{bb}/features.npz"))["X"].astype(np.float32); yb = np.load(find(f"{bb}/features.npz"))["y"].astype(int)
    sel = json.load(open(find(f"{bb}/selected.json"))); arch = json.load(open(find(f"{bb}/arch.json")))
    t = time.time()
    for r in range(RUNS):
        a, b = train_test_split(np.arange(len(yb)), test_size=0.3, stratify=yb, random_state=1000 + r)
        for method in NB_METHODS:
            if (method, r) in done or hours() > BUDGET_H: continue
            c = sel[method]; pv, pt, yv = fit_eval(Xb[a][:, c], yb[a], Xb[b][:, c], arch[method]["units"], SEED + r)
            T = fit_temp(logit(pv), yv)
            M2.append(dict(backbone=bb, method=method, run=r, temperature=T, threshold_C=best_thr(yv, sigmoid(logit(pv) / T))))
            P2 = pd.concat([P2, pd.DataFrame({"backbone": bb, "method": method, "run": r, "row": b, "y": yb[b],
                                              "p__A": pt, "p__B": sigmoid(logit(pt) / T)})], ignore_index=True)
            P2.to_csv(p2, index=False, float_format="%.6f")
        if r % 10 == 9: print(f"  [{bb}] {r + 1}/{RUNS} runs ({(time.time() - t) / 60:.1f} min)")
    mp = os.path.join(OUT, "part2_temps.csv")
    M2 = pd.concat([pd.read_csv(mp), pd.DataFrame(M2)]) if os.path.exists(mp) else pd.DataFrame(M2); M2.to_csv(mp, index=False)
    S2 = summ(P2, ["method", "run"], ["p__A", "p__B"]).groupby(["method", "col"])[["f1", "ece", "brier", "sensitivity", "specificity"]].mean().round(4)
    S2.to_csv(os.path.join(OUT, "part2_check.csv")); print(S2.to_string())
    bins_table(P2, ["method"], ["p__A", "p__B"]).to_csv(os.path.join(OUT, "part2_reliability_bins.csv"), index=False)
    ref = ts_ref("part2_runs.csv")
    if ref is not None:
        for method in NB_METHODS:
            for v in "AB":
                r = ref[(ref.backbone == bb) & (ref.method == method) & ref.version.str.startswith(v)]
                print(f"check {method} {v}: F1 {S2.loc[(method, 'p__' + v), 'f1']:.4f} vs {r.f1.mean():.4f}; "
                      f"ECE {S2.loc[(method, 'p__' + v), 'ece']:.4f} vs {r.ece.mean():.4f}")
print(f"all done in {hours():.2f} h")
