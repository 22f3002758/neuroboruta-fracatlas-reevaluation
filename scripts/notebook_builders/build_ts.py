"""Builds kaggle_push_ts/: temperature-scaling ablation (Kaggle CPU).
Part 1: our 5 feature sets and the 5-model ensemble, all features, 30 splits, with and without temperature scaling.
Part 2: the paper's setup from our replication (v13): frozen backbone features, NeuroBoruta / all features,
        the Hyperband-tuned Keras MLP, with and without temperature scaling.
Usage: python scripts/build_ts.py   (run from F:\\Arup_research)
Local smoke test of part 1: set TS_SMOKE=1 and run the code cell with python (part 2 needs TensorFlow).
"""
import json, os

MD = r'''# FracAtlas: does calibration come from temperature scaling?
Contribution 2 of the paper says that low calibration error comes from a cheap calibration step (temperature scaling), not from feature selection. This notebook tests that directly.

**Part 1: our pipeline.** The 5 feature sets and the 5-model equal average, all features (no selection, so no selection overlap), on the usual 30 splits (`random_state = 1000 + r`, 70/30). Four versions of the same head:

| Version | Class balancing in training | Temperature | Threshold |
|---|---|---|---|
| A | yes (as in our pipeline) | no | 0.5 |
| B | yes | yes, fitted on the validation slice | 0.5 |
| C (our pipeline) | yes | yes | tuned for F1 on the validation slice |
| D | no | no | 0.5 |

D shows how well calibrated a plain head is without any balancing or scaling.

**Part 2: the paper's own setup.** The frozen backbone features from our replication (v13), the NeuroBoruta and all-features selections, and the same Hyperband-tuned Keras network, trained exactly as in the replication (class weights, early stopping on the last 20% of the training part). Versions A (as the paper: no scaling, threshold 0.5), B (+ temperature) and C (+ temperature and tuned threshold). The temperature is fitted on the same 20% slice used for early stopping. The test part is never used for fitting.
'''

CODE = r'''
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

SMOKE = os.environ.get("TS_SMOKE") == "1"
KAGGLE = os.path.isdir("/kaggle/input")
IN = "/kaggle/input" if KAGGLE else os.environ.get("TS_IN", ".")
OUT = "/kaggle/working/ts" if KAGGLE else os.environ.get("TS_OUT", "ts_smoke"); os.makedirs(OUT, exist_ok=True)
RUNS = 2 if SMOKE else 30
SEED, HEAD_MLPS, HEAD_HIDDEN, HEAD_VAL, ECE_BINS = 42, 3, (256,), 0.2, 10
SETS = ["ft_convnext_s", "ft_convnext_t512", "ft_convnext_t", "dinov2_b", "convnext_b"]
BACKBONES = ["EfficientNetB0", "DenseNet121", "InceptionResNetV2", "BiT", "ViT"]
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

p1_path = os.path.join(OUT, "part1_runs.csv")
if os.path.exists(p1_path) or (KAGGLE and glob.glob("/kaggle/input/**/ts/part1_runs.csv", recursive=True)):
    if not os.path.exists(p1_path):
        import shutil; shutil.copy2(glob.glob("/kaggle/input/**/ts/part1_runs.csv", recursive=True)[0], p1_path)
    P1 = pd.read_csv(p1_path); print("part 1 resumed")
else:
    F = {s: np.load(find(f"{s}.npz"), allow_pickle=True) for s in SETS}
    y = F[SETS[0]]["y"].astype(int)
    for s in SETS: assert (F[s]["ids"] == F[SETS[0]]["ids"]).all() and (F[s]["y"] == y).all(), s
    X = {s: F[s]["X"].astype(np.float32) for s in SETS}

    def one_run(r):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
        seed = SEED + r; rows = []
        Z = {s: head_raw(X[s][tr], y[tr], X[s][te], seed) for s in SETS}
        U = {s: head_raw(X[s][tr], y[tr], X[s][te], seed, balance=False) for s in SETS}
        v = Z[SETS[0]][2]; yv, yt = y[tr][v], y[te]
        def add(model, version, p, thr, temp=np.nan):
            m = metrics(yt, p, thr); m.update(model=model, version=version, run=r, temperature=temp); rows.append(m)
        def four(name, zv, zt, uzt):
            add(name, "A: no scaling, 0.5", sigmoid(zt), 0.5)
            t = fit_temp(zv, yv); pv, pt = sigmoid(zv / t), sigmoid(zt / t)
            add(name, "B: temperature, 0.5", pt, 0.5, t)
            add(name, "C: temperature + tuned threshold", pt, best_thr(yv, pv), t)
            add(name, "D: no balancing, no scaling, 0.5", sigmoid(uzt), 0.5)
        for s in SETS: four(s, Z[s][0], Z[s][1], U[s][1])
        # 5-model equal average. A and D: average raw logits. B and C: the pipeline's way
        # (each head temperature-scaled, averaged, then one more temperature on the average).
        zvA = np.mean([Z[s][0] for s in SETS], 0); ztA = np.mean([Z[s][1] for s in SETS], 0)
        add("ensemble5", "A: no scaling, 0.5", sigmoid(ztA), 0.5)
        ts = {s: fit_temp(Z[s][0], yv) for s in SETS}
        zv = np.mean([Z[s][0] / ts[s] for s in SETS], 0); zt = np.mean([Z[s][1] / ts[s] for s in SETS], 0)
        t2 = fit_temp(zv, yv); pv, pt = sigmoid(zv / t2), sigmoid(zt / t2)
        add("ensemble5", "B: temperature, 0.5", pt, 0.5, t2)
        add("ensemble5", "C: temperature + tuned threshold", pt, best_thr(yv, pv), t2)
        add("ensemble5", "D: no balancing, no scaling, 0.5", sigmoid(np.mean([U[s][1] for s in SETS], 0)), 0.5)
        return rows

    t = time.time()
    res = Parallel(n_jobs=4 if KAGGLE else 2, verbose=5)(delayed(one_run)(r) for r in range(RUNS))
    P1 = pd.DataFrame([row for rows in res for row in rows]); P1.to_csv(p1_path, index=False)
    print(f"part 1 done in {(time.time() - t) / 60:.1f} min")

cols = ["f1", "f1_fractured", "sensitivity", "specificity", "auroc", "ece", "oe", "brier", "mean_conf", "temperature"]
S1 = P1.groupby(["model", "version"])[cols].mean().round(4); S1.to_csv(os.path.join(OUT, "part1_summary.csv"))
print(S1.to_string())

# ================= Part 2: the paper's setup (replication v13) =================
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

    p2_path = os.path.join(OUT, "part2_runs.csv")
    prev = glob.glob("/kaggle/input/**/ts/part2_runs.csv", recursive=True)
    P2 = pd.read_csv(p2_path) if os.path.exists(p2_path) else (pd.read_csv(prev[0]) if prev else pd.DataFrame())
    done = set(zip(P2.get("backbone", []), P2.get("method", []), P2.get("run", [])))
    stop = False
    for bb in BACKBONES:
        Xb = np.load(find(f"{bb}/features.npz"))["X"].astype(np.float32); yb = np.load(find(f"{bb}/features.npz"))["y"].astype(int)
        sel = json.load(open(find(f"{bb}/selected.json"))); arch = json.load(open(find(f"{bb}/arch.json")))
        t = time.time()
        for r in range(RUNS):
            a, b = train_test_split(np.arange(len(yb)), test_size=0.3, stratify=yb, random_state=1000 + r)
            for method in NB_METHODS:
                if (bb, method, r) in done: continue
                if hours() > BUDGET_H: stop = True; break
                c = sel[method]; pv, pt, yv = fit_eval(Xb[a][:, c], yb[a], Xb[b][:, c], arch[method]["units"], SEED + r)
                T = fit_temp(logit(pv), yv); ptT, pvT = sigmoid(logit(pt) / T), sigmoid(logit(pv) / T)
                versions = [("A: as the paper (no scaling, 0.5)", pt, 0.5, np.nan),
                            ("B: temperature, 0.5", ptT, 0.5, T),
                            ("C: temperature + tuned threshold", ptT, best_thr(yv, pvT), T)]
                rows = []
                for version, p, thr, tt in versions:
                    m = metrics(yb[b], p, thr); m.update(backbone=bb, method=method, version=version, run=r, temperature=tt)
                    rows.append(m)
                P2 = pd.concat([P2, pd.DataFrame(rows)], ignore_index=True); P2.to_csv(p2_path, index=False)
            if stop: break
            if r % 10 == 9: print(f"  [{bb}] {r + 1}/{RUNS} runs ({(time.time() - t) / 60:.1f} min, {hours():.2f} h total)")
        if stop: print("time budget reached: attach this notebook's output and run again"); break
    S2 = P2.groupby(["backbone", "method", "version"])[cols].mean().round(4); S2.to_csv(os.path.join(OUT, "part2_summary.csv"))
    print(S2.to_string())
print(f"all done in {hours():.2f} h")
'''

d = "kaggle_push_ts"; os.makedirs(d, exist_ok=True)
nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5,
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": [MD], "id": "c00"},
                {"cell_type": "code", "metadata": {}, "source": [CODE], "id": "c01", "outputs": [], "execution_count": None}]}
json.dump(nb, open(f"{d}/fracatlas-temperature-scaling.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump({"id": "tarikasubhashhedaoo/fracatlas-temperature-scaling", "title": "FracAtlas Temperature Scaling",
           "code_file": "fracatlas-temperature-scaling.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_internet": False,
           "dataset_sources": ["tarikasubhashhedaoo/fracatlas-better-resume", "tarikasubhashhedaoo/fracatlas-ft-big-features"],
           "competition_sources": [], "kernel_sources": ["tarikasubhashhedaoo/fracatlas-neuroboruta-replication"]},
          open(f"{d}/kernel-metadata.json", "w"))
open(os.path.join("scripts", "ts_code.py"), "w", encoding="utf-8").write(CODE)
print("wrote", d)
