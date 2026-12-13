"""Builds kaggle_push_uc_paper/: UC-Boruta on the paper's own 5 frozen backbones (replication v13 features).
Part 1: fixed UC-Boruta (p95) on the seed-42 training part of each backbone, the same protocol as every other selector.
Part 2: every selector scored with our calibrated head on the 30 splits (fair: one classifier for all).
Part 3: UC-Boruta scored with the paper's classifier (Hyperband-tuned Keras MLP), compared with the replication's runs.
Usage: python scripts/build_uc_paper.py   (run from F:\\Arup_research)
Local smoke test of parts 1-2: UCP_SMOKE=1 UCP_IN=results/replication python -I scripts/uc_paper_code.py
"""
import json, os

def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

u = open("scripts/uc_fix.py", encoding="utf-8").read()
head = u[:u.index("def job(")]
head = rep(head, "FEAT, V2, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)", "")
head = rep(head, 'SETS = ["ft_convnext_t", "dinov2_b", "convnext_b"]\nVARIANTS = {"UC-p95": 95, "UC-p80": 80, "UC-p50": 50}   # null hit rate = 1 - perc/100', "")
head = rep(head, '"rounds": n_it}', '"rounds": n_it, "accepted_idx": np.where(status == 1)[0].tolist()}')

TAIL = r'''
import glob, shutil
SMOKE = os.environ.get("UCP_SMOKE") == "1"
KAGGLE = os.path.isdir("/kaggle/input")
IN = "/kaggle/input" if KAGGLE else os.environ.get("UCP_IN", ".")
OUT = "/kaggle/working/uc_paper" if KAGGLE else os.environ.get("UCP_OUT", "uc_paper_smoke"); os.makedirs(OUT, exist_ok=True)
BACKBONES = ["EfficientNetB0", "DenseNet121", "InceptionResNetV2", "BiT", "ViT"]
if SMOKE: BACKBONES, EVAL_RUNS, UC_MAX_ITER = BACKBONES[:2], 2, 2
T0 = time.time(); BUDGET_H = 11.0; hours = lambda: (time.time() - T0) / 3600
for f in glob.glob("/kaggle/input/**/uc_paper/*", recursive=True):   # resume from an earlier session
    d = os.path.join(OUT, os.path.basename(f))
    if os.path.isfile(f) and not os.path.exists(d): shutil.copy2(f, d)

# The two replication outputs: v13 (fracatlas-neuroboruta-replication) and fixed shadows (fracatlas-nb-fixed-shadows)
cands = sorted({os.path.dirname(os.path.dirname(p)) for p in glob.glob(os.path.join(IN, "**", "EfficientNetB0", "selected.json"), recursive=True)
                if "earlier_attempts" not in p})
FIX = [c for c in cands if os.path.exists(os.path.join(c, "EfficientNetB0", "fixed_shadows.flag"))]
V13 = [c for c in cands if c not in FIX]
assert len(FIX) == 1 and len(V13) == 1, cands
FIX, V13 = FIX[0], V13[0]; print("v13:", V13, "| fixed shadows:", FIX)

FE, SEL = {}, {}
for bb in BACKBONES:
    d = np.load(os.path.join(V13, bb, "features.npz")); FE[bb] = (d["X"].astype(np.float64), d["y"].astype(int))
    s13 = json.load(open(os.path.join(V13, bb, "selected.json"))); sfx = json.load(open(os.path.join(FIX, bb, "selected.json")))
    SEL[bb] = {"NeuroBoruta": s13["NeuroBoruta"], "NeuroBoruta (shadows once)": sfx["NeuroBoruta"],
               "Boruta": s13["Boruta"], "RFE": s13["RFE"], "AllFeatures": s13["AllFeatures"]}

# ===== Part 1: UC-Boruta (p95) on the 70% training part of the seed-42 split, as for every other selector =====
def select(bb):
    sp = os.path.join(OUT, f"sel_{bb}.json")
    if os.path.exists(sp): return json.load(open(sp))
    X, y = FE[bb]
    a, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEL_SPLIT_SEED)
    lf = open(os.path.join(OUT, f"sel_{bb}.log"), "w"); log = lambda m: (lf.write(m + "\n"), lf.flush())
    t = time.time(); sel, info = uc_boruta(X[a], y[a], 95, log)
    res = {"backbone": bb, "selected": sel, "info": info, "minutes": (time.time() - t) / 60}
    json.dump(res, open(sp, "w")); log(f"selected {len(sel)} of {X.shape[1]} (accepted {len(info['accepted_idx'])}) in {res['minutes']:.1f} min")
    lf.close(); return res

res = Parallel(n_jobs=4 if KAGGLE else 2, verbose=5)(delayed(select)(bb) for bb in BACKBONES)
for x in res:
    acc = x["info"]["accepted_idx"]
    SEL[x["backbone"]]["UC-Boruta"] = x["selected"]
    SEL[x["backbone"]]["UC-Boruta (accepted only)"] = acc if len(acc) >= 2 else x["selected"]
cnt = pd.DataFrame([{"backbone": bb, **{m: len(v) for m, v in SEL[bb].items()}} for bb in BACKBONES])
cnt.to_csv(os.path.join(OUT, "feature_counts.csv"), index=False); print(cnt.to_string(index=False))
json.dump(SEL, open(os.path.join(OUT, "all_selections.json"), "w"))
print(f"part 1 done at {hours():.2f} h")

# ===== Part 2: every selector with our calibrated head (one classifier for all methods) =====
METHODS = ["UC-Boruta", "UC-Boruta (accepted only)", "NeuroBoruta", "NeuroBoruta (shadows once)", "Boruta", "RFE", "AllFeatures"]
p2 = os.path.join(OUT, "part2_runs.csv")
if os.path.exists(p2): P2 = pd.read_csv(p2)
else:
    def one(bb, r):
        X, y = FE[bb]; rows = []
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
        for m in METHODS:
            c = SEL[bb][m]; p, thr = head_fit_predict(X[tr][:, c], y[tr], X[te][:, c], SEED + r)
            row = metrics(y[te], p, thr); row.update(backbone=bb, method=m, run=r, n_features=len(c)); rows.append(row)
        return rows
    out = Parallel(n_jobs=4 if KAGGLE else 2, verbose=5)(delayed(one)(bb, r) for bb in BACKBONES for r in range(EVAL_RUNS))
    P2 = pd.DataFrame([row for rows in out for row in rows]); P2.to_csv(p2, index=False)
cols = ["f1", "f1_fractured", "auroc", "ece", "oe", "brier", "n_features"]
S2 = P2.groupby(["backbone", "method"])[cols].mean().round(4); S2.to_csv(os.path.join(OUT, "part2_summary.csv")); print(S2.to_string())

def tests(P, ref, others, keys=("f1", "ece", "brier")):
    rows = []
    for bb in P.backbone.unique():
        Q = P[P.backbone == bb]
        for o in others:
            row = {"backbone": bb, "comparison": f"{ref} v {o}"}
            for k in keys:
                A = Q[Q.method == ref].set_index("run")[k]; B = Q[Q.method == o].set_index("run")[k]; j = A.index.intersection(B.index)
                d = A[j] - B[j]; row[f"{k} diff"] = round(d.mean(), 4); row["runs"] = len(j)
                try: row[f"{k} adj p"] = round(min(1.0, wilcoxon(d).pvalue * len(others)), 4)
                except ValueError: row[f"{k} adj p"] = 1.0
            rows.append(row)
    return pd.DataFrame(rows)
T2 = tests(P2, "UC-Boruta", [m for m in METHODS if m != "UC-Boruta"]); T2.to_csv(os.path.join(OUT, "part2_tests.csv"), index=False)
print(T2.to_string(index=False)); print(f"part 2 done at {hours():.2f} h")

# ===== Part 3: UC-Boruta with the paper's classifier, against the replication's own runs =====
if SMOKE or not KAGGLE:
    print("smoke/local: part 3 skipped (needs TensorFlow on Kaggle)")
else:
    import subprocess, sys
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf, keras
    from keras import layers
    try: import keras_tuner as kt
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "keras-tuner"], check=True); import keras_tuner as kt
    from sklearn.metrics import precision_score, recall_score
    BATCH, TUNER_MAX_EPOCHS, TUNER_FACTOR, TUNER_PATIENCE, EVAL_EPOCHS, EVAL_PATIENCE = 64, 100, 3, 30, 1000, 30
    # ---- the replication's own code (build_nb.py): network, tuning, training and metrics ----
    def class_weights(y):
        n, c = len(y), np.bincount(y, minlength=2); return {k: n / (2.0 * c[k]) for k in range(2)}
    def build_mlp(d, units):
        m = keras.Sequential([keras.Input((d,))] + [layers.Dense(u, activation="relu") for u in units]
                             + [layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"], jit_compile=False); return m
    def tune(Xtr, ytr, name):
        sc = StandardScaler().fit(Xtr); Xs = sc.transform(Xtr).astype("float32")
        def build(hp):
            n = hp.Int("layers", 1, 4)
            return build_mlp(Xs.shape[1], [hp.Int(f"units_{i}", 16, 1024, step=32) for i in range(n)])
        keras.utils.set_random_seed(SEED)
        tuner = kt.Hyperband(build, objective="val_accuracy", max_epochs=TUNER_MAX_EPOCHS, factor=TUNER_FACTOR,
                             seed=SEED, directory="/tmp/kt", project_name=name, overwrite=True)
        tuner.search(Xs, ytr, validation_split=0.2, batch_size=BATCH, class_weight=class_weights(ytr),
                     callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=TUNER_PATIENCE)], verbose=0)
        hp = tuner.get_best_hyperparameters(1)[0]
        return [hp.get(f"units_{i}") for i in range(hp.get("layers"))]
    def all_metrics(y, p):
        pred = (p >= 0.5).astype(int); ece, oe = ece_oe(y, p)
        return {"f1": wf1(y, pred), "f1_fractured": f1_score(y, pred, zero_division=0), "accuracy": accuracy_score(y, pred),
                "precision": precision_score(y, pred, average="weighted", zero_division=0),
                "recall": recall_score(y, pred, average="weighted", zero_division=0),
                "ece": ece, "oe": oe, "brier": float(np.mean((p - y) ** 2))}
    def fit_eval(Xtr, ytr, Xte, yte, units, seed):
        keras.backend.clear_session(); keras.utils.set_random_seed(seed)
        sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr).astype("float32"), sc.transform(Xte).astype("float32")
        m = build_mlp(Xtr.shape[1], units)
        m.fit(Xtr, ytr, epochs=EVAL_EPOCHS, batch_size=BATCH, validation_split=0.2, class_weight=class_weights(ytr),
              callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=EVAL_PATIENCE, restore_best_weights=True)], verbose=0)
        p = m.predict(Xte, verbose=0).ravel(); del m; keras.backend.clear_session(); import gc; gc.collect()
        return all_metrics(yte, p)

    arch_p = os.path.join(OUT, "uc_arch.json"); arch = json.load(open(arch_p)) if os.path.exists(arch_p) else {}
    p3 = os.path.join(OUT, "part3_uc_runs.csv"); P3 = pd.read_csv(p3) if os.path.exists(p3) else pd.DataFrame()
    done = set(zip(P3.get("backbone", []), P3.get("run", [])))
    stop = False
    for bb in BACKBONES:
        X, y = FE[bb]; c = SEL[bb]["UC-Boruta"]
        a, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)
        if bb not in arch:
            if hours() > BUDGET_H: break
            t = time.time(); arch[bb] = tune(X[a][:, c].astype(np.float32), y[a], f"{bb}_uc"); json.dump(arch, open(arch_p, "w"))
            print(f"[{bb}] tuned MLP {arch[bb]} in {(time.time() - t) / 60:.1f} min")
        for r in range(EVAL_RUNS):
            if (bb, r) in done: continue
            if hours() > BUDGET_H: stop = True; break
            tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
            m = fit_eval(X[tr][:, c].astype(np.float32), y[tr], X[te][:, c].astype(np.float32), y[te], arch[bb], SEED + r)
            m.update(backbone=bb, method="UC-Boruta", run=r)
            P3 = pd.concat([P3, pd.DataFrame([m])], ignore_index=True); P3.to_csv(p3, index=False)
        if stop: print("time budget reached: attach this notebook's output and run again"); break
        print(f"[{bb}] paper classifier: 30 runs done ({hours():.2f} h)")
    # join with the replication's own runs (same splits and seeds) and test
    old = []
    for bb in BACKBONES:
        o = pd.read_csv(os.path.join(V13, bb, "eval_runs.csv")); o["backbone"] = bb; old.append(o)
        f = pd.read_csv(os.path.join(FIX, bb, "eval_runs.csv")); f = f[f.method == "NeuroBoruta"].copy()
        f["method"] = "NeuroBoruta (shadows once)"; f["backbone"] = bb; old.append(f)
    ALL3 = pd.concat([P3] + old, ignore_index=True); ALL3.to_csv(os.path.join(OUT, "part3_all_runs.csv"), index=False)
    S3 = ALL3.groupby(["backbone", "method"])[["f1", "ece", "oe", "brier"]].agg(["mean", "count"]).round(4)
    S3.to_csv(os.path.join(OUT, "part3_summary.csv")); print(S3.to_string())
    T3 = tests(ALL3, "UC-Boruta", ["NeuroBoruta", "NeuroBoruta (shadows once)", "Boruta", "RFE", "AllFeatures"])
    T3.to_csv(os.path.join(OUT, "part3_tests.csv"), index=False); print(T3.to_string(index=False))
print(f"all done in {hours():.2f} h")
'''

code = head + TAIL
compile(code, "uc_paper_code.py", "exec")
open("scripts/uc_paper_code.py", "w", encoding="utf-8").write(code)

MD = r'''# FracAtlas: UC-Boruta on the paper's own backbones
Our selector comparison so far used modern backbones. This notebook runs the fixed UC-Boruta (p95) on the paper's 5 frozen backbones, using the features, selections and runs saved by our replication (`fracatlas-neuroboruta-replication`, v13) and by the fixed-shadows rerun (`fracatlas-nb-fixed-shadows`).

- **Part 1:** UC-Boruta on the 70% training part of the seed-42 split, the same protocol as every other selector in the replication.
- **Part 2:** every selector (UC-Boruta, UC-Boruta accepted only, NeuroBoruta, NeuroBoruta with shadows made once, Boruta, RFE, all features) scored with the same calibrated head on the 30 splits (`random_state = 1000 + r`). Wilcoxon tests, Bonferroni corrected.
- **Part 3:** UC-Boruta scored with the paper's classifier (Hyperband-tuned Keras MLP, trained exactly as in the replication), compared run by run with the replication's own results on the same splits.
'''
d = "kaggle_push_uc_paper"; os.makedirs(d, exist_ok=True)
nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5,
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": [MD], "id": "c00"},
                {"cell_type": "code", "metadata": {}, "source": [code], "id": "c01", "outputs": [], "execution_count": None}]}
json.dump(nb, open(f"{d}/fracatlas-uc-paper-backbones.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump({"id": "tarikasubhashhedaoo/fracatlas-uc-paper-backbones", "title": "FracAtlas UC Paper Backbones",
           "code_file": "fracatlas-uc-paper-backbones.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
           "kernel_sources": ["tarikasubhashhedaoo/fracatlas-neuroboruta-replication", "tarikasubhashhedaoo/fracatlas-nb-fixed-shadows"]},
          open(f"{d}/kernel-metadata.json", "w"))
print("wrote", d)
