"""Builds kaggle_push_figdata/: saves per-image test probabilities for the paper's figures (Kaggle CPU).
Part 1: our 5 heads and the 5-model average, all features, 30 splits, without (A) and with (B) temperature scaling.
Part 2: the paper's setup, EfficientNetB0 + NeuroBoruta / all features, the replication's tuned Keras MLP, A and B.
These give reliability diagrams, pooled confusion matrices and bootstrap confidence intervals.
The helpers (metrics, head, temperature fit, Keras fit) are copied unchanged from scripts/ts_code.py,
so the numbers must match fracatlas-temperature-scaling run for run (checked at the end of each part).
Usage: python scripts/build_figdata.py   (run from F:\\Arup_research; needs scripts/ts_code.py from build_ts.py)
Local smoke test of part 1: FD_SMOKE=1 FD_IN=kaggle_datasets python scripts/figdata_code.py
"""
import json, os

TS = open(os.path.join("scripts", "ts_code.py"), encoding="utf-8").read()
HEAD = TS[:TS.index("p1_path = ")]                       # imports, metrics, head_raw
KERAS = TS[TS.index("    import tensorflow as tf"):TS.index("    p2_path = ")]   # Keras helpers (indented 4)
for a, b in [("TS_SMOKE", "FD_SMOKE"), ("TS_IN", "FD_IN"), ("TS_OUT", "FD_OUT"),
             ('"/kaggle/working/ts"', '"/kaggle/working/figdata"'), ('"ts_smoke"', '"fd_smoke"'),
             ('BACKBONES = ["EfficientNetB0", "DenseNet121", "InceptionResNetV2", "BiT", "ViT"]', 'BACKBONES = ["EfficientNetB0"]')]:
    assert a in HEAD, a; HEAD = HEAD.replace(a, b)

MD = r'''# FracAtlas: per-image predictions for the paper's figures
Saves the test-set probability of every image on the usual 30 splits (`random_state = 1000 + r`, 70/30), so that reliability diagrams, pooled confusion matrices and confidence intervals can be drawn. No new method: the code is the same as `fracatlas-temperature-scaling`.

- **Part 1, our pipeline:** the 5 heads and their equal average, all features. A = no scaling, B = temperature scaling fitted on the validation slice. The tuned threshold of version C is saved per split.
- **Part 2, the paper's setup:** EfficientNetB0 + NeuroBoruta and all features, with the replication's tuned Keras network. A = as the paper, B = plus temperature scaling.
'''

TAIL = r'''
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
bins_table(P1, ["run"], pc1).groupby(["col", "bin"]).first().reset_index()  # (per-run table not saved)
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
''' + KERAS + r'''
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
'''
CODE = HEAD + TAIL
CODE = CODE.replace('bins_table(P1, ["run"], pc1).groupby(["col", "bin"]).first().reset_index()  # (per-run table not saved)\n', "")

d = "kaggle_push_figdata"; os.makedirs(d, exist_ok=True)
nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5,
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": [MD], "id": "c00"},
                {"cell_type": "code", "metadata": {}, "source": [CODE], "id": "c01", "outputs": [], "execution_count": None}]}
json.dump(nb, open(f"{d}/fracatlas-figure-data.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump({"id": "tarikasubhashhedaoo/fracatlas-figure-data", "title": "FracAtlas Figure Data",
           "code_file": "fracatlas-figure-data.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_internet": False,
           "dataset_sources": ["tarikasubhashhedaoo/fracatlas-better-resume", "tarikasubhashhedaoo/fracatlas-ft-big-features"],
           "competition_sources": [], "kernel_sources": ["tarikasubhashhedaoo/fracatlas-neuroboruta-replication",
                                                         "tarikasubhashhedaoo/fracatlas-temperature-scaling"]},
          open(f"{d}/kernel-metadata.json", "w"))
open(os.path.join("scripts", "figdata_code.py"), "w", encoding="utf-8").write(CODE)
print("wrote", d)
