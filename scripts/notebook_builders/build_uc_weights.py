"""Builds kaggle_push_uc_weights/: UC-Boruta (p95) under 7 damage-weight settings (Brier, ECE, 1 - F1).
Plan: 2_reports/run_plans/fracatlas-uc-weights.md
Part 1: fine-tuned ConvNeXt-Tiny, DINOv2, ConvNeXt-Base (the sets behind "UC-Boruta beats NeuroBoruta").
Part 2: EfficientNetB0 (the paper's best backbone, replication v13 features).
Weights enter only after the damage is measured, so settings with the same active features share one damage pass
per round. The result is identical to separate runs (checked by UCW_EQUIV=1).
Usage: python scripts/build_uc_weights.py   (run from F:\\Arup_research)
Local tests:
  UCW_EQUIV=1 python -I scripts/uc_weights_code.py      shared vs separate runs give identical hits and status
  UCW_SMOKE=1 python -I scripts/uc_weights_code.py      whole pipeline, 2 rounds, 2 splits
"""
import json, os

def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

u = open("scripts/uc_fix.py", encoding="utf-8").read()
head = u[:u.index("def job(")]
head = rep(head, "FEAT, V2, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)", "")
head = rep(head, 'SETS = ["ft_convnext_t", "dinov2_b", "convnext_b"]\nVARIANTS = {"UC-p95": 95, "UC-p80": 80, "UC-p50": 50}   # null hit rate = 1 - perc/100', "")

TAIL = r'''
# ======================= v14: damage-weight sensitivity =======================
import glob, shutil
SMOKE, EQUIV = os.environ.get("UCW_SMOKE") == "1", os.environ.get("UCW_EQUIV") == "1"
KAGGLE = os.path.isdir("/kaggle/input")
ROOTS = ["/kaggle/input"] if KAGGLE else os.environ.get("UCW_IN", "kaggle_datasets;results/replication/v13_final;results/replication/uc_paper_backbones").split(";")
OUT = "/kaggle/working/uc_weights" if KAGGLE else os.environ.get("UCW_OUT", "uc_weights_smoke"); os.makedirs(OUT, exist_ok=True)
PERC = 95
WEIGHTS = {"W1 (0.6,0.2,0.2) current": (0.6, 0.2, 0.2), "W2 Brier only": (1.0, 0.0, 0.0), "W3 ECE only": (0.0, 1.0, 0.0),
           "W4 F1 only": (0.0, 0.0, 1.0), "W5 equal": (1 / 3, 1 / 3, 1 / 3), "W6 ECE heavy": (0.2, 0.6, 0.2),
           "W7 F1 heavy": (0.2, 0.2, 0.6)}
W1 = "W1 (0.6,0.2,0.2) current"
T0 = time.time(); BUDGET_H = 11.0; hours = lambda: (time.time() - T0) / 3600

def damage(X, y, act, it):
    """One UC-Boruta round, copied line by line from uc_boruta (same rng use), returning the 3 x 2k damage rows."""
    n = len(y); k = len(act); rng = np.random.default_rng(SEED + it)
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
    return dmg

def uc_multi(X, y, perc, weights, log, state_path=None, max_iter=None):
    """UC-Boruta for several weight settings at once. Settings whose active features match share one damage pass."""
    max_iter = max_iter or UC_MAX_ITER
    d = X.shape[1]; p0 = 1 - perc / 100; names = list(weights)
    hits = {w: np.zeros(d, int) for w in names}; status = {w: np.zeros(d, int) for w in names}
    n_it = {w: 0 for w in names}; start = 0; passes = 0
    if state_path and os.path.exists(state_path):   # resume after a session ended
        s = np.load(state_path, allow_pickle=True)
        start, passes = int(s["next_it"]), int(s["passes"])
        for i, w in enumerate(names): hits[w], status[w], n_it[w] = s["hits"][i], s["status"][i], int(s["n_it"][i])
        log(f"resumed at round {start + 1}")
    for it in range(start, max_iter):
        live = [w for w in names if (status[w] == 0).any()]
        if not live: break
        groups = {}
        for w in live:
            act = np.where(status[w] >= 0)[0]; groups.setdefault(act.tobytes(), (act, []))[1].append(w)
        t = time.time()
        for act, ws in groups.values():
            dmg = damage(X, y, act, it); passes += 1; k = len(act)
            for w in ws:
                score = sum(wt * minmax(r) for wt, r in zip(weights[w], dmg))
                hits[w][act] += score[:k] > np.percentile(score[k:], perc)
                status[w] = decide(hits[w], it + 1, status[w], UC_ALPHA, p0); n_it[w] = it + 1
        if state_path:
            np.savez(state_path, next_it=it + 1, passes=passes, hits=np.array([hits[w] for w in names]),
                     status=np.array([status[w] for w in names]), n_it=np.array([n_it[w] for w in names]))
        if it % 10 == 0 or it == max_iter - 1:
            log(f"round {it + 1}: {len(groups)} damage pass(es) for {len(live)} settings ({time.time() - t:.0f}s); "
                + "; ".join(f"{w.split()[0]} acc {(status[w] == 1).sum()} rej {(status[w] == -1).sum()}" for w in names))
    out = {}
    for w in names:
        keep = (status[w] == 1) | ((status[w] == 0) & (hits[w] / max(n_it[w], 1) > p0))
        out[w] = (np.where(keep)[0].tolist(), {"accepted": int((status[w] == 1).sum()), "rejected": int((status[w] == -1).sum()),
                                               "tentative_kept": int(keep.sum() - (status[w] == 1).sum()), "rounds": n_it[w]})
    return out, passes

if EQUIV:
    # Shared run vs one separate original uc_boruta run per setting. p50 on 8 features so that rejections happen
    # and the groups split; p95 on 24 features for the real setting.
    d = np.load(os.path.join(ROOTS[0], "fracatlas-better-resume/better_results/features/ft_convnext_t.npz"))
    X, y = d["X"].astype(np.float64), d["y"].astype(int)
    a, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEL_SPLIT_SEED)
    rows = np.random.default_rng(0).choice(a, 900, replace=False)
    ok = True
    for perc, nf, iters in [(50, 8, 12), (95, 24, 3)]:
        Xs, ys = X[rows][:, :nf], y[rows]; UC_MAX_ITER = iters
        multi, passes = uc_multi(Xs, ys, perc, WEIGHTS, print)
        for w, wt in WEIGHTS.items():
            UC_WEIGHTS = wt; sep = uc_boruta(Xs, ys, perc, lambda m: None)
            same = sep[0] == multi[w][0] and sep[1]["accepted"] == multi[w][1]["accepted"]
            ok &= same; print(f"p{perc} {w:28s} separate {len(sep[0]):3d} kept, shared {len(multi[w][0]):3d} kept, identical={same} {multi[w][1]}")
        print(f"p{perc}: {passes} damage passes for {len(WEIGHTS)} settings x {iters} rounds")
    print("EQUIVALENCE", "PASSED" if ok else "FAILED"); sys.exit(0 if ok else 1)

def find(pattern, exclude=("earlier_attempts", "fixed_shadows")):
    hits = sorted({p for r in ROOTS for p in glob.glob(os.path.join(r, "**", pattern), recursive=True)
                   if not any(e in p.replace("\\", "/") for e in exclude)})
    return hits

for f in glob.glob("/kaggle/input/**/uc_weights/*", recursive=True):   # resume from an earlier session
    dst = os.path.join(OUT, os.path.basename(f))
    if os.path.isfile(f) and not os.path.exists(dst): shutil.copy2(f, dst)

# ---------- inputs ----------
SETS = {}
for fs in ["ft_convnext_t", "dinov2_b", "convnext_b"]:
    p = find(f"{fs}.npz"); assert len(p) >= 1, fs; d = np.load(p[0], allow_pickle=True)
    SETS[fs] = (d["X"].astype(np.float64), d["y"].astype(int))
p = [x for x in find("EfficientNetB0/features.npz") if os.path.basename(os.path.dirname(os.path.dirname(x))) in ("results", "v13_final") or KAGGLE]
fx = [x for x in p if not os.path.exists(os.path.join(os.path.dirname(x), "fixed_shadows.flag"))]
assert len(fx) >= 1, p; d = np.load(fx[0]); SETS["EfficientNetB0"] = (d["X"].astype(np.float64), d["y"].astype(int))
print("inputs:", {k: v[0].shape for k, v in SETS.items()})

REF = {}   # comparison runs on the same 30 splits with the same head
for fs in ["ft_convnext_t", "dinov2_b", "convnext_b"]:
    r = pd.read_csv((lambda h: h[0] if len(h) == 1 else sys.exit(f"eval_runs for {fs}: {h}"))(find(f"{fs}/eval_runs.csv"))); REF[fs] = r[r.method.isin(["NeuroBoruta", "Boruta", "RFE", "AllFeatures"])]
r = pd.read_csv(find("uc_paper/part2_runs.csv")[0]); r = r[r.backbone == "EfficientNetB0"].copy(); r["feature_set"] = "EfficientNetB0"
REF["EfficientNetB0"] = r[r.method.isin(["NeuroBoruta", "Boruta", "RFE", "AllFeatures"])]
OLD = json.load(open(find("uc_p95_selected.json")[0]))                     # v3 UC-p95 selections (W1)
OLD["EfficientNetB0"] = json.load(open(find("uc_paper/sel_EfficientNetB0.json")[0]))["selected"]

ORDER = ["EfficientNetB0", "convnext_b", "ft_convnext_t", "dinov2_b"]
if SMOKE: ORDER, EVAL_RUNS, UC_MAX_ITER = ["EfficientNetB0", "ft_convnext_t"], 2, 2

# ---------- Part 1+2a: selection, all 7 settings per feature set ----------
def select(fs):
    sp = os.path.join(OUT, f"sel_{fs}.json")
    if os.path.exists(sp): return json.load(open(sp))
    X, y = SETS[fs]
    a, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEL_SPLIT_SEED)
    lf = open(os.path.join(OUT, f"sel_{fs}.log"), "a"); log = lambda m: (lf.write(m + "\n"), lf.flush())
    t = time.time(); res, passes = uc_multi(X[a], y[a], PERC, WEIGHTS, log, os.path.join(OUT, f"state_{fs}.npz"))
    out = {"feature_set": fs, "minutes": (time.time() - t) / 60, "damage_passes": passes,
           "selected": {w: s for w, (s, _) in res.items()}, "info": {w: i for w, (_, i) in res.items()}}
    json.dump(out, open(sp, "w")); log(f"done in {out['minutes']:.1f} min, {passes} damage passes"); lf.close(); return out

SEL = {x["feature_set"]: x for x in Parallel(n_jobs=4 if KAGGLE else 2, verbose=5)(delayed(select)(fs) for fs in ORDER)}
print(f"selection done at {hours():.2f} h")

jac = lambda a, b: len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)
rows = []
for fs in ORDER:
    for w in WEIGHTS:
        s = SEL[fs]["selected"][w]
        rows.append({"feature_set": fs, "weights": w, "n_features": len(s), "jaccard_vs_W1": round(jac(s, SEL[fs]["selected"][W1]), 3),
                     **{k: v for k, v in SEL[fs]["info"][w].items()}})
CNT = pd.DataFrame(rows); CNT.to_csv(os.path.join(OUT, "feature_counts.csv"), index=False); print(CNT.to_string(index=False))
if not SMOKE:   # reproduction check: W1 must match the original runs
    for fs in ORDER:
        j = jac(SEL[fs]["selected"][W1], OLD[fs]); print(f"REPRODUCTION {fs}: Jaccard(W1, original) = {j:.4f} "
                                                        f"({len(SEL[fs]['selected'][W1])} vs {len(OLD[fs])})", "OK" if j == 1 else "DIFFERS")

# ---------- evaluation on the 30 splits, same head as every other method ----------
def ev(fs, r):
    X, y = SETS[fs]; out = []
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
    cache = {}
    for w in WEIGHTS:
        c = SEL[fs]["selected"][w]; key = tuple(c)
        if key not in cache: cache[key] = head_fit_predict(X[tr][:, c], y[tr], X[te][:, c], SEED + r)
        p, thr = cache[key]; row = metrics(y[te], p, thr); pred = (p >= 0.5).astype(int); yt = y[te]
        row.update(sens_05=float((pred[yt == 1] == 1).mean()), spec_05=float((pred[yt == 0] == 0).mean()),
                   feature_set=fs, method=w, run=r, n_features=len(c)); out.append(row)
    return out

ep = os.path.join(OUT, "eval_runs.csv")
if os.path.exists(ep): EV = pd.read_csv(ep)
else:
    res = Parallel(n_jobs=4 if KAGGLE else 2, verbose=5)(delayed(ev)(fs, r) for fs in ORDER for r in range(EVAL_RUNS))
    EV = pd.DataFrame([x for rr in res for x in rr]); EV.to_csv(ep, index=False)
print(f"evaluation done at {hours():.2f} h")

ALL = pd.concat([EV] + [REF[fs][REF[fs].run < EVAL_RUNS] for fs in ORDER], ignore_index=True)
ALL.to_csv(os.path.join(OUT, "all_runs.csv"), index=False)
SUM = (ALL.groupby(["feature_set", "method"]).agg(n_features=("n_features", "mean"), f1=("f1", "mean"), f1_sd=("f1", "std"),
       auroc=("auroc", "mean"), ece=("ece", "mean"), brier=("brier", "mean"), runs=("run", "count")).reset_index()
       .sort_values(["feature_set", "f1"], ascending=[True, False]))
SUM.to_csv(os.path.join(OUT, "summary.csv"), index=False); print(SUM.round(4).to_string(index=False))

T = []
for fs in ORDER:
    Q = ALL[ALL.feature_set == fs]
    for w in WEIGHTS:
        A = Q[Q.method == w].set_index("run")
        for o in ["NeuroBoruta", "AllFeatures"]:
            B = Q[Q.method == o].set_index("run"); j = A.index.intersection(B.index); row = {"feature_set": fs, "weights": w, "vs": o}
            for k in ["f1", "ece", "brier"]:
                dd = A.loc[j, k] - B.loc[j, k]; row[f"{k} diff"] = dd.mean()
                try: row[f"{k} adj p"] = min(1.0, wilcoxon(dd).pvalue * 2 * len(WEIGHTS)) if (dd != 0).any() else 1.0
                except ValueError: row[f"{k} adj p"] = 1.0
            T.append(row)
T = pd.DataFrame(T); T.to_csv(os.path.join(OUT, "tests.csv"), index=False); print(T.round(4).to_string(index=False))

# decision rule from the plan: UC-Boruta beats NeuroBoruta significantly on all 3 Part 1 sets under >= 6 of 7 settings
nb = T[(T.vs == "NeuroBoruta") & T.feature_set.isin(["ft_convnext_t", "dinov2_b", "convnext_b"])]
wins = nb.assign(win=(nb["f1 diff"] > 0) & (nb["f1 adj p"] < 0.05)).groupby("weights").win.all()
n = int(wins.sum()); print("settings where UC-Boruta wins on all 3 sets:", n, "of", len(WEIGHTS))
print("DECISION:", "holds" if n >= 6 else ("partly holds" if n >= 1 else "does not hold"))
print(f"all done in {hours():.2f} h")
'''

code = head + TAIL
compile(code, "uc_weights_code.py", "exec")
open("scripts/uc_weights_code.py", "w", encoding="utf-8").write(code)

MD = r'''# FracAtlas: UC-Boruta damage-weight sensitivity (v14)
UC-Boruta scores each column by a weighted sum of the damage to Brier score, ECE and F1. The paper uses weights 0.6/0.2/0.2, set by hand. This notebook re-runs UC-Boruta (p95) under 7 weight settings, fixed in advance, and scores every selection with the same calibrated head on the same 30 splits (`random_state = 1000 + r`) as NeuroBoruta, Boruta, RFE and all features.

- Feature sets: fine-tuned ConvNeXt-Tiny, DINOv2, ConvNeXt-Base, and EfficientNetB0 (the paper's best backbone).
- The weights enter only after the damage is measured, so settings with the same active features share one damage pass per round. The result is identical to running each setting on its own.
- Plan and decision rule: `2_reports/run_plans/fracatlas-uc-weights.md`.
'''
d = "kaggle_push_uc_weights"; os.makedirs(d, exist_ok=True)
nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5,
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": [MD], "id": "c00"},
                {"cell_type": "code", "metadata": {}, "source": [code], "id": "c01", "outputs": [], "execution_count": None}]}
json.dump(nb, open(f"{d}/fracatlas-uc-weights.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump({"id": "tarikasubhashhedaoo/fracatlas-uc-weights", "title": "FracAtlas UC Weights",
           "code_file": "fracatlas-uc-weights.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_internet": False,
           "dataset_sources": ["tarikasubhashhedaoo/fracatlas-better-resume", "tarikasubhashhedaoo/fracatlas-v2-eval-runs",
                               "tarikasubhashhedaoo/fracatlas-uc-selected"], "competition_sources": [],
           "kernel_sources": ["tarikasubhashhedaoo/fracatlas-neuroboruta-replication", "tarikasubhashhedaoo/fracatlas-uc-paper-backbones"]},
          open(f"{d}/kernel-metadata.json", "w"))
print("wrote", d)
