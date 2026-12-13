"""Builds two Kaggle CPU notebooks for nested UC-Boruta: features re-selected inside each evaluation split.
Part a = splits 0-4, part b = splits 5-9. They run at the same time.
Usage: python scripts/build_nested_uc.py   (run from F:\\Arup_research)
"""
import json, os, ast

def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

u = open("scripts/uc_fix.py", encoding="utf-8").read()
head = u[:u.index("t0 = time.time()")]
head = rep(head, "FEAT, V2, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)", '''import glob
def find(name): h = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)); assert h, name; return h[0]
BASE = ["ft_convnext_s", "ft_convnext_t512", "ft_convnext_t", "dinov2_b", "convnext_b"]
FPATH = {s: find(f"{s}.npz") for s in BASE}
OLD_SEL = json.load(open(find("uc_p95_selected_all5.json")))
OUT = "/kaggle/working/nested_uc"; os.makedirs(OUT, exist_ok=True)
for f in glob.glob("/kaggle/input/**/nested_uc/*.json", recursive=True):   # resume from an earlier session
    d = os.path.join(OUT, os.path.basename(f))
    if not os.path.exists(d): shutil.copy2(f, d)
print(FPATH)''')
head = rep(head, 'SETS = ["ft_convnext_t", "dinov2_b", "convnext_b"]\nVARIANTS = {"UC-p95": 95, "UC-p80": 80, "UC-p50": 50}   # null hit rate = 1 - perc/100', "")

t = open("scripts/ens5_tail.py", encoding="utf-8").read()
helpers = t[t.index("def fit_temp"):t.index("BASE = [")]

TAIL = r'''
# ===== Part 1: UC-Boruta (p95) re-run on the 70% training part of each evaluation split =====
T0 = time.time(); BUDGET_H = 10.5
F = {s: np.load(FPATH[s], allow_pickle=True) for s in BASE}
y = F[BASE[0]]["y"]
for s in BASE: assert (F[s]["ids"] == F[BASE[0]]["ids"]).all() and (F[s]["y"] == y).all(), s
X = {s: F[s]["X"].astype(np.float64) for s in BASE}
SPLIT = {r: train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r) for r in SPLITS}

def select(r, s):
    sp = os.path.join(OUT, f"sel_r{r}_{s}.json")
    if os.path.exists(sp): return json.load(open(sp))
    if (time.time() - T0) / 3600 > BUDGET_H: return None          # leave the rest for a resumed session
    tr = SPLIT[r][0]; lf = open(os.path.join(OUT, f"sel_r{r}_{s}.log"), "w")
    log = lambda m: (lf.write(m + "\n"), lf.flush())
    t = time.time(); sel, info = uc_boruta(X[s][tr], y[tr], 95, log)
    res = {"run": r, "feature_set": s, "selected": sel, "info": info, "minutes": (time.time() - t) / 60}
    json.dump(res, open(sp, "w")); log(f"selected {len(sel)} in {res['minutes']:.1f} min"); lf.close()
    return res

tasks = sorted([(r, s) for r in SPLITS for s in BASE], key=lambda rs: -X[rs[1]].shape[1])   # largest first
res = Parallel(n_jobs=4, verbose=5)(delayed(select)(r, s) for r, s in tasks)
NSEL = {(x["run"], x["feature_set"]): x["selected"] for x in res if x}
print(f"selection: {len(NSEL)}/{len(tasks)} done in {(time.time() - T0) / 60:.1f} min")
print(pd.DataFrame([{"run": x["run"], "set": x["feature_set"], "n": len(x["selected"]), "min": round(x["minutes"], 1)} for x in res if x])
      .pivot(index="run", columns="set", values="n").to_string())
assert len(NSEL) == len(tasks), "not finished: attach this notebook's output as input and run again"

# ===== Part 2: evaluate on each split's test part (same head and ensembling as fracatlas-ens5) =====
''' + helpers + r'''
def one_run(r):
    tr, te = SPLIT[r]; seed = SEED + r; rows = []
    V = {}
    for s in BASE:
        V[s] = X[s].astype(np.float32)
        V["uc:" + s] = V[s][:, OLD_SEL[s]]                   # selected once on the seed-42 split (not nested)
        V["nested:" + s] = V[s][:, NSEL[(r, s)]]             # selected on this split's training part only
    Z = {k: head_val_test(M[tr], y[tr], M[te], seed) for k, M in V.items()}
    v = Z[BASE[0]][2]; yv, yt = y[tr][v], y[te]
    def add(name, zv, zt, n):
        pt, thr = combine(zv, zt, yv); row = metrics(yt, pt, thr); row.update(method=name, run=r, n_features=n); rows.append(row)
    for k in V: add(k, Z[k][0], Z[k][1], V[k].shape[1])
    for tag, pre in [("all features", ""), ("uc (not nested)", "uc:"), ("nested uc", "nested:")]:
        ks = [pre + s for s in BASE]
        add("avg:all5 " + tag, np.mean([Z[k][0] for k in ks], 0), np.mean([Z[k][1] for k in ks], 0), sum(V[k].shape[1] for k in ks))
    return rows

out = Parallel(n_jobs=4, verbose=5)(delayed(one_run)(r) for r in SPLITS)
runs = pd.DataFrame([row for rr in out for row in rr]); runs.to_csv(os.path.join(OUT, f"nested_runs_{PART}.csv"), index=False)
summ = runs.groupby("method")[["f1", "f1_fractured", "auroc", "ece", "brier", "n_features"]].mean().sort_values("f1", ascending=False)
pd.set_option("display.width", 250); print(summ.round(4).to_string())
print(runs[runs.method.str.startswith("avg:")].pivot(index="run", columns="method", values="f1").round(4).to_string())
print(f"all done in {(time.time() - T0) / 3600:.2f} h")
'''

MD = ("# Nested UC-Boruta (CPU only), part {part}: splits {lo}-{hi}\n"
      "UC-Boruta (p95) is re-run on the 70% training part of each evaluation split, so feature selection never sees that split's test part. "
      "The 5-model ensemble is then scored with nested features, with the earlier (not nested) features, and with all features, using the same head and splits as `fracatlas-ens5`.")

for part, splits in [("a", range(0, 5)), ("b", range(5, 10))]:
    pre = ("import os\nos.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'\n"
           f"import shutil\nSPLITS = {list(splits)}; PART = '{part}'\n")
    code = pre + head + TAIL
    ast.parse(code)
    d = f"kaggle_push_nested_uc_{part}"; os.makedirs(d, exist_ok=True)
    nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5,
          "cells": [{"cell_type": "markdown", "metadata": {}, "source": [MD.format(part=part, lo=splits[0], hi=splits[-1])], "id": "c00"},
                    {"cell_type": "code", "metadata": {}, "source": [code], "id": "c01", "outputs": [], "execution_count": None}]}
    json.dump(nb, open(f"{d}/fracatlas-nested-uc-{part}.ipynb", "w", encoding="utf-8"), indent=1)
    json.dump({"id": f"tarikasubhashhedaoo/fracatlas-nested-uc-{part}", "title": f"FracAtlas Nested UC {part}",
               "code_file": f"fracatlas-nested-uc-{part}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": False, "enable_internet": False,
               "dataset_sources": ["tarikasubhashhedaoo/fracatlas-better-resume", "tarikasubhashhedaoo/fracatlas-ft-big-features"],
               "competition_sources": [], "kernel_sources": ["tarikasubhashhedaoo/fracatlas-ens5"]},
              open(f"{d}/kernel-metadata.json", "w"))
    print("built", d)
