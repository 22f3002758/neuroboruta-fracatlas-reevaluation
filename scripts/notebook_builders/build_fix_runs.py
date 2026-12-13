"""Builds the three Kaggle notebooks that address the open issues (24 November 2026).

1. kaggle_push_nb_fixed_shadows  (GPU): replication with NeuroBoruta's shadows made ONCE, as in the
   paper's Algorithm 2 (v13 made new shadows every round). Boruta, RFE and AllFeatures results are
   reused from the replication's v13 output; only NeuroBoruta is redone.
2. kaggle_push_fresh_a / _b  (CPU): the final pipeline on 10 never-used splits (seeds 2000-2009),
   with UC-Boruta nested inside each split. Also records UC-Boruta's accepted-only features
   (no lenient final rule), to test that fix.

Usage: python scripts/build_fix_runs.py   (run from F:\\Arup_research)
"""
import json, os, ast, subprocess, sys

def rep(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

def write_nb(d, name, cells, meta):
    os.makedirs(d, exist_ok=True)
    nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5, "cells": []}
    for i, (t, s) in enumerate(cells):
        c = {"cell_type": t, "metadata": {}, "source": [s], "id": f"c{i:02d}"}
        if t == "code":
            ast.parse(s); c.update(outputs=[], execution_count=None)
        nb["cells"].append(c)
    json.dump(nb, open(f"{d}/{name}.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(meta, open(f"{d}/kernel-metadata.json", "w"))
    print("built", d)

# ---------------------------------------------------------------- 1. GPU: fixed shadows
tmp = "kaggle_push_nb_fixed_shadows/_base.ipynb"
os.makedirs("kaggle_push_nb_fixed_shadows", exist_ok=True)
subprocess.run([sys.executable, "scripts/build_nb.py", tmp], check=True)
base = json.load(open(tmp, encoding="utf-8")); os.remove(tmp)
cells = [(c["cell_type"], "".join(c["source"])) for c in base["cells"]]

PURGE = r'''
# ---- Fixed-shadows rerun: forget the old NeuroBoruta results (shadows were remade every round) ----
# Boruta, RFE and AllFeatures are kept from the replication's v13 output. A flag file marks a backbone
# as already purged, so a resumed session (this notebook's own output attached) keeps the new results.
for bb in BACKBONES:
    d = os.path.join(RES, bb); flag = os.path.join(d, "fixed_shadows.flag")
    if not os.path.isdir(d) or os.path.exists(flag): continue
    for fn in ("selected.json", "arch.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            obj = json.load(open(p)); obj.pop("NeuroBoruta", None); json.dump(obj, open(p, "w"))
    p = os.path.join(d, "eval_runs.csv")
    if os.path.exists(p):
        er = pd.read_csv(p); er[er.method != "NeuroBoruta"].to_csv(p, index=False)
    p = os.path.join(d, "nb_state.json")
    if os.path.exists(p): os.remove(p)
    open(flag, "w").write("NeuroBoruta results removed; rerun with shadows made once\n")
    print("purged old NeuroBoruta results for", bb)
'''
RESUMED = 'print(f"Resumed {copied} saved files" if copied else "Starting fresh (no earlier output attached)")'
done = {"shadows": 0, "order": 0, "budget": 0, "purge": 0}
new = []
for t, s in cells:
    if t == "code":
        if "NB_REGEN_SHADOWS = True" in s:
            s = rep(s, "NB_REGEN_SHADOWS = True", "NB_REGEN_SHADOWS = False          # paper's Algorithm 2: shadows made once"); done["shadows"] += 1
            s = rep(s, 'BACKBONES = ["BiT", "ViT", "DenseNet121", "EfficientNetB0", "InceptionResNetV2"]',
                    'BACKBONES = ["EfficientNetB0", "DenseNet121", "InceptionResNetV2", "BiT", "ViT"]   # headline backbone first'); done["order"] += 1
            s = rep(s, "TIME_BUDGET_HOURS = 9.5 ", "TIME_BUDGET_HOURS = 10.0"); done["budget"] += 1
        if RESUMED in s:
            s = rep(s, RESUMED, RESUMED + "\n" + PURGE); done["purge"] += 1
    new.append((t, s))
assert all(v == 1 for v in done.values()), done
INTRO = ("# NeuroBoruta replication, rerun with shadows made once\n"
         "The paper's Algorithm 2 builds the noisy shadow features once and reuses them every round. "
         "The earlier replication (v13) remade them every round. This notebook reruns only NeuroBoruta "
         "(selection, Hyperband tuning and the 30 evaluation runs) with `NB_REGEN_SHADOWS = False`. "
         "Boruta, RFE and AllFeatures come unchanged from the replication's v13 output, so the comparison "
         "tables at the end mix the new NeuroBoruta rows with the old rows for the other methods. "
         "If the 12-hour limit stops it, attach this notebook's own output as the only input and run again.")
new = [("markdown", INTRO)] + new
write_nb("kaggle_push_nb_fixed_shadows", "fracatlas-nb-fixed-shadows", new, {
    "id": "tarikasubhashhedaoo/fracatlas-nb-fixed-shadows", "title": "FracAtlas NB Fixed Shadows",
    "code_file": "fracatlas-nb-fixed-shadows.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_internet": True,
    "dataset_sources": [], "competition_sources": [],
    "kernel_sources": ["tarikasubhashhedaoo/fracatlas-neuroboruta-replication"]})

# ---------------------------------------------------------------- 2. CPU: fresh splits
u = open("scripts/uc_fix.py", encoding="utf-8").read()
head = u[:u.index("t0 = time.time()")]
head = rep(head, "FEAT, V2, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)", '''import glob
def find(name): h = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)); assert h, name; return h[0]
BASE = ["ft_convnext_s", "ft_convnext_t512", "ft_convnext_t", "dinov2_b", "convnext_b"]
FPATH = {s: find(f"{s}.npz") for s in BASE}
OLD_SEL = json.load(open(find("uc_p95_selected_all5.json")))
OUT = "/kaggle/working/fresh_uc"; os.makedirs(OUT, exist_ok=True)
for f in glob.glob("/kaggle/input/**/fresh_uc/*.json", recursive=True):   # resume from an earlier session
    d = os.path.join(OUT, os.path.basename(f))
    if not os.path.exists(d): shutil.copy2(f, d)
print(FPATH)''')
head = rep(head, 'SETS = ["ft_convnext_t", "dinov2_b", "convnext_b"]\nVARIANTS = {"UC-p95": 95, "UC-p80": 80, "UC-p50": 50}   # null hit rate = 1 - perc/100', "")
# also return the features accepted by the binomial test (without the lenient final rule)
head = rep(head, '"rounds": n_it}', '"rounds": n_it, "accepted_idx": np.where(status == 1)[0].tolist()}')

t = open("scripts/ens5_tail.py", encoding="utf-8").read()
helpers = t[t.index("def fit_temp"):t.index("BASE = [")]

TAIL = r'''
# ===== Part 1: UC-Boruta (p95) re-run on the 70% training part of each FRESH split =====
T0 = time.time(); BUDGET_H = 10.5
F = {s: np.load(FPATH[s], allow_pickle=True) for s in BASE}
y = F[BASE[0]]["y"]
for s in BASE: assert (F[s]["ids"] == F[BASE[0]]["ids"]).all() and (F[s]["y"] == y).all(), s
X = {s: F[s]["X"].astype(np.float64) for s in BASE}
SPLIT = {r: train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SPLIT_SEED0 + r) for r in SPLITS}

def select(r, s):
    sp = os.path.join(OUT, f"sel_r{r}_{s}.json")
    if os.path.exists(sp): return json.load(open(sp))
    if (time.time() - T0) / 3600 > BUDGET_H: return None          # leave the rest for a resumed session
    tr = SPLIT[r][0]; lf = open(os.path.join(OUT, f"sel_r{r}_{s}.log"), "w")
    log = lambda m: (lf.write(m + "\n"), lf.flush())
    t = time.time(); sel, info = uc_boruta(X[s][tr], y[tr], 95, log)
    res = {"run": r, "seed": SPLIT_SEED0 + r, "feature_set": s, "selected": sel, "info": info, "minutes": (time.time() - t) / 60}
    json.dump(res, open(sp, "w")); log(f"selected {len(sel)} (accepted {len(info['accepted_idx'])}) in {res['minutes']:.1f} min"); lf.close()
    return res

tasks = sorted([(r, s) for r in SPLITS for s in BASE], key=lambda rs: -X[rs[1]].shape[1])   # largest first
res = Parallel(n_jobs=4, verbose=5)(delayed(select)(r, s) for r, s in tasks)
NSEL = {(x["run"], x["feature_set"]): x["selected"] for x in res if x}
ACC = {(x["run"], x["feature_set"]): x["info"]["accepted_idx"] for x in res if x}
print(f"selection: {len(NSEL)}/{len(tasks)} done in {(time.time() - T0) / 60:.1f} min")
cnt = pd.DataFrame([{"run": x["run"], "set": x["feature_set"], "kept": len(x["selected"]), "accepted": len(x["info"]["accepted_idx"])} for x in res if x])
print(cnt.pivot(index="run", columns="set", values=["kept", "accepted"]).to_string())
cnt.to_csv(os.path.join(OUT, f"feature_counts_{PART}.csv"), index=False)
assert len(NSEL) == len(tasks), "not finished: attach this notebook's output as input and run again"

# ===== Part 2: evaluate on each fresh split's test part (same head and ensembling as fracatlas-ens5) =====
''' + helpers + r'''
def one_run(r):
    tr, te = SPLIT[r]; seed = SEED + r; rows = []
    V = {}
    for s in BASE:
        V[s] = X[s].astype(np.float32)
        V["uc:" + s] = V[s][:, OLD_SEL[s]]                   # selected once on the seed-42 split (not nested)
        V["nested:" + s] = V[s][:, NSEL[(r, s)]]             # nested, current final rule
        acc = ACC[(r, s)] if len(ACC[(r, s)]) >= 2 else NSEL[(r, s)]   # fallback if (almost) nothing accepted
        V["strict:" + s] = V[s][:, acc]                      # nested, accepted by the binomial test only
    Z = {k: head_val_test(M[tr], y[tr], M[te], seed) for k, M in V.items()}
    v = Z[BASE[0]][2]; yv, yt = y[tr][v], y[te]
    def add(name, zv, zt, n):
        pt, thr = combine(zv, zt, yv); row = metrics(yt, pt, thr); row.update(method=name, run=r, seed=SPLIT_SEED0 + r, n_features=n); rows.append(row)
    for k in V: add(k, Z[k][0], Z[k][1], V[k].shape[1])
    for tag, pre in [("all features", ""), ("uc (not nested)", "uc:"), ("nested uc", "nested:"), ("nested uc, accepted only", "strict:")]:
        ks = [pre + s for s in BASE]
        add("avg:all5 " + tag, np.mean([Z[k][0] for k in ks], 0), np.mean([Z[k][1] for k in ks], 0), sum(V[k].shape[1] for k in ks))
    return rows

out = Parallel(n_jobs=4, verbose=5)(delayed(one_run)(r) for r in SPLITS)
runs = pd.DataFrame([row for rr in out for row in rr]); runs.to_csv(os.path.join(OUT, f"fresh_runs_{PART}.csv"), index=False)
summ = runs.groupby("method")[["f1", "f1_at_05", "f1_fractured", "auroc", "ece", "oe", "brier", "n_features"]].mean().sort_values("f1", ascending=False)
pd.set_option("display.width", 250); print(summ.round(4).to_string())
print(runs[runs.method.str.startswith("avg:")].pivot(index="run", columns="method", values="f1").round(4).to_string())
print(f"all done in {(time.time() - T0) / 3600:.2f} h")
'''

MD = ("# Fresh-split check (CPU only), part {part}: split seeds {lo}-{hi}\n"
      "The final pipeline is scored on splits that were never used while building it (seeds 2000 onwards; "
      "all earlier work used seeds 1000-1029). UC-Boruta (p95) is re-run on each split's 70% training part (nested). "
      "Four versions of the 5-model ensemble are scored: all features, the earlier non-nested selection, nested UC-Boruta, "
      "and nested UC-Boruta keeping only the features accepted by its binomial test (no lenient final rule). "
      "Head, ensembling and code are unchanged from `fracatlas-ens5` and `fracatlas-nested-uc`.")

for part, splits in [("a", range(0, 5)), ("b", range(5, 10))]:
    pre = ("import os\nos.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'\n"
           f"import shutil\nSPLITS = {list(splits)}; PART = '{part}'; SPLIT_SEED0 = 2000\n")
    write_nb(f"kaggle_push_fresh_{part}", f"fracatlas-fresh-{part}",
             [("markdown", MD.format(part=part, lo=2000 + splits[0], hi=2000 + splits[-1])), ("code", pre + head + TAIL)], {
        "id": f"tarikasubhashhedaoo/fracatlas-fresh-{part}", "title": f"FracAtlas Fresh {part}",
        "code_file": f"fracatlas-fresh-{part}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_internet": False,
        "dataset_sources": ["tarikasubhashhedaoo/fracatlas-better-resume", "tarikasubhashhedaoo/fracatlas-ft-big-features"],
        "competition_sources": [], "kernel_sources": ["tarikasubhashhedaoo/fracatlas-ens5"]})
