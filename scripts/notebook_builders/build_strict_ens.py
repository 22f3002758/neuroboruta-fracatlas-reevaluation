"""Builds kaggle_push_strict_ens/: strict end-to-end check of the 5-model ensemble (GPU).
Usage: python scripts/build_strict_ens.py   (run from F:\\Arup_research)
"""
import json, os, ast

MD = r'''# FracAtlas: strict end-to-end check of the 5-model ensemble
For evaluation splits 0-4 (`random_state = 1000 + r`, 70/30), every model is trained only on that split's training part.

- **Fine-tuned models:** ConvNeXt-Tiny-384 (original recipe) and ConvNeXt-Tiny-512 (stronger recipe) are fine-tuned from scratch on the 85% `fit` part. ConvNeXt-Small logits come from the earlier `fracatlas-ft-big` strict run, which used the same splits; this is checked in code.
- **Frozen models (DINOv2, ConvNeXt-Base):** the same classifier head, trained on the `fit` part only.
- **Ensemble:** every model's temperature, the ensemble temperature and the F1 threshold are fitted on the 15% `cal` part. The test part is used only for scoring.
- **Fully strict version:** the frozen heads use all features.
- **Second version:** the frozen heads use the UC-Boruta (p95) features, which were selected on the seed-42 split. That selection is not nested, so this version is labelled "UC (not nested)".
'''

CODE = r'''
import os, glob, time, json, shutil, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, timm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from scipy.optimize import minimize_scalar
from PIL import Image, ImageFile
import torchvision.transforms as T
ImageFile.LOAD_TRUNCATED_IMAGES = True

SPLITS, SEED, FT_LR, FT_BATCH = 5, 42, 1e-4, 32
HEAD_MLPS, HEAD_HIDDEN, HEAD_VAL, ECE_BINS = 3, (256,), 0.2, 10
JOBS = [  # (name, timm id, size, epochs, recipe)
    ("strict_convnext_t512", "convnext_tiny.fb_in22k_ft_in1k", 512, 12, "big"),
    ("strict_convnext_t",    "convnext_tiny.fb_in22k_ft_in1k", 384, 12, "v1"),
]
OUT = "/kaggle/working/strict_ens"; os.makedirs(OUT, exist_ok=True)
assert torch.cuda.is_available(), "attach a GPU"
T0 = time.time(); hours = lambda: (time.time() - T0) / 3600
print("GPU:", torch.cuda.get_device_name(0))

for f in glob.glob("/kaggle/input/**/strict_ens/*", recursive=True):   # resume
    d = os.path.join(OUT, os.path.basename(f))
    if os.path.isfile(f) and not os.path.exists(d): shutil.copy2(f, d)

CSV = [p for p in glob.glob("/kaggle/input/**/dataset.csv", recursive=True)][0]; ROOT = os.path.dirname(CSV)
by_name = {}
for p in sorted(glob.glob(os.path.join(ROOT, "**", "*"), recursive=True),
                key=lambda p: (0 if (os.sep + "images" + os.sep) in p else 1, p)):
    if p.lower().endswith((".jpg", ".jpeg", ".png")): by_name.setdefault(os.path.basename(p), p)
meta = pd.read_csv(CSV); meta["path"] = meta["image_id"].map(by_name)
meta = meta.dropna(subset=["path"]).sort_values("image_id").reset_index(drop=True)
y_all = meta["fractured"].astype(int).values
print(f"Images: {len(meta)} | fractured: {y_all.sum()}")

def find(pat): h = sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True)); assert h, pat; return h[0]
S_STATE = np.load(find("strict_convnext_s_state.npz"))
FROZEN = {s: np.load(find(f"{s}.npz"), allow_pickle=True) for s in ["dinov2_b", "convnext_b"]}
for s, d in FROZEN.items(): assert (d["ids"] == meta.image_id.values).all() and (d["y"] == y_all).all(), s
UC = json.load(open(find("uc_p95_selected.json")))
SPL = []
for r in range(SPLITS):
    tr, te = train_test_split(np.arange(len(y_all)), test_size=0.3, stratify=y_all, random_state=1000 + r)
    fit, cal = train_test_split(tr, test_size=0.15, stratify=y_all[tr], random_state=r)
    assert (S_STATE[f"cal_{r}"] == cal).all() and (S_STATE[f"te_{r}"] == te).all(), f"ConvNeXt-Small split {r} differs"
    SPL.append((fit, cal, te))
print("splits match the ConvNeXt-Small strict run")

_cache = {}
def cache(size):
    c = int(size * 1.1)
    if c not in _cache:
        _cache.clear(); t = time.time()
        _cache[c] = np.stack([np.asarray(Image.open(p).convert("RGB").resize((c, c), Image.BILINEAR)) for p in meta.path])
        print(f"cached images at {c}px in {time.time() - t:.0f}s")
    return _cache[c]
norm = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
class DS(torch.utils.data.Dataset):
    def __init__(self, arr, idx, tf): self.arr, self.idx, self.tf = arr, idx, tf
    def __len__(self): return len(self.idx)
    def __getitem__(self, k): i = self.idx[k]; return self.tf(Image.fromarray(self.arr[i])), int(y_all[i])

def finetune(model_id, size, epochs, recipe, idx_tr, idx_ev, seed):
    """Same recipes as the cross-fitted runs. 'v1' = original Tiny run, 'big' = fracatlas-ft-big. Returns logits for idx_ev."""
    torch.manual_seed(seed); np.random.seed(seed); arr = cache(size); big = recipe == "big"
    aug = (T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.85, 1.18)), T.RandomHorizontalFlip(),
                      T.RandomRotation(15), T.ColorJitter(0.2, 0.2), T.ToTensor(), norm]) if big else
           T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.RandomRotation(10), T.ToTensor(), norm]))
    plain = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    tr = torch.utils.data.DataLoader(DS(arr, idx_tr, aug), batch_size=FT_BATCH, shuffle=True, drop_last=True,
                                     num_workers=4, pin_memory=True, persistent_workers=True)
    ev = torch.utils.data.DataLoader(DS(arr, idx_ev, plain), batch_size=FT_BATCH, num_workers=4)
    m = timm.create_model(model_id, pretrained=True, num_classes=1, drop_path_rate=0.2 if big else 0.0)
    m = m.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=FT_LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, FT_LR, total_steps=epochs * len(tr), pct_start=0.1)
    pos = y_all[idx_tr].mean(); smooth = 0.05 if big else 0.0
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos).cuda()); scaler = torch.cuda.amp.GradScaler()
    for ep in range(epochs):
        m.train()
        for x, t in tr:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(m(x.cuda(non_blocking=True).to(memory_format=torch.channels_last)).squeeze(1),
                             t.float().cuda() * (1 - smooth) + 0.5 * smooth)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    m.eval(); zs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, _ in ev:
            views = (x, torch.flip(x, dims=[3])) if big else (x,)
            zs.append(sum(m(v.cuda().to(memory_format=torch.channels_last)).float().ravel() for v in views).cpu().numpy() / len(views))
    del m, opt, tr, ev; torch.cuda.empty_cache()
    return np.concatenate(zs)

# ===== Part 1: fine-tune the two Tiny models inside each split (checkpoint after every split) =====
for name, model_id, size, epochs, recipe in JOBS:
    ck = f"{OUT}/{name}_state.npz"; st = dict(np.load(ck)) if os.path.exists(ck) else {}
    for r, (fit, cal, te) in enumerate(SPL):
        if f"zt_{r}" in st: continue
        if hours() > 11: print("session budget reached; attach output and rerun"); break
        t = time.time(); z = finetune(model_id, size, epochs, recipe, fit, np.concatenate([cal, te]), SEED + r)
        st.update({f"zc_{r}": z[:len(cal)], f"zt_{r}": z[len(cal):]}); np.savez(ck, **st)
        print(f"{name} split {r}: test AUROC {roc_auc_score(y_all[te], z[len(cal):]):.4f} ({(time.time() - t) / 60:.1f} min, session {hours():.2f} h)")

# ===== Part 2: frozen heads + ensembles (CPU) =====
def sigmoid(z): return 1 / (1 + np.exp(-z))
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def wf1(y, p): return f1_score(y, p, average="weighted", zero_division=0)
def ece_oe(y, p, bins=ECE_BINS):
    pred = (p >= 0.5).astype(int); conf = np.where(pred == 1, p, 1 - p); acc = (pred == y).astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1); ece = oe = 0.0
    for b in range(bins):
        mm = idx == b
        if mm.any():
            w, a, c = mm.mean(), acc[mm].mean(), conf[mm].mean(); ece += w * abs(a - c); oe += w * c * max(c - a, 0.0)
    return ece, oe
def metrics(y, p, thr):
    ece, oe = ece_oe(y, p)
    return {"f1": wf1(y, (p >= thr).astype(int)), "f1_at_05": wf1(y, (p >= 0.5).astype(int)),
            "f1_fractured": f1_score(y, (p >= thr).astype(int), zero_division=0), "accuracy": accuracy_score(y, (p >= thr).astype(int)),
            "auroc": roc_auc_score(y, p), "ece": ece, "oe": oe, "brier": float(np.mean((p - y) ** 2)), "threshold": thr}
def balanced(X, y, rng):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    extra = rng.choice(i1, len(i0) - len(i1), replace=True) if len(i0) > len(i1) else np.array([], int)
    idx = rng.permutation(np.concatenate([i0, i1, extra])); return X[idx], y[idx]
def fit_temp(z, y):
    nll = lambda t: -np.mean(y * np.log(sigmoid(z / t) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z / t) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
def best_thr(y, p): return float(max(np.arange(0.05, 0.96, 0.01), key=lambda t: wf1(y, (p >= t).astype(int))))
def head_logits(X, fit, ev, seed):
    """Same head as the 30-split evaluation, trained on the fit part only. Returns logits for ev."""
    rng = np.random.default_rng(seed); ytr = y_all[fit]
    a, v = train_test_split(np.arange(len(fit)), test_size=HEAD_VAL, stratify=ytr, random_state=seed)
    sc = StandardScaler().fit(X[fit][a]); A = sc.transform(X[fit][a]); Ab, yb = balanced(A, ytr[a], rng)
    models = [MLPClassifier(HEAD_HIDDEN, alpha=1e-3, early_stopping=True, max_iter=300, random_state=seed + k).fit(Ab, yb)
              for k in range(HEAD_MLPS)]
    models.append(LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(A, ytr[a]))
    return logit(np.mean([mm.predict_proba(sc.transform(X[ev]))[:, 1] for mm in models], axis=0))

ST = {"ft_convnext_s": S_STATE, **{n.replace("strict_", "ft_"): np.load(f"{OUT}/{n}_state.npz") for n, *_ in JOBS}}
rows = []
for r, (fit, cal, te) in enumerate(SPL):
    yc, yt = y_all[cal], y_all[te]; ev = np.concatenate([cal, te]); Z = {}
    for s, d in ST.items(): Z[s] = (d[f"zc_{r}"], d[f"zt_{r}"])
    for s, d in FROZEN.items():
        X = d["X"].astype(np.float32)
        z = head_logits(X, fit, ev, SEED + r); Z[s] = (z[:len(cal)], z[len(cal):])
        z = head_logits(X[:, UC[s]], fit, ev, SEED + r); Z["uc:" + s] = (z[:len(cal)], z[len(cal):])
    Zs = {s: (zc / fit_temp(zc, yc), zt / fit_temp(zc, yc)) for s, (zc, zt) in Z.items()}   # per-model temperature on cal
    FT = ["ft_convnext_s", "ft_convnext_t512", "ft_convnext_t"]
    COMBOS = {s: [s] for s in Z}
    COMBOS.update({"avg: 3 fine-tuned": FT, "avg: all 5 (fully strict)": FT + ["dinov2_b", "convnext_b"],
                   "avg: all 5, UC (not nested)": FT + ["uc:dinov2_b", "uc:convnext_b"]})
    for name, ss in COMBOS.items():
        zc, zt = np.mean([Zs[s][0] for s in ss], 0), np.mean([Zs[s][1] for s in ss], 0); t = fit_temp(zc, yc)
        row = metrics(yt, sigmoid(zt / t), best_thr(yc, sigmoid(zc / t))); row.update(method=name, run=r); rows.append(row)
runs = pd.DataFrame(rows); runs.to_csv(f"{OUT}/strict_ens_runs.csv", index=False)
cols = ["f1", "f1_fractured", "auroc", "ece", "brier"]
summ = runs.groupby("method")[cols].mean(); summ.insert(1, "f1_sd", runs.groupby("method")["f1"].std())
summ = summ.sort_values("f1", ascending=False); summ.to_csv(f"{OUT}/strict_ens_summary.csv")
pd.set_option("display.width", 250); print(summ.round(4).to_string())
b = runs[runs.method == "avg: all 5 (fully strict)"].f1.values
print("fully strict 5-model ensemble per split:", np.round(b, 4), "| splits above 0.9229:", (b > 0.9229).sum(), "/", SPLITS)
print(f"session finished in {hours():.2f} h")
'''

ast.parse(CODE)
nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5,
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": [MD], "id": "c00"},
                {"cell_type": "code", "metadata": {}, "source": [CODE.strip()], "id": "c01", "outputs": [], "execution_count": None}]}
os.makedirs("kaggle_push_strict_ens", exist_ok=True)
json.dump(nb, open("kaggle_push_strict_ens/fracatlas-strict-ens.ipynb", "w", encoding="utf-8"), indent=1)
json.dump({"id": "tarikasubhashhedaoo/fracatlas-strict-ens", "title": "FracAtlas Strict Ens", "code_file": "fracatlas-strict-ens.ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "dataset_sources": ["orvile/fracatlas", "tarikasubhashhedaoo/fracatlas-better-resume", "tarikasubhashhedaoo/fracatlas-uc-selected"],
           "competition_sources": [], "kernel_sources": ["tarikasubhashhedaoo/fracatlas-ft-big"]},
          open("kaggle_push_strict_ens/kernel-metadata.json", "w"))
print("built kaggle_push_strict_ens")
