"""Builds fracatlas-ft-big.ipynb: GPU fine-tuning runs (cross-fitted features + strict check).
Usage: python build_ft_big.py <out.ipynb>
"""
import json, sys, ast
cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md(r'''
# FracAtlas: stronger fine-tuning, cross-fitted features and strict check
Runs on a GPU after the weekly quota resets (about 5 GPU hours in total). Every job saves after each fold or split, and a later session resumes from this notebook's output when it is attached as a dataset.

| Job | Model | Size | Epochs | What |
|---|---|---|---|---|
| `ft_convnext_s` | ConvNeXt-Small, ImageNet-22k | 384 | 15 | 5-fold cross-fitted features (~2 h) |
| `ft_convnext_t512` | ConvNeXt-Tiny, ImageNet-22k | 512 | 12 | 5-fold cross-fitted features (~1.5 h) |
| `strict_convnext_s` | ConvNeXt-Small | 384 | 15 | end to end in evaluation splits 0–4 (~1.75 h) |

- **Same folds and image order** as the earlier Tiny run: `StratifiedKFold(5, shuffle=True, random_state=7)`, images sorted by `image_id`. Each image's features come from a model that never saw it.
- **Strict check** uses the same splits as before (`random_state = 1000 + r`, 70/30). Inside the training part, 15% (`random_state = r`) is held back for temperature and threshold. Raw logits are saved, so the metrics can be recomputed offline.
- **Training recipe:**
  - AdamW with a one-cycle cosine schedule and mixed precision.
  - Class-weighted loss with label smoothing of 0.05, and stochastic depth of 0.2.
  - Augmentation: crop (scale 0.6–1), flip, ±15° rotation, brightness and contrast jitter.
  - Flip test-time augmentation.
  - The last epoch is always used, so no test data decides when to stop.
''')

code(r'''
import os, glob, time, json, shutil, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, f1_score
from PIL import Image, ImageFile
import torchvision.transforms as T
ImageFile.LOAD_TRUNCATED_IMAGES = True

JOBS = [  # (name, timm model, image size, epochs, kind)
    ("ft_convnext_s",     "convnext_small.fb_in22k_ft_in1k_384", 384, 15, "crossfit"),
    ("ft_convnext_t512",  "convnext_tiny.fb_in22k_ft_in1k",      512, 12, "crossfit"),
    ("strict_convnext_s", "convnext_small.fb_in22k_ft_in1k_384", 384, 15, "strict"),
]
FT_LR, FT_BATCH, FT_FOLDS, STRICT_SPLITS, SEED = 1e-4, 32, 5, 5, 42
DROP_PATH, SMOOTH = 0.2, 0.05
SESSION_BUDGET_H = 11.0      # Kaggle stops sessions at 12 h: don't start a fold/split that may not finish
T0 = time.time(); hours = lambda: (time.time() - T0) / 3600

OUT = "/kaggle/working/ft_big"; os.makedirs(OUT, exist_ok=True)
assert torch.cuda.is_available(), "attach a GPU"
print("GPU:", torch.cuda.get_device_name(0))

# Resume: copy files saved by an earlier session (this notebook's output attached as a dataset).
n = 0
for f in glob.glob("/kaggle/input/**/ft_big/*", recursive=True) + glob.glob("/kaggle/input/**/*_state.npz", recursive=True):
    dst = os.path.join(OUT, os.path.basename(f))
    if os.path.isfile(f) and not os.path.exists(dst): shutil.copy2(f, dst); n += 1
print("resumed", n, "files:", sorted(os.listdir(OUT)))

hits = glob.glob("/kaggle/input/**/dataset.csv", recursive=True); CSV = hits[0]; ROOT = os.path.dirname(CSV)
by_name = {}
for p in sorted(glob.glob(os.path.join(ROOT, "**", "*"), recursive=True),
                key=lambda p: (0 if (os.sep + "images" + os.sep) in p else 1, p)):
    if p.lower().endswith((".jpg", ".jpeg", ".png")): by_name.setdefault(os.path.basename(p), p)
meta = pd.read_csv(CSV); meta["path"] = meta["image_id"].map(by_name)
meta = meta.dropna(subset=["path"]).sort_values("image_id").reset_index(drop=True)
y_all = meta["fractured"].astype(int).values
print(f"Images: {len(meta)} | fractured: {y_all.sum()}")

_cache = {}
def cache(size):
    """Decode and resize every image once per size into one uint8 array (shared by loader workers)."""
    c = int(size * 1.1)
    if c not in _cache:
        _cache.clear(); t = time.time()
        _cache[c] = np.stack([np.asarray(Image.open(p).convert("RGB").resize((c, c), Image.BILINEAR)) for p in meta.path])
        print(f"cached images at {c}px in {time.time() - t:.0f}s")
    return _cache[c]
''')

code(r'''
import timm
norm = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

class DS(torch.utils.data.Dataset):
    def __init__(self, arr, idx, tf): self.arr, self.idx, self.tf = arr, idx, tf
    def __len__(self): return len(self.idx)
    def __getitem__(self, k): i = self.idx[k]; return self.tf(Image.fromarray(self.arr[i])), int(y_all[i])

def finetune(model_id, size, epochs, idx_tr, idx_ev, seed):
    """Train on idx_tr (last epoch kept); return flip-averaged (features, logits) for idx_ev."""
    torch.manual_seed(seed); np.random.seed(seed)
    arr = cache(size)
    aug = T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.85, 1.18)), T.RandomHorizontalFlip(),
                     T.RandomRotation(15), T.ColorJitter(0.2, 0.2), T.ToTensor(), norm])
    plain = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    tr = torch.utils.data.DataLoader(DS(arr, idx_tr, aug), batch_size=FT_BATCH, shuffle=True, drop_last=True,
                                     num_workers=4, pin_memory=True, persistent_workers=True)
    ev = torch.utils.data.DataLoader(DS(arr, idx_ev, plain), batch_size=FT_BATCH, num_workers=4)
    m = timm.create_model(model_id, pretrained=True, num_classes=1, drop_path_rate=DROP_PATH)
    m = m.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=FT_LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, FT_LR, total_steps=epochs * len(tr), pct_start=0.1)
    pos = y_all[idx_tr].mean()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos).cuda())
    scaler = torch.cuda.amp.GradScaler()
    for ep in range(epochs):
        m.train()
        for x, t in tr:
            with torch.autocast("cuda", dtype=torch.float16):
                tt = t.float().cuda() * (1 - SMOOTH) + 0.5 * SMOOTH
                loss = lossf(m(x.cuda(non_blocking=True).to(memory_format=torch.channels_last)).squeeze(1), tt)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    m.eval(); feats, logits = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, _ in ev:
            f = z = 0
            for xx in (x, torch.flip(x, dims=[3])):
                h = m.forward_head(m.forward_features(xx.cuda().to(memory_format=torch.channels_last)), pre_logits=True)
                f = f + h.float() / 2; z = z + m.get_classifier()(h).float().ravel() / 2
            feats.append(f.cpu().numpy()); logits.append(z.cpu().numpy())
    del m, opt, tr, ev; torch.cuda.empty_cache()
    return np.concatenate(feats), np.concatenate(logits)
''')

code(r'''
def sigmoid(z): return 1 / (1 + np.exp(-z))
def wf1(y, p): return f1_score(y, p, average="weighted", zero_division=0)
def fit_temp(z, y):
    from scipy.optimize import minimize_scalar
    nll = lambda s: -np.mean(y * np.log(sigmoid(z / s) + 1e-9) + (1 - y) * np.log(1 - sigmoid(z / s) + 1e-9))
    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x

folds = list(StratifiedKFold(FT_FOLDS, shuffle=True, random_state=7).split(meta, y_all))
for name, model_id, size, epochs, kind in JOBS:
    final = f"{OUT}/{name}.npz" if kind == "crossfit" else f"{OUT}/{name}.csv"
    if os.path.exists(final): print(name, "already done"); continue
    ck = f"{OUT}/{name}_state.npz"
    if kind == "crossfit":
        st = dict(np.load(ck)) if os.path.exists(ck) else {"X": None, "Z": np.zeros(len(meta), "float32"),
                                                            "done": np.zeros(FT_FOLDS, bool)}
        for k, (a, b) in enumerate(folds):
            if st["done"][k]: continue
            if hours() > SESSION_BUDGET_H: print(f"{name}: session budget reached, attach output and rerun"); break
            t = time.time(); f, z = finetune(model_id, size, epochs, a, b, SEED + k)
            if st["X"] is None or st["X"].ndim == 0: st["X"] = np.zeros((len(meta), f.shape[1]), "float32")
            st["X"][b], st["Z"][b], st["done"][k] = f, z, True; np.savez(ck, **st)
            print(f"{name} fold {k + 1}/{FT_FOLDS}: {(time.time() - t) / 60:.1f} min (session {hours():.2f} h)")
        if st["done"].all():
            np.savez_compressed(final, X=st["X"], y=y_all, ids=meta.image_id.values, logit=st["Z"])
            print(f"{name}: saved {st['X'].shape} | cross-fitted logit AUROC {roc_auc_score(y_all, st['Z']):.4f}")
    else:
        rows = pd.read_csv(ck.replace(".npz", ".csv")).to_dict("records") if os.path.exists(ck.replace(".npz", ".csv")) else []
        logs = dict(np.load(ck)) if os.path.exists(ck) else {}
        for r in range(STRICT_SPLITS):
            if any(x["run"] == r for x in rows): continue
            if hours() > SESSION_BUDGET_H: print(f"{name}: session budget reached, attach output and rerun"); break
            t = time.time()
            tr, te = train_test_split(np.arange(len(y_all)), test_size=0.3, stratify=y_all, random_state=1000 + r)
            fit, cal = train_test_split(tr, test_size=0.15, stratify=y_all[tr], random_state=r)
            _, z = finetune(model_id, size, epochs, fit, np.concatenate([cal, te]), SEED + r)
            zc, zt = z[:len(cal)], z[len(cal):]; yc, yt = y_all[cal], y_all[te]
            s = fit_temp(zc, yc); pc, pt = sigmoid(zc / s), sigmoid(zt / s)
            thr = max(np.arange(0.05, 0.96, 0.01), key=lambda u: wf1(yc, (pc >= u).astype(int)))
            rows.append({"run": r, "f1": wf1(yt, (pt >= thr).astype(int)), "auroc": roc_auc_score(yt, pt),
                         "threshold": float(thr), "temperature": float(s)})
            logs.update({f"cal_{r}": cal, f"te_{r}": te, f"zc_{r}": zc, f"zt_{r}": zt}); np.savez(ck, **logs)
            pd.DataFrame(rows).to_csv(ck.replace(".npz", ".csv"), index=False)
            print(f"{name} split {r}: F1 {rows[-1]['f1']:.4f}, AUROC {rows[-1]['auroc']:.4f} ({(time.time() - t) / 60:.1f} min)")
        if len(rows) == STRICT_SPLITS:
            pd.DataFrame(rows).to_csv(final, index=False); print(pd.DataFrame(rows).describe().loc[["mean", "std"]].round(4))
print(f"session finished in {hours():.2f} h; files:", sorted(os.listdir(OUT)))
''')

nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5, "cells": []}
for i, (t, s) in enumerate(cells):
    src = [l + "\n" for l in s.split("\n")]; src[-1] = src[-1].rstrip("\n")
    c = {"cell_type": t, "metadata": {}, "source": src, "id": f"c{i:02d}"}
    if t == "code": c.update(outputs=[], execution_count=None); ast.parse(s)
    nb["cells"].append(c)
with open(sys.argv[1], "w", encoding="utf-8") as f: json.dump(nb, f, indent=1, ensure_ascii=False)
print(f"wrote {sys.argv[1]} with {len(cells)} cells; all code cells parse")
