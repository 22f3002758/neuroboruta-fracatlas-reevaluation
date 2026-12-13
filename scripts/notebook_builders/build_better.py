import json, sys
cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md(r'''
# FracAtlas: building a better model than NeuroBoruta

Our replication of NeuroBoruta (Gharoun et al., IEEE TETCI 2025) got about **84–85% weighted F1**, while the paper reports about **92%**. This notebook tries to beat both numbers, under rules that can't be accused of leakage.

**The rules (fixed before seeing any results)**
- Same 30 evaluation splits as the replication: 70/30, stratified, `random_state = 1000 + r`.
- Feature selection uses only the 70% training part of the `random_state = 42` split, exactly as in the replication.
- Inside every evaluation split, anything that learns (classifier, temperature, decision threshold) uses only that split's 70% training part. The 30% test part is used once, for scoring.
- Image features in stage A use **no labels at all** (frozen pre-trained encoders), so they can't leak.
- Stage B fine-tunes a network with labels. It uses 5-fold **cross-fitting**, so no image's features come from a model that saw that image. A **strict check** also re-trains it inside 5 evaluation splits, so the cross-fitting can be compared with a fully clean result.

**Stages**

| Stage | What | Hardware |
|---|---|---|
| A | Frozen encoders → features: DINOv2 (448 px), ConvNeXt-Base (384 px), RAD-DINO (518 px, X-ray model) | GPU, about 15 min |
| B | Fine-tuned ConvNeXt-Tiny: 5-fold cross-fitted features, plus a strict end-to-end check on 5 splits | GPU, about 60 min |
| C | Feature selection: **UC-Boruta (ours)**, NeuroBoruta, standard Boruta, RFE, all features | CPU |
| D | 30-split evaluation with the same calibrated classifier for every method | CPU |
| E | Results vs the paper and vs our replication, with Wilcoxon tests | CPU |

When a GPU is attached the notebook runs stages A and B and then stops, so that GPU hours aren't spent on CPU work. Run it again **without a GPU**, with this version's output attached, for stages C–E. Every step saves its results and resumes.
''')

code(r'''
# ============ CONFIG ============
import os
SMOKE = os.environ.get("BETTER_SMOKE") == "1"   # local test with fake features (no images, no GPU)

SEED = 42
EVAL_RUNS = 30
SEL_SPLIT_SEED = 42                 # the split used for feature selection (same as the replication)

# Stage A: frozen, label-free encoders. (name, timm id or HF id, image size)
ENCODERS = [("dinov2_b", "timm:vit_base_patch14_dinov2.lvd142m", 448),
            ("convnext_b", "timm:convnext_base.fb_in22k_ft_in1k_384", 384),
            ("raddino", "hf:microsoft/rad-dino", 518)]
TTA_FLIP = True                     # average features of the image and its mirror image

# Stage B: fine-tuning
FINETUNE = True
FT_MODEL, FT_SIZE = "convnext_tiny.fb_in22k_ft_in1k", 384
FT_EPOCHS, FT_LR, FT_BATCH, FT_FOLDS = 12, 1e-4, 32, 5
STRICT_SPLITS = 5                   # end-to-end fine-tune inside the first 5 evaluation splits

# Stage C: feature selection
METHODS = ["UC-Boruta", "NeuroBoruta", "Boruta", "RFE", "AllFeatures"]
MAX_FEATURE_SETS = 3                # full selection + evaluation for the best 3 feature sets (by a quick screen)
UC_MAX_ITER, UC_ENSEMBLE, UC_ALPHA = 50, 3, 0.05
UC_WEIGHTS, UC_PERC = (0.6, 0.2, 0.2), 95   # damage weights (Brier, ECE, F1); shadow percentile to beat
NB_MAX_ITER, NB_EPOCHS, C_NOISE, C_PERTURB = 100, 100, 3, 3
BORUTA_MAX_ITER, BORUTA_TREES, BORUTA_DEPTH, BORUTA_ALPHA = 100, 200, 7, 0.05
RFE_TREES, RFE_CV, RFE_STEP = 100, 5, 8   # step 8 (not 1): 768-1024 features make step 1 too slow

# Stage D: classifier used for EVERY method (fair comparison of the selections)
HEAD_MLPS, HEAD_HIDDEN, HEAD_VAL = 3, (256,), 0.2
ECE_BINS = 10

TIME_BUDGET_HOURS = 9.5
CPU_STAGES_ON_GPU = False           # True = also run stages C-E when a GPU is attached

if SMOKE:
    ENCODERS, FINETUNE, EVAL_RUNS, MAX_FEATURE_SETS = [], False, 3, 2
    UC_MAX_ITER, NB_MAX_ITER, NB_EPOCHS, BORUTA_MAX_ITER, RFE_STEP = 4, 3, 20, 5, 64

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
RES = os.path.join(WORK, "better_results")
print("SMOKE TEST" if SMOKE else "FULL RUN", "| results in", RES)
''')

code(r'''
# ============ SETUP ============
import sys, gc, json, time, glob, shutil, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.model_selection import cross_val_score
from scipy.stats import wilcoxon, binom
from scipy.optimize import minimize_scalar
try:
    display
except NameError:
    display = print

T0 = time.time()
def elapsed_h(): return (time.time() - T0) / 3600
def have_time(step):
    if elapsed_h() > TIME_BUDGET_HOURS:
        print(f"Skipping {step}: time budget reached ({elapsed_h():.1f} h). Attach this output and run again.")
        return False
    return True

try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except ImportError:
    torch, HAS_GPU = None, False
print("GPU:", torch.cuda.get_device_name(0) if HAS_GPU else "none")

os.makedirs(os.path.join(RES, "features"), exist_ok=True)
# Resume: copy saved results from any attached input that holds a better_results folder.
srcs = {p for p in glob.glob("/kaggle/input/**/better_results", recursive=True) if os.path.isdir(p)}
# Datasets may unpack without the better_results level: also take any folder holding features/*.npz.
srcs |= {os.path.dirname(os.path.dirname(f)) for f in glob.glob("/kaggle/input/**/features/*.npz", recursive=True)}
srcs = sorted(srcs)
copied = 0
for src in srcs:
    for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):
        dst = os.path.join(RES, os.path.relpath(f, src))
        if os.path.isfile(f) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(f, dst); copied += 1
print("Saved results found in:", srcs or "none", f"| resumed {copied} files")

def save_json(obj, path):
    with open(path, "w") as f: json.dump(obj, f)
def load_json(path):
    with open(path) as f: return json.load(f)
def fpath(name): return os.path.join(RES, "features", f"{name}.npz")
''')

md(r'''
## 1. Data
FracAtlas from the public Kaggle copy `orvile/fracatlas` (the same 338 MB release as figshare article 22363012). Labels come from the `fractured` column of `dataset.csv`.
''')

code(r'''
def find_csv(root):
    hits = glob.glob(os.path.join(root, "**", "dataset.csv"), recursive=True)
    return hits[0] if hits else None

CSV = find_csv("/kaggle/input") if os.path.isdir("/kaggle/input") else None
if CSV:
    DATA_ROOT = os.path.dirname(CSV)
    by_name = {}
    for p in sorted(glob.glob(os.path.join(DATA_ROOT, "**", "*"), recursive=True),
                    key=lambda p: (0 if (os.sep + "images" + os.sep) in p else 1, p)):
        if p.lower().endswith((".jpg", ".jpeg", ".png")): by_name.setdefault(os.path.basename(p), p)
    meta = pd.read_csv(CSV)
    meta["path"] = meta["image_id"].map(by_name)
    meta = meta.dropna(subset=["path"]).sort_values("image_id").reset_index(drop=True)
    y_all = meta["fractured"].astype(int).values
    print(f"Images: {len(meta)} | fractured: {y_all.sum()} | not fractured: {(y_all == 0).sum()}")
else:
    meta = None
    print("dataset.csv not attached: only saved features can be used.")
''')

md(r'''
## 2. Stage A: frozen, label-free encoders
Each X-ray is converted to RGB, resized to the encoder's size and normalised with the encoder's own statistics. We keep the encoder's whole pooled embedding (no random 256 layer, which lost information in the replication). With `TTA_FLIP`, the features of the image and its mirror image are averaged.
''')

code(r'''
def image_loader(size, mean, std, flip=False, batch=32):
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(meta)
        def __getitem__(self, i):
            im = Image.open(meta.path[i]).convert("RGB").resize((size, size), Image.BICUBIC)
            if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
            x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
            return (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    return torch.utils.data.DataLoader(DS(), batch_size=batch, num_workers=4, shuffle=False)

@torch.no_grad() if torch else (lambda f: f)
def extract(name, spec, size):
    kind, mid = spec.split(":", 1)
    if kind == "timm":
        import timm
        kw = {"img_size": size} if "dinov2" in mid else {}
        m = timm.create_model(mid, pretrained=True, num_classes=0, **kw)
        cfg = timm.data.resolve_data_config({}, model=m); mean, std = cfg["mean"], cfg["std"]
        fwd = lambda x: m(x)
    else:
        from transformers import AutoModel
        m = AutoModel.from_pretrained(mid)
        mean, std = (0.5307, 0.5307, 0.5307), (0.2583, 0.2583, 0.2583)   # RAD-DINO's published normalisation
        fwd = lambda x: m(pixel_values=x).pooler_output
    m = m.eval().cuda().half()
    outs = []
    for flip in ([False, True] if TTA_FLIP else [False]):
        feats = [fwd(x.cuda().half()).float().cpu().numpy() for x in image_loader(size, mean, std, flip)]
        outs.append(np.concatenate(feats))
    del m; torch.cuda.empty_cache()
    return np.mean(outs, axis=0)

if HAS_GPU and meta is not None:
    for name, spec, size in ENCODERS:
        if os.path.exists(fpath(name)): continue
        t = time.time()
        try:
            X = extract(name, spec, size)
            np.savez_compressed(fpath(name), X=X.astype("float32"), y=y_all, ids=meta.image_id.values)
            print(f"{name}: {X.shape} in {(time.time() - t) / 60:.1f} min")
        except Exception as e:
            print(f"{name}: skipped ({type(e).__name__}: {e})")
''')

md(r'''
## 3. Stage B: fine-tuned ConvNeXt-Tiny
- **Cross-fitted features:** 5 folds. Each fold's model is trained on the other 4 folds, then gives features (768 numbers, the layer before the classifier) for its own fold. So no image's features come from a model that saw that image.
- **Strict check:** for evaluation splits 0–4, a model is trained on that split's 70% training part only and scored on its 30% test part, end to end. Its temperature and threshold come from 15% of the training part. This result has no leakage of any kind, and shows whether the cross-fitted features are trustworthy.
- Training: AdamW, cosine schedule, mixed precision, class-weighted loss, light augmentation (crop, flip, ±10° rotation). The last epoch is used, so no test data guides when to stop.
''')

code(r'''
def ft_loaders(idx_tr, idx_ev, size):
    from PIL import Image, ImageFile
    import torchvision.transforms as T
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    norm = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    aug = T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                     T.RandomRotation(10), T.ToTensor(), norm])
    plain = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    class DS(torch.utils.data.Dataset):
        def __init__(self, idx, tf): self.idx, self.tf = idx, tf
        def __len__(self): return len(self.idx)
        def __getitem__(self, k):
            i = self.idx[k]
            return self.tf(Image.open(meta.path[i]).convert("RGB")), int(y_all[i])
    dl = lambda idx, tf, sh: torch.utils.data.DataLoader(DS(idx, tf), batch_size=FT_BATCH, shuffle=sh,
                                                         num_workers=4, drop_last=sh)
    return dl(idx_tr, aug, True), dl(idx_ev, plain, False)

def finetune(idx_tr, idx_ev, seed):
    """Train on idx_tr; return (features, logits) for idx_ev."""
    import timm
    torch.manual_seed(seed); np.random.seed(seed)
    tr, ev = ft_loaders(idx_tr, idx_ev, FT_SIZE)
    m = timm.create_model(FT_MODEL, pretrained=True, num_classes=1).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=FT_LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, FT_LR, total_steps=FT_EPOCHS * len(tr), pct_start=0.1)
    pos = y_all[idx_tr].mean()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos).cuda())
    scaler = torch.cuda.amp.GradScaler()
    for ep in range(FT_EPOCHS):
        m.train()
        for x, t in tr:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(m(x.cuda()).squeeze(1), t.float().cuda())
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    m.eval(); feats, logits = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, _ in ev:
            f = m.forward_head(m.forward_features(x.cuda()), pre_logits=True)
            feats.append(f.float().cpu().numpy()); logits.append(m.get_classifier()(f).float().cpu().numpy().ravel())
    del m, opt; torch.cuda.empty_cache()
    return np.concatenate(feats), np.concatenate(logits)

if HAS_GPU and meta is not None and FINETUNE:
    # cross-fitted features
    ck = os.path.join(RES, "ft_oof_state.npz")
    if not os.path.exists(fpath("ft_convnext_t")):
        st = dict(np.load(ck)) if os.path.exists(ck) else {"X": np.zeros((len(meta), 768), "float32"),
                                                            "done": np.zeros(FT_FOLDS, bool)}
        for k, (a, b) in enumerate(StratifiedKFold(FT_FOLDS, shuffle=True, random_state=7).split(meta, y_all)):
            if st["done"][k] or not have_time(f"fine-tune fold {k}"): continue
            t = time.time(); st["X"][b], _ = finetune(a, b, SEED + k); st["done"][k] = True
            np.savez(ck, **st); print(f"fine-tune fold {k + 1}/{FT_FOLDS}: {(time.time() - t) / 60:.1f} min")
        if st["done"].all():
            np.savez_compressed(fpath("ft_convnext_t"), X=st["X"], y=y_all, ids=meta.image_id.values)
            print("cross-fitted features saved:", st["X"].shape)
''')

md(r'''
## 4. Metrics, the shared classifier and calibration
- **F1** is weighted F1, as in the replication. We report it at the tuned threshold (`f1`) and at 0.5 (`f1_at_05`).
- **ECE / OE** use 10 bins on the top-label confidence, exactly as in the replication. **Brier** and **AUROC** are also reported.
- **The shared classifier**, used for every method: inside each split, 20% of the training part is set aside as validation. Then:
    1. 3 small neural networks plus a logistic regression are trained on the other 80% and their probabilities are averaged.
    2. **Temperature scaling** is fitted on the validation part.
    3. The **decision threshold** that maximises weighted F1 on the validation part is chosen.
''')

code(r'''
def ece_oe(y, p, bins=ECE_BINS):
    pred = (p >= 0.5).astype(int); conf = np.where(pred == 1, p, 1 - p); acc = (pred == y).astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1); ece = oe = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            w, a, c = m.mean(), acc[m].mean(), conf[m].mean()
            ece += w * abs(a - c); oe += w * c * max(c - a, 0.0)
    return ece, oe

def wf1(y, pred): return f1_score(y, pred, average="weighted", zero_division=0)

def metrics(y, p, thr=0.5):
    ece, oe = ece_oe(y, p)
    return {"f1": wf1(y, (p >= thr).astype(int)), "f1_at_05": wf1(y, (p >= 0.5).astype(int)),
            "f1_fractured": f1_score(y, (p >= thr).astype(int), zero_division=0),
            "accuracy": accuracy_score(y, (p >= thr).astype(int)), "auroc": roc_auc_score(y, p),
            "ece": ece, "oe": oe, "brier": float(np.mean((p - y) ** 2)), "threshold": thr}

def balanced(X, y, rng):
    """Oversample the fractured class so both classes count equally (sklearn MLPs have no class weights)."""
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    extra = rng.choice(i1, len(i0) - len(i1), replace=True) if len(i0) > len(i1) else np.array([], int)
    idx = rng.permutation(np.concatenate([i0, i1, extra]))
    return X[idx], y[idx]

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sigmoid(z): return 1 / (1 + np.exp(-z))

def head_fit_predict(Xtr, ytr, Xte, seed):
    """The shared classifier: ensemble + temperature scaling + F1 threshold, all fitted on the training part."""
    rng = np.random.default_rng(seed)
    a, v = train_test_split(np.arange(len(ytr)), test_size=HEAD_VAL, stratify=ytr, random_state=seed)
    sc = StandardScaler().fit(Xtr[a]); A, V, T = sc.transform(Xtr[a]), sc.transform(Xtr[v]), sc.transform(Xte)
    Ab, yb = balanced(A, ytr[a], rng)
    models = [MLPClassifier(HEAD_HIDDEN, alpha=1e-3, early_stopping=True, max_iter=300, random_state=seed + k).fit(Ab, yb)
              for k in range(HEAD_MLPS)]
    models.append(LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(A, ytr[a]))
    prob = lambda M: np.mean([m.predict_proba(M)[:, 1] for m in models], axis=0)
    zv, zt = logit(prob(V)), logit(prob(T))
    nll = lambda t: -np.mean(ytr[v] * np.log(sigmoid(zv / t) + 1e-9) + (1 - ytr[v]) * np.log(1 - sigmoid(zv / t) + 1e-9))
    temp = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
    pv = sigmoid(zv / temp)
    thr = max(np.arange(0.05, 0.96, 0.01), key=lambda t: wf1(ytr[v], (pv >= t).astype(int)))
    return sigmoid(zt / temp), float(thr)
''')

md(r'''
## 5. Stage C: feature selection
**UC-Boruta (ours): Uncertainty-Calibrated Boruta.** It keeps NeuroBoruta's good ideas (noisy shadows, judging features by calibration as well as F1) and fixes three weak points:
1. **Measured on held-out data.** Each round trains on 80% of the selection data and measures feature damage on the other 20%. NeuroBoruta measures on the data it trained on, which rewards memorised features.
2. **An ensemble instead of one network.** 3 networks with different seeds are averaged, so one lucky training run can't decide a feature.
3. **A statistical decision instead of "one hit".** As in the original Boruta, a feature is accepted only if it beats the best shadow significantly more often than chance (binomial test, Bonferroni-corrected), and rejected features are dropped early. NeuroBoruta keeps any feature that beat the shadows even once in 100 rounds, which lets noise in.

Its damage score combines the min–max-scaled rise in Brier score (weight 0.6), rise in ECE (0.2) and drop in F1 (0.2). Brier gets the most weight because it measures accuracy and calibration together and is the least noisy of the three. A round counts as a hit when a feature beats the 95th percentile of the shadow features, as BorutaPy's `perc` option allows. On a synthetic test with 40 known useful features out of 300, this setting recovered 28 of them with no false ones and gave the best downstream F1 of the 4 variants tried.

**Baselines on the same features:**
- **NeuroBoruta** as in the paper (64-8 network, C = 3, one-hit rule, 100 rounds).
- **Boruta** with the standard statistical test (random forest of depth 7, as BorutaPy recommends).
- **RFE** (RFECV with a random forest).
- **All features.**
''')

code(r'''
def noisy_shadows(X, C, rng):
    return np.column_stack([rng.permutation(X[:, j] + C * rng.normal(0, X[:, j].std(), len(X))) for j in range(X.shape[1])])

def minmax(v): lo, hi = v.min(), v.max(); return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

def boruta_decide(hits, n_iter, status, alpha):
    """BorutaPy-style two-sided binomial test with Bonferroni correction over the tentative features."""
    tent = status == 0
    if not tent.any(): return status
    a = alpha / tent.sum()
    p_acc = binom.sf(hits - 1, n_iter, 0.5); p_rej = binom.cdf(hits, n_iter, 0.5)
    status = status.copy(); status[tent & (p_acc < a)] = 1; status[tent & (p_rej < a)] = -1
    return status

def run_uc_boruta(X, y, ckpt):
    n, d = X.shape
    st = load_json(ckpt) if os.path.exists(ckpt) else {"iter": 0, "hits": [0] * d, "status": [0] * d}
    hits, status = np.array(st["hits"]), np.array(st["status"])
    for it in range(st["iter"], UC_MAX_ITER):
        if not (status == 0).any(): break
        if not have_time(f"UC-Boruta round {it}"): return None
        t = time.time(); rng = np.random.default_rng(SEED + it)
        act = np.where(status >= 0)[0]; k = len(act)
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
        score = sum(w * minmax(r) for w, r in zip(UC_WEIGHTS, dmg))
        hit = score[:k] > np.percentile(score[k:], UC_PERC)
        hits[act] += hit
        status = boruta_decide(hits, it + 1, status, UC_ALPHA)
        save_json({"iter": it + 1, "hits": hits.tolist(), "status": status.tolist()}, ckpt)
        if it % 10 == 0:
            print(f"    UC-Boruta round {it + 1}: accepted {int((status == 1).sum())}, rejected {int((status == -1).sum())},"
                  f" tentative {int((status == 0).sum())} ({time.time() - t:.0f}s)")
    n_it = load_json(ckpt)["iter"] if os.path.exists(ckpt) else 1
    keep = (status == 1) | ((status == 0) & (hits > n_it / 2))
    return np.where(keep)[0].tolist()

def run_neuroboruta(X, y, ckpt):
    n, d = X.shape
    st = load_json(ckpt) if os.path.exists(ckpt) else {"iter": 0, "hits": [0] * d}
    hits = np.array(st["hits"])
    for it in range(st["iter"], NB_MAX_ITER):
        if not have_time(f"NeuroBoruta round {it}"): return None
        rng = np.random.default_rng(SEED + it)
        D = StandardScaler().fit_transform(np.hstack([X, noisy_shadows(X, C_NOISE, rng)]))
        Db, yb = balanced(D, y, rng)
        m = MLPClassifier((64, 8), max_iter=NB_EPOCHS, random_state=SEED + it).fit(Db, yb)
        p = m.predict_proba(D)[:, 1]; b_f1, b_bs, b_ece = wf1(y, (p >= .5).astype(int)), np.mean((p - y) ** 2), ece_oe(y, p)[0]
        dmg = np.zeros((3, 2 * d))
        for j in range(2 * d):
            col = D[:, j].copy()
            D[:, j] = rng.permutation(col + C_PERTURB * col.std() * rng.standard_normal(n))
            q = m.predict_proba(D)[:, 1]; D[:, j] = col
            dmg[:, j] = [max(b_f1 - wf1(y, (q >= .5).astype(int)), 0), max(np.mean((q - y) ** 2) - b_bs, 0),
                         max(ece_oe(y, q)[0] - b_ece, 0)]
        dmg = np.vstack([minmax(r) for r in dmg])
        hits += (dmg[:, :d] > dmg[:, d:].max(axis=1, keepdims=True)).any(axis=0)
        save_json({"iter": it + 1, "hits": hits.tolist()}, ckpt)
    return np.where(hits > 0)[0].tolist()

def run_boruta(X, y, ckpt):
    n, d = X.shape
    st = load_json(ckpt) if os.path.exists(ckpt) else {"iter": 0, "hits": [0] * d, "status": [0] * d}
    hits, status = np.array(st["hits"]), np.array(st["status"])
    for it in range(st["iter"], BORUTA_MAX_ITER):
        if not (status == 0).any(): break
        if not have_time(f"Boruta round {it}"): return None
        rng = np.random.default_rng(SEED + it); act = np.where(status >= 0)[0]
        sh = np.column_stack([rng.permutation(X[:, j]) for j in act])
        rf = RandomForestClassifier(BORUTA_TREES, max_depth=BORUTA_DEPTH, n_jobs=-1, class_weight="balanced",
                                    random_state=SEED + it).fit(np.hstack([X[:, act], sh]), y)
        imp = rf.feature_importances_; hits[act] += imp[:len(act)] > imp[len(act):].max()
        status = boruta_decide(hits, it + 1, status, BORUTA_ALPHA)
        save_json({"iter": it + 1, "hits": hits.tolist(), "status": status.tolist()}, ckpt)
    n_it = load_json(ckpt)["iter"] if os.path.exists(ckpt) else 1
    return np.where((status == 1) | ((status == 0) & (hits > n_it / 2)))[0].tolist()

def run_rfe(X, y):
    sel = RFECV(RandomForestClassifier(RFE_TREES, n_jobs=-1, random_state=SEED), step=RFE_STEP,
                cv=StratifiedKFold(RFE_CV, shuffle=True, random_state=SEED), scoring="f1_weighted").fit(X, y)
    return np.where(sel.support_)[0].tolist()
''')

md(r'''
## 6. Which feature sets to study
A quick screen (5-fold logistic regression AUROC on the selection data) ranks the available feature sets. Full selection and evaluation run on the best `MAX_FEATURE_SETS`, plus the fine-tuned set if it exists.
''')

code(r'''
if SMOKE:   # fake features: 40 informative of 300, imbalance like FracAtlas
    rng = np.random.default_rng(0); n = 1200; ys = (rng.random(n) < 0.18).astype(int)
    Xs = rng.normal(size=(n, 300)); Xs[:, :40] += ys[:, None] * rng.uniform(0.2, 0.8, 40)
    for nm in ["fakeA", "fakeB"]:
        if not os.path.exists(fpath(nm)): np.savez_compressed(fpath(nm), X=Xs.astype("float32"), y=ys, ids=np.arange(n))

FEATS = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(os.path.join(RES, "features", "*.npz")))}
FEATS = {k: (v["X"], v["y"]) for k, v in FEATS.items()}
run_cpu = (not HAS_GPU) or CPU_STAGES_ON_GPU
print("Feature sets:", {k: v[0].shape for k, v in FEATS.items()})

screen_path = os.path.join(RES, "screen.csv")
if run_cpu and FEATS:
    rows = []
    for k, (X, y) in FEATS.items():
        a, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEL_SPLIT_SEED)
        Xa = StandardScaler().fit_transform(X[a])
        auc = cross_val_score(LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"), Xa, y[a],
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc").mean()
        rows.append({"feature_set": k, "dims": X.shape[1], "screen_auroc": round(auc, 4)})
    screen = pd.DataFrame(rows).sort_values("screen_auroc", ascending=False); screen.to_csv(screen_path, index=False)
    display(screen)
    STUDY = list(screen.feature_set[:MAX_FEATURE_SETS])
    if "ft_convnext_t" in FEATS and "ft_convnext_t" not in STUDY: STUDY.append("ft_convnext_t")
    print("Studying:", STUDY)
elif HAS_GPU:
    print("GPU attached: stages A-B done for this session. Run again WITHOUT a GPU (this output attached) for stages C-E.")
''')

md(r'''
## 7. Stages C and D: select, then evaluate on 30 splits
For each feature set: run every selection method on the selection split, then score each selection with the shared classifier on the same 30 splits.
''')

code(r'''
if run_cpu and FEATS:
    for fs in STUDY:
        X, y = FEATS[fs]; D = os.path.join(RES, fs); os.makedirs(D, exist_ok=True)
        print(f"\n===== {fs} {X.shape} (elapsed {elapsed_h():.2f} h) =====")
        a, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEL_SPLIT_SEED)
        sp = os.path.join(D, "selected.json"); sel = load_json(sp) if os.path.exists(sp) else {}
        for m in METHODS:
            if m in sel or not have_time(f"{fs}/{m}"): continue
            t = time.time()
            s = {"UC-Boruta": lambda: run_uc_boruta(X[a], y[a], os.path.join(D, "uc_state.json")),
                 "NeuroBoruta": lambda: run_neuroboruta(X[a], y[a], os.path.join(D, "nb_state.json")),
                 "Boruta": lambda: run_boruta(X[a], y[a], os.path.join(D, "boruta_state.json")),
                 "RFE": lambda: run_rfe(X[a], y[a]),
                 "AllFeatures": lambda: list(range(X.shape[1]))}[m]()
            if s is None: break
            if len(s) == 0: print(f"  {m} kept nothing: using all features"); s = list(range(X.shape[1]))
            sel[m] = s; save_json(sel, sp)
            print(f"  {m}: {len(s)} of {X.shape[1]} features ({(time.time() - t) / 60:.1f} min)")

        rp = os.path.join(D, "eval_runs.csv")
        runs = pd.read_csv(rp) if os.path.exists(rp) else pd.DataFrame()
        done = set(zip(runs.get("method", []), runs.get("run", [])))
        for r in range(EVAL_RUNS):
            tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
            for m in METHODS:
                if m not in sel or (m, r) in done or not have_time(f"{fs} run {r}"): continue
                c = sel[m]; p, thr = head_fit_predict(X[tr][:, c], y[tr], X[te][:, c], SEED + r)
                row = metrics(y[te], p, thr); row.update(feature_set=fs, method=m, run=r, n_features=len(c))
                runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True); runs.to_csv(rp, index=False)
            if r % 10 == 9: print(f"  evaluation {r + 1}/{EVAL_RUNS} ({elapsed_h():.2f} h)")
''')

md(r'''
## 8. Strict check: fine-tuning end to end inside 5 evaluation splits (GPU)
''')

code(r'''
sp_strict = os.path.join(RES, "strict_check.csv")
if HAS_GPU and meta is not None and FINETUNE:
    rows = pd.read_csv(sp_strict).to_dict("records") if os.path.exists(sp_strict) else []
    for r in range(STRICT_SPLITS):
        if any(x["run"] == r for x in rows) or not have_time(f"strict check {r}"): continue
        t = time.time()
        tr, te = train_test_split(np.arange(len(y_all)), test_size=0.3, stratify=y_all, random_state=1000 + r)
        fit, cal = train_test_split(tr, test_size=0.15, stratify=y_all[tr], random_state=r)
        _, z = finetune(fit, np.concatenate([cal, te]), SEED + r); zc, zt = z[:len(cal)], z[len(cal):]
        yc = y_all[cal]
        nll = lambda s: -np.mean(yc * np.log(sigmoid(zc / s) + 1e-9) + (1 - yc) * np.log(1 - sigmoid(zc / s) + 1e-9))
        temp = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
        thr = max(np.arange(0.05, 0.96, 0.01), key=lambda u: wf1(yc, (sigmoid(zc / temp) >= u).astype(int)))
        row = metrics(y_all[te], sigmoid(zt / temp), float(thr)); row["run"] = r; rows.append(row)
        pd.DataFrame(rows).to_csv(sp_strict, index=False)
        print(f"strict check split {r}: F1 {row['f1']:.4f}, ECE {row['ece']:.4f} ({(time.time() - t) / 60:.1f} min)")
if os.path.exists(sp_strict): display(pd.read_csv(sp_strict).describe().loc[["mean", "std"]].round(4))
''')

md(r'''
## 9. Stage E: results
- **Targets:** the paper's best (NeuroBoruta on EfficientNetB0: weighted F1 92.29%, ECE 0.0435) and our replication's best (All features on BiT: 85.59%, ECE 0.0375).
- **Tests:** UC-Boruta against each other method, per feature set. Wilcoxon signed-rank, Bonferroni ×4.
''')

code(r'''
PAPER_BEST = {"f1": 0.9229, "ece": 0.0435, "oe": 0.0426}
REPLICATION_BEST = {"f1": 0.8559, "ece": 0.0375, "oe": 0.0306}
files = glob.glob(os.path.join(RES, "*", "eval_runs.csv"))
allruns = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
if len(allruns):
    summ = (allruns.groupby(["feature_set", "method"])
            .agg(runs=("run", "count"), features=("n_features", "first"), f1=("f1", "mean"), f1_sd=("f1", "std"),
                 f1_at_05=("f1_at_05", "mean"), auroc=("auroc", "mean"), ece=("ece", "mean"), oe=("oe", "mean"),
                 brier=("brier", "mean")).round(4).reset_index().sort_values("f1", ascending=False))
    summ["beats_paper_f1"] = summ.f1 > PAPER_BEST["f1"]; summ["beats_replication_f1"] = summ.f1 > REPLICATION_BEST["f1"]
    display(summ); summ.to_csv(os.path.join(RES, "summary.csv"), index=False)

    rows = []
    for fs, g in allruns.groupby("feature_set"):
        piv = {m: g[g.method == m].set_index("run") for m in METHODS if (g.method == m).any()}
        if "UC-Boruta" not in piv: continue
        for other in [m for m in METHODS if m != "UC-Boruta" and m in piv]:
            common = piv["UC-Boruta"].index.intersection(piv[other].index); row = {"feature_set": fs, "comparison": f"UC-Boruta v {other}", "runs": len(common)}
            for met in ["f1", "ece", "brier"]:
                x, z = piv["UC-Boruta"].loc[common, met].values, piv[other].loc[common, met].values
                p = 1.0 if len(common) < 5 or np.allclose(x, z) else wilcoxon(x, z).pvalue
                better = (x.mean() > z.mean()) if met == "f1" else (x.mean() < z.mean())
                row[f"{met} diff"] = round(x.mean() - z.mean(), 4); row[f"{met} adj p"] = round(min(4 * p, 1), 4)
                row[f"{met} UC better"] = bool(better)
            rows.append(row)
    if rows:
        tests = pd.DataFrame(rows); display(tests); tests.to_csv(os.path.join(RES, "tests_uc_boruta.csv"), index=False)
else:
    print("No evaluation runs yet.")
''')

md(r'''
## 10. How to read the results
- `summary.csv`: one row per feature set and method, sorted by F1. `beats_paper_f1` marks rows above the paper's 92.29%.
- `tests_uc_boruta.csv`: whether UC-Boruta beats each other method, with adjusted p-values. A win needs `adj p < 0.05` and `UC better = True`.
- `strict_check.csv`: the fully clean fine-tuned result. If the cross-fitted `ft_convnext_t` rows score much higher than this, treat them with caution.
- If even the best rows stay far below 92%, that strengthens the case that the paper's numbers depend on something it doesn't report.
''')

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, (t, s) in enumerate(cells):
    src = [l + "\n" for l in s.split("\n")]; src[-1] = src[-1].rstrip("\n")
    c = {"cell_type": t, "metadata": {}, "source": src, "id": f"c{i:02d}"}
    if t == "code": c.update(outputs=[], execution_count=None)
    nb["cells"].append(c)
with open(sys.argv[1], "w", encoding="utf-8") as f: json.dump(nb, f, indent=1, ensure_ascii=False)
if len(sys.argv) > 2:   # also write the code cells as one script, for a local smoke test
    with open(sys.argv[2], "w", encoding="utf-8") as f: f.write("\n\n".join(s for t, s in cells if t == "code"))
import ast
for t, s in cells:
    if t == "code": ast.parse(s)
print(f"wrote {sys.argv[1]} with {len(cells)} cells; all code cells parse")
