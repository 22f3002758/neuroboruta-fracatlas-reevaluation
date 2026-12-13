import json, sys

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md(r'''
# NeuroBoruta on FracAtlas: replicating the paper's experiment

This notebook repeats the experiment from **Gharoun et al., "Leveraging Neural Networks and Calibration Measures for Confident Feature Selection", IEEE TETCI 9(3), 2025**, and compares the results with the paper's Tables II, III and IV.

**Pipeline (same order as the paper):**
1. Download **FracAtlas** (figshare, CC BY 4.0) and label each X-ray as fractured or not fractured.
2. Turn every image into **256 numbers** with 5 frozen pre-trained networks: InceptionResNetV2, DenseNet121, EfficientNetB0, BiT and ViT.
3. Split the data 70/30. On the 70% part, select features with **NeuroBoruta**, **Boruta**, **RFE**, and also keep **all features** as a fourth option.
4. **Phase 1:** tune an MLP with Keras Tuner Hyperband for each backbone and method.
5. **Phase 2:** retrain that MLP from scratch on **30 random 70/30 splits** and measure F1, ECE and OE.
6. Run Wilcoxon signed-rank tests with Bonferroni correction, and print side-by-side comparisons with the paper.

## How to run on Kaggle
1. **Settings → Accelerator → GPU T4 x2** (or P100). **Settings → Internet → On** (needed to download the data and model weights).
2. Run once with `QUICK_TEST = True` (about 20–30 min) to check that everything works.
3. Set `QUICK_TEST = False`, then click **Save Version → Save & Run All (Commit)**. It runs in the background.
4. The full run takes about **3 hours per backbone**, which is more than one Kaggle session (12 h limit). The notebook saves progress after every step and stops cleanly at `TIME_BUDGET_HOURS`. To continue:
   **Add Input → Your Work → Notebooks → this notebook's latest version**, then *Save & Run All* again. Finished steps are loaded from that output and skipped.

## Will the numbers match the paper exactly?
No, not exactly. The paper leaves several details unstated, and the dataset has changed since publication. Expect results **close to** the paper (similar ranking of methods and similar size of effects), not identical decimals. Every guess is listed below and can be changed in the config cell.

| Detail | Paper says | This notebook uses |
|---|---|---|
| Dataset | 4,083 images (713 fractured, 3,366 not) | Current figshare version (v7, 4,073 images) |
| 256-dim output | "output fixed to 256" | Frozen backbone → global average pooling → untrained `Dense(256)` with a fixed seed. This matches the parameter counts in Table I exactly for InceptionResNetV2, DenseNet121 and EfficientNetB0. |
| BiT / ViT weights | BiT ResNet50 ImageNet-21k; ViT pre-trained on ImageNet | `timm` weights: `resnetv2_50x1_bit.goog_in21k`, `vit_base_patch16_224.augreg_in21k_ft_in1k` |
| F1 averaging | not stated | `weighted` (positive-class and macro F1 are also saved) |
| Boruta importance | MDA (permutation) in the text | Random Forest impurity importance (MDI), as in the common BorutaPy package; 200 trees; one-hit rule; shadows reshuffled every round |
| NeuroBoruta shadows | Algorithm 1 run before the loop | New noisy shadows every round (set `NB_REGEN_SHADOWS=False` to make them once) |
| Normalisation | "Normalize" | StandardScaler |
| Optimizer, batch size | not stated | Adam (default learning rate), batch 64 |
| Phase-2 training | 1000 epochs | 1000 epochs with early stopping (patience 30, best weights restored, 20% validation) |
| ECE / OE bins | M bins | 10 bins, top-label confidence |
''')

code(r'''
# ============ CONFIG ============
QUICK_TEST = False         # True = small, fast check of the whole pipeline. False = the full replication.

BACKBONES = ["BiT", "ViT", "DenseNet121", "EfficientNetB0", "InceptionResNetV2"]
METHODS   = ["NeuroBoruta", "Boruta", "RFE", "AllFeatures"]
SEED = 42

# Feature selection (paper section IV-C)
NB_MAX_ITER, BORUTA_MAX_ITER = 100, 100
C_NOISE, C_PERTURB = 3, 3          # noise scale for shadows and for perturbation
NB_EPOCHS = 100                    # shallow 64-8 ANN inside NeuroBoruta
NB_REGEN_SHADOWS = True
BORUTA_TREES, RFE_TREES, RFE_CV, RFE_STEP = 200, 100, 5, 1

# Phase 1 tuning (Keras Tuner Hyperband)
TUNER_MAX_EPOCHS, TUNER_FACTOR, TUNER_PATIENCE = 100, 3, 30

# Phase 2 evaluation
EVAL_RUNS, EVAL_EPOCHS, EVAL_PATIENCE = 30, 1000, 30
BATCH = 64
ECE_BINS = 10
F1_AVERAGE = "weighted"            # "weighted", "macro" or "binary" (fractured class only)

TIME_BUDGET_HOURS = 9.5           # stop starting new steps after this, so Kaggle can save the output

if QUICK_TEST:
    BACKBONES = ["DenseNet121"]
    NB_MAX_ITER, BORUTA_MAX_ITER, NB_EPOCHS = 3, 3, 20
    RFE_STEP = 32
    TUNER_MAX_EPOCHS = 9
    EVAL_RUNS, EVAL_EPOCHS = 3, 60

WORK = "/kaggle/working" if __import__("os").path.isdir("/kaggle/working") else "."
RESULTS_NAME = "results_quick" if QUICK_TEST else "results"
print("Quick test" if QUICK_TEST else "FULL replication", "| backbones:", BACKBONES)
''')

code(r'''
# ============ SETUP ============
import os, sys, gc, json, time, glob, shutil, hashlib, zipfile, subprocess, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    try: tf.config.experimental.set_memory_growth(g, True)
    except Exception as e: print(e)
import keras
from keras import layers
try:
    import keras_tuner as kt
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "keras-tuner"], check=True)
    import keras_tuner as kt

import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt

print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| keras-tuner", kt.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))

T0 = time.time()
def elapsed_h(): return (time.time() - T0) / 3600
def have_time(step):
    if elapsed_h() > TIME_BUDGET_HOURS:
        print(f"Skipping {step}: time budget reached ({elapsed_h():.1f} h). "
              "Add this version's output as input and run again to continue.")
        return False
    return True

RES = os.path.join(WORK, RESULTS_NAME)
os.makedirs(RES, exist_ok=True)

# Resume: copy finished steps from an earlier version's output, if one is attached as input.
copied = 0
if os.path.isdir("/kaggle/input"):
    print("Inputs attached:", os.listdir("/kaggle/input"))
# Find saved results anywhere under /kaggle/input: any folder holding <backbone>/features.npz.
srcs = sorted({os.path.dirname(os.path.dirname(f))
               for f in glob.glob("/kaggle/input/**/features.npz", recursive=True)
               if os.path.basename(os.path.dirname(f)) in BACKBONES
               and (RESULTS_NAME == "results_quick") == ("results_quick" in f)})
print("Saved results found in:", srcs if srcs else "none")
for src in srcs:
    for f in glob.glob(os.path.join(src, "**", "*"), recursive=True):
        if os.path.isfile(f):
            dst = os.path.join(RES, os.path.relpath(f, src))
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(f, dst); copied += 1
print(f"Resumed {copied} saved files" if copied else "Starting fresh (no earlier output attached)")

def bdir(bb):
    d = os.path.join(RES, bb); os.makedirs(d, exist_ok=True); return d
def save_json(obj, path):
    with open(path, "w") as f: json.dump(obj, f)
def load_json(path):
    with open(path) as f: return json.load(f)
''')

md(r'''
## 1. Get the FracAtlas dataset
If you added FracAtlas as a Kaggle input, it is used directly. Otherwise the notebook downloads `FracAtlas.zip` (about 338 MB) from figshare (article 22363012).
''')

code(r'''
FIGSHARE_URL = "https://ndownloader.figshare.com/files/65518038"
FIGSHARE_MD5 = "fe9da2c7c285915ebee69dfdab8fd396"

def find_csv(root):
    hits = [p for p in glob.glob(os.path.join(root, "**", "dataset.csv"), recursive=True)]
    return hits[0] if hits else None

# The images are only needed if some backbone's features have not been saved yet.
NEED_IMAGES = not all(os.path.exists(os.path.join(RES, b, "features.npz")) for b in BACKBONES)
CSV = find_csv("/kaggle/input") if os.path.isdir("/kaggle/input") else None
if CSV is None:
    CSV = find_csv("/tmp/fracatlas") if os.path.isdir("/tmp/fracatlas") else None
if CSV is None and NEED_IMAGES:
    import requests
    zpath = "/tmp/FracAtlas.zip"
    if not os.path.exists(zpath):
        print("Downloading FracAtlas from figshare ...")
        with requests.get(FIGSHARE_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                for chunk in r.iter_content(1 << 20): f.write(chunk)
    md5 = hashlib.md5(open(zpath, "rb").read()).hexdigest()
    print("Checksum OK" if md5 == FIGSHARE_MD5 else f"Checksum differs ({md5}): figshare may have a newer version.")
    with zipfile.ZipFile(zpath) as z: z.extractall("/tmp/fracatlas")
    CSV = find_csv("/tmp/fracatlas")
assert CSV or not NEED_IMAGES, ("dataset.csv not found. If the figshare link changed, add the FracAtlas dataset "
             "with 'Add Input' and run again.")
print("Using", CSV) if NEED_IMAGES else print("All image features already saved: skipping the image download")
''')

code(r'''
if NEED_IMAGES:
    # Match each row of dataset.csv to its image file. Prefer files inside an 'images' folder.
    DATA_ROOT = os.path.dirname(CSV)
    all_imgs = [p for p in glob.glob(os.path.join(os.path.dirname(DATA_ROOT), "**", "*"), recursive=True)
                if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    all_imgs.sort(key=lambda p: (0 if (os.sep + "images" + os.sep) in p else 1, p))
    by_name = {}
    for p in all_imgs: by_name.setdefault(os.path.basename(p), p)

    meta = pd.read_csv(CSV)
    print("CSV columns:", list(meta.columns))
    assert {"image_id", "fractured"} <= set(meta.columns), "Expected columns image_id and fractured"
    meta["path"] = meta["image_id"].map(by_name)
    missing = meta["path"].isna().sum()
    if missing: print(f"Warning: {missing} rows have no image file and are dropped")
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    y_all = meta["fractured"].astype(int).values

    print(f"Images: {len(meta)}  | fractured: {y_all.sum()}  | not fractured: {(y_all == 0).sum()}")
    print("Paper reports: 4,083 images | fractured: 713 | not fractured: 3,366")
''')

md(r'''
## 2. Turn images into 256 numbers (transfer learning)
Each image is converted to RGB and resized to 299×299 (InceptionResNetV2) or 224×224 (the others). The backbone is frozen and topped with an untrained `Dense(256)`, so each backbone gives a 256-number vector per image.
''')

code(r'''
from PIL import Image, ImageFile
from concurrent.futures import ThreadPoolExecutor
ImageFile.LOAD_TRUNCATED_IMAGES = True   # at least one FracAtlas JPEG is slightly truncated; read what is there

def load_both(path):
    im = Image.open(path).convert("RGB")
    return (np.asarray(im.resize((224, 224), Image.BILINEAR), dtype=np.uint8),
            np.asarray(im.resize((299, 299), Image.BILINEAR), dtype=np.uint8))

IMG224 = IMG299 = None
def get_images():
    global IMG224, IMG299
    if IMG224 is None:
        t = time.time()
        with ThreadPoolExecutor(8) as ex: pairs = list(ex.map(load_both, meta["path"].tolist()))
        IMG224 = np.stack([a for a, _ in pairs]); IMG299 = np.stack([b for _, b in pairs])
        print(f"Loaded {len(pairs)} images in {time.time() - t:.0f}s")
    return IMG224, IMG299

PAPER_PARAMS = {"InceptionResNetV2": 54_730_208, "DenseNet121": 7_299_904, "EfficientNetB0": 4_377_507,
                "BiT": 24_024_896, "ViT": 86_389_248}

def extract_keras(name):
    A = keras.applications
    ctor, prep, size = {
        "InceptionResNetV2": (A.InceptionResNetV2, A.inception_resnet_v2.preprocess_input, 299),
        "DenseNet121":       (A.DenseNet121, A.densenet.preprocess_input, 224),
        "EfficientNetB0":    (A.EfficientNetB0, A.efficientnet.preprocess_input, 224)}[name]
    imgs = get_images()[1 if size == 299 else 0]
    base = ctor(include_top=False, weights="imagenet", input_shape=(size, size, 3), pooling="avg")
    base.trainable = False
    head = layers.Dense(256, kernel_initializer=keras.initializers.GlorotUniform(seed=SEED), bias_initializer="zeros")
    model = keras.Sequential([keras.Input((size, size, 3)), base, head])
    print(f"{name}: {model.count_params():,} parameters (paper Table I: {PAPER_PARAMS[name]:,})")
    out = [model(prep(imgs[i:i + 32].astype("float32")), training=False).numpy() for i in range(0, len(imgs), 32)]
    del model, base; keras.backend.clear_session()
    return np.concatenate(out)

def extract_timm(name):
    import torch, timm
    mid = {"BiT": "resnetv2_50x1_bit.goog_in21k", "ViT": "vit_base_patch16_224.augreg_in21k_ft_in1k"}[name]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model(mid, pretrained=True, num_classes=0).eval().to(dev)
    mean = torch.tensor(m.pretrained_cfg["mean"]).view(1, 3, 1, 1).to(dev)
    std = torch.tensor(m.pretrained_cfg["std"]).view(1, 3, 1, 1).to(dev)
    torch.manual_seed(SEED)
    head = torch.nn.Linear(m.num_features, 256)
    torch.nn.init.xavier_uniform_(head.weight); torch.nn.init.zeros_(head.bias)
    head = head.eval().to(dev)
    n = sum(p.numel() for p in m.parameters()) + sum(p.numel() for p in head.parameters())
    print(f"{name} ({mid}): {n:,} parameters (paper Table I: {PAPER_PARAMS[name]:,})")
    imgs, out = get_images()[0], []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            x = torch.from_numpy(imgs[i:i + 32]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            out.append(head(m((x - mean) / std)).cpu().numpy())
    del m, head
    if dev == "cuda": torch.cuda.empty_cache()
    return np.concatenate(out)

FEATS = {}
for bb in BACKBONES:
    f = os.path.join(bdir(bb), "features.npz")
    if not os.path.exists(f):
        X = extract_timm(bb) if bb in ("BiT", "ViT") else extract_keras(bb)
        np.savez_compressed(f, X=X.astype("float32"), y=y_all)
    d = np.load(f); FEATS[bb] = (d["X"], d["y"])
    print(bb, "features:", FEATS[bb][0].shape)
IMG224 = IMG299 = None  # free memory
''')

md(r'''
## 3. Metrics
- **F1:** uses `F1_AVERAGE`.
- **Brier:** mean of (p − y)².
- **ECE:** Σ (|Bₘ|/n)·|acc − conf| over 10 confidence bins.
- **OE:** Σ (|Bₘ|/n)·conf·max(conf − acc, 0).
''')

code(r'''
def ece_oe(y, p, bins=ECE_BINS):
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    acc = (pred == y).astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    ece = oe = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            w = m.mean(); a, c = acc[m].mean(), conf[m].mean()
            ece += w * abs(a - c); oe += w * c * max(c - a, 0.0)
    return ece, oe

def f1(y, pred):
    return f1_score(y, pred, average=F1_AVERAGE, zero_division=0)

def all_metrics(y, p):
    pred = (p >= 0.5).astype(int); ece, oe = ece_oe(y, p)
    return {"f1": f1(y, pred),
            "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "f1_fractured": f1_score(y, pred, zero_division=0),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, average=F1_AVERAGE, zero_division=0),
            "recall": recall_score(y, pred, average=F1_AVERAGE, zero_division=0),
            "ece": ece, "oe": oe, "brier": float(np.mean((p - y) ** 2))}

def class_weights(y):
    n, c = len(y), np.bincount(y, minlength=2)
    return {k: n / (2.0 * c[k]) for k in range(2)}
''')

md(r'''
## 4. Feature selection methods
### NeuroBoruta (Algorithms 1 and 2)
- Noisy shadows: `shuffle(f + C·N(0, std(f)))`.
- A shallow 64→8 ReLU network is trained on the real and shadow features.
- Each feature is perturbed in turn: `shuffle(f + C·σ·N(0,1))`.
- Measured damage: drop in F1, rise in Brier, rise in ECE. Each is min-max scaled.
- A real feature gets a **hit** if it beats the best shadow on any one of the three.
- Features with at least one hit are kept.
''')

code(r'''
def noisy_shadows(X, C, rng):
    sh = np.empty_like(X)
    for j in range(X.shape[1]):
        f = X[:, j]
        sh[:, j] = rng.permutation(f + C * rng.normal(0.0, f.std(), size=f.shape))
    return sh

def shallow_ann(d):
    m = keras.Sequential([keras.Input((d,)), layers.Dense(64, activation="relu"),
                          layers.Dense(8, activation="relu"), layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer="adam", loss="binary_crossentropy")
    return m

def minmax(v):
    lo, hi = v.min(), v.max()
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

def run_neuroboruta(X, y, ckpt):
    n, d = X.shape
    state = load_json(ckpt) if os.path.exists(ckpt) else {"iter": 0, "hits": [0] * d}
    hits = np.array(state["hits"])
    shadows = None if NB_REGEN_SHADOWS else noisy_shadows(X, C_NOISE, np.random.default_rng(SEED))
    cw = class_weights(y)
    for it in range(state["iter"], NB_MAX_ITER):
        if not have_time(f"NeuroBoruta iteration {it}"): return None
        t = time.time(); rng = np.random.default_rng(SEED + it); keras.utils.set_random_seed(SEED + it)
        sh = noisy_shadows(X, C_NOISE, rng) if NB_REGEN_SHADOWS else shadows
        D = StandardScaler().fit_transform(np.hstack([X, sh])).astype("float32")
        keras.backend.clear_session()
        model = shallow_ann(2 * d)
        model.fit(D, y, epochs=NB_EPOCHS, batch_size=BATCH, class_weight=cw, verbose=0)
        predict = lambda A: model(A, training=False).numpy().ravel()
        p = predict(D); base_f1 = f1(y, (p >= 0.5).astype(int))
        base_bs = np.mean((p - y) ** 2); base_ece = ece_oe(y, p)[0]
        delta = np.zeros((3, 2 * d))
        for j in range(2 * d):
            col = D[:, j].copy()
            D[:, j] = rng.permutation(col + C_PERTURB * col.std() * rng.standard_normal(n))
            q = predict(D)
            D[:, j] = col
            delta[0, j] = max(base_f1 - f1(y, (q >= 0.5).astype(int)), 0)
            delta[1, j] = max(np.mean((q - y) ** 2) - base_bs, 0)
            delta[2, j] = max(ece_oe(y, q)[0] - base_ece, 0)
        delta = np.vstack([minmax(r) for r in delta])
        thr = delta[:, d:].max(axis=1, keepdims=True)
        hits += (delta[:, :d] > thr).any(axis=0)
        save_json({"iter": it + 1, "hits": hits.tolist()}, ckpt)
        if it % 10 == 0 or it == NB_MAX_ITER - 1:
            print(f"  NeuroBoruta iter {it + 1}/{NB_MAX_ITER}: {int((hits > 0).sum())} features with a hit "
                  f"({time.time() - t:.0f}s/iter)")
    return np.where(hits > 0)[0].tolist()

def run_boruta(X, y, ckpt):
    n, d = X.shape
    state = load_json(ckpt) if os.path.exists(ckpt) else {"iter": 0, "hits": [0] * d}
    hits = np.array(state["hits"])
    for it in range(state["iter"], BORUTA_MAX_ITER):
        if not have_time(f"Boruta iteration {it}"): return None
        rng = np.random.default_rng(SEED + it)
        sh = np.column_stack([rng.permutation(X[:, j]) for j in range(d)])
        rf = RandomForestClassifier(n_estimators=BORUTA_TREES, n_jobs=-1, random_state=SEED + it,
                                    class_weight="balanced")
        rf.fit(np.hstack([X, sh]), y)
        imp = rf.feature_importances_
        hits += imp[:d] > imp[d:].max()
        save_json({"iter": it + 1, "hits": hits.tolist()}, ckpt)
    print(f"  Boruta: {int((hits > 0).sum())} features with a hit")
    return np.where(hits > 0)[0].tolist()

def run_rfe(X, y, bb):
    scoring = {"weighted": "f1_weighted", "macro": "f1_macro", "binary": "f1"}[F1_AVERAGE]
    sel = RFECV(RandomForestClassifier(n_estimators=RFE_TREES, n_jobs=-1, random_state=SEED),
                step=RFE_STEP, cv=StratifiedKFold(RFE_CV, shuffle=True, random_state=SEED), scoring=scoring)
    sel.fit(X, y)
    pd.DataFrame({"mean_test_score": sel.cv_results_["mean_test_score"]}).to_csv(
        os.path.join(bdir(bb), "rfe_curve.csv"), index=False)
    print(f"  RFE: {int(sel.support_.sum())} features")
    return np.where(sel.support_)[0].tolist()
''')

md(r'''
## 5. MLP tuning (phase 1) and repeated evaluation (phase 2)
''')

code(r'''
def build_mlp(d, units):
    m = keras.Sequential([keras.Input((d,))] + [layers.Dense(u, activation="relu") for u in units]
                         + [layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"], jit_compile=False)
    return m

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

def fit_eval(Xtr, ytr, Xte, yte, units, seed):
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr).astype("float32"), sc.transform(Xte).astype("float32")
    m = build_mlp(Xtr.shape[1], units)
    m.fit(Xtr, ytr, epochs=EVAL_EPOCHS, batch_size=BATCH, validation_split=0.2, class_weight=class_weights(ytr),
          callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=EVAL_PATIENCE, restore_best_weights=True)],
          verbose=0)
    p = m.predict(Xte, verbose=0).ravel()
    del m; keras.backend.clear_session(); gc.collect()
    return all_metrics(yte, p)
''')

md(r'''
## 6. Run everything
Each backbone goes through: selection → tuning → phase-1 check → 30-run evaluation. Every finished step is saved to `results/<backbone>/`.
''')

code(r'''
for bb in BACKBONES:
    print(f"\n========== {bb}  (elapsed {elapsed_h():.2f} h) ==========")
    X, y = FEATS[bb]; D = bdir(bb)
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)
    Xtr, ytr, Xte, yte = X[idx_tr], y[idx_tr], X[idx_te], y[idx_te]

    # --- feature selection on the 70% training part only ---
    sel_path = os.path.join(D, "selected.json")
    selected = load_json(sel_path) if os.path.exists(sel_path) else {}
    for method in METHODS:
        if method in selected: continue
        if not have_time(f"{bb}/{method} selection"): break
        t = time.time(); print(f"[{bb}] selecting with {method} ...")
        if method == "NeuroBoruta": s = run_neuroboruta(Xtr, ytr, os.path.join(D, "nb_state.json"))
        elif method == "Boruta":    s = run_boruta(Xtr, ytr, os.path.join(D, "boruta_state.json"))
        elif method == "RFE":       s = run_rfe(Xtr, ytr, bb)
        else:                       s = list(range(X.shape[1]))
        if s is None: break
        if len(s) == 0:
            print(f"  {method} kept no features; falling back to all features for evaluation")
            s = list(range(X.shape[1]))
        selected[method] = s; save_json(selected, sel_path)
        print(f"  {method}: {len(s)} features in {(time.time() - t) / 60:.1f} min")

    # --- phase 1: tune the MLP architecture ---
    arch_path = os.path.join(D, "arch.json")
    arch = load_json(arch_path) if os.path.exists(arch_path) else {}
    for method in METHODS:
        if method in arch or method not in selected: continue
        if not have_time(f"{bb}/{method} tuning"): break
        t = time.time(); cols = selected[method]
        units = tune(Xtr[:, cols], ytr, f"{bb}_{method}")
        p1 = fit_eval(Xtr[:, cols], ytr, Xte[:, cols], yte, units, SEED)
        arch[method] = {"units": units, "phase1_test": p1}; save_json(arch, arch_path)
        print(f"  [{bb}] {method}: MLP {tuple(units)} | phase-1 test F1 {p1['f1']:.4f}, ECE {p1['ece']:.4f} "
              f"({(time.time() - t) / 60:.1f} min)")

    # --- phase 2: 30 fresh splits, same splits for every method (paired) ---
    runs_path = os.path.join(D, "eval_runs.csv")
    runs = pd.read_csv(runs_path) if os.path.exists(runs_path) else pd.DataFrame()
    done = set(zip(runs.get("method", []), runs.get("run", [])))
    stop = False
    for r in range(EVAL_RUNS):
        a, b = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1000 + r)
        for method in METHODS:
            if (method, r) in done or method not in arch: continue
            if not have_time(f"{bb} evaluation run {r}"): stop = True; break
            cols = selected[method]
            m = fit_eval(X[a][:, cols], y[a], X[b][:, cols], y[b], arch[method]["units"], SEED + r)
            m.update(backbone=bb, method=method, run=r)
            runs = pd.concat([runs, pd.DataFrame([m])], ignore_index=True); runs.to_csv(runs_path, index=False)
        if stop: break
        if r % 5 == 4 or r == EVAL_RUNS - 1:
            print(f"  [{bb}] evaluation: {r + 1}/{EVAL_RUNS} runs done ({elapsed_h():.2f} h elapsed)")
print("\nFinished all steps that fit in the time budget.")
''')

md(r'''
## 7. Compare with the paper
Paper values are copied from Tables II, III and IV.
''')

code(r'''
PAPER_FEATS = {"NeuroBoruta": {"BiT": 136, "ViT": 108, "DenseNet121": 142, "EfficientNetB0": 163, "InceptionResNetV2": 146},
               "Boruta":      {"BiT": 54,  "ViT": 82,  "DenseNet121": 50,  "EfficientNetB0": 63,  "InceptionResNetV2": 46},
               "RFE":         {"BiT": 12,  "ViT": 9,   "DenseNet121": 17,  "EfficientNetB0": 16,  "InceptionResNetV2": 19},
               "AllFeatures": {b: 256 for b in ["BiT", "ViT", "DenseNet121", "EfficientNetB0", "InceptionResNetV2"]}}
# Table III: (F1 %, ECE, OE)
PAPER_T3 = {
 "NeuroBoruta": {"BiT": (91.8975, .0438, .0425), "ViT": (84.4447, .0516, .0476), "DenseNet121": (92.1251, .0417, .0404),
                 "EfficientNetB0": (92.2934, .0435, .0426), "InceptionResNetV2": (92.1289, .0409, .0396)},
 "Boruta":      {"BiT": (89.8880, .0549, .0534), "ViT": (82.1482, .0573, .0544), "DenseNet121": (87.5310, .0653, .0635),
                 "EfficientNetB0": (91.7173, .0430, .0416), "InceptionResNetV2": (90.1771, .0497, .0479)},
 "RFE":         {"BiT": (85.6458, .0731, .0712), "ViT": (81.1578, .0666, .0637), "DenseNet121": (90.4590, .0489, .0476),
                 "EfficientNetB0": (88.8263, .0557, .0536), "InceptionResNetV2": (88.7183, .0573, .0556)},
 "AllFeatures": {"BiT": (88.8248, .0582, .0574), "ViT": (73.2837, .0883, .0838), "DenseNet121": (92.0658, .0440, .0429),
                 "EfficientNetB0": (91.8203, .0447, .0435), "InceptionResNetV2": (91.4029, .0452, .0438)}}
# Table IV adjusted p-values (F1, ECE, OE)
PAIRS = [("NeuroBoruta", "Boruta"), ("NeuroBoruta", "RFE"), ("NeuroBoruta", "AllFeatures"),
         ("Boruta", "RFE"), ("Boruta", "AllFeatures"), ("RFE", "AllFeatures")]
PAPER_T4 = {
 "BiT":               [(0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (.0003, .0770, .0193), (0, 0, 0)],
 "ViT":               [(0, .0678, .0154), (0, 0, 0), (0, 0, 0), (.2186, 0, .0003), (0, 0, 0), (0, 0, 0)],
 "DenseNet121":       [(0, 0, 0), (0, 0, 0), (1.0, .3634, .2429), (.0166, .0001, .0002), (0, 0, 0), (0, 0, .0001)],
 "EfficientNetB0":    [(.0121, 1.0, 1.0), (0, 0, 0), (.0260, .8417, 1.0), (0, 0, 0), (1.0, .7448, .5044), (0, 0, 0)],
 "InceptionResNetV2": [(0, 0, 0), (0, 0, 0), (.0011, .0002, .0001), (0, 0, 0), (0, 0, .0001), (0, 0, 0)]}

done_bbs = [bb for bb in BACKBONES if os.path.exists(os.path.join(bdir(bb), "eval_runs.csv"))]
allruns = pd.concat([pd.read_csv(os.path.join(bdir(bb), "eval_runs.csv")) for bb in done_bbs], ignore_index=True) \
          if done_bbs else pd.DataFrame()

# ---- Table II: number of features and MLP architecture ----
rows = []
for bb in BACKBONES:
    sp, ap = os.path.join(bdir(bb), "selected.json"), os.path.join(bdir(bb), "arch.json")
    if not os.path.exists(sp): continue
    sel = load_json(sp); arch = load_json(ap) if os.path.exists(ap) else {}
    for m in METHODS:
        if m in sel:
            rows.append({"Method": m, "Backbone": bb, "Features (ours)": len(sel[m]),
                         "Features (paper)": PAPER_FEATS[m][bb],
                         "MLP (ours)": tuple(arch.get(m, {}).get("units", []))})
table2 = pd.DataFrame(rows); display(table2)
''')

code(r'''
# ---- Table III: mean ± std over the evaluation runs, next to the paper ----
if len(allruns):
    rows = []
    for (bb, m), g in allruns.groupby(["backbone", "method"]):
        pf1, pece, poe = PAPER_T3[m][bb]
        rows.append({"Backbone": bb, "Method": m, "Runs": len(g),
                     "F1 % (ours)": f"{100 * g.f1.mean():.2f} ± {100 * g.f1.std():.2f}", "F1 % (paper)": f"{pf1:.2f}",
                     "ECE (ours)": f"{g.ece.mean():.4f} ± {g.ece.std():.4f}", "ECE (paper)": f"{pece:.4f}",
                     "OE (ours)": f"{g.oe.mean():.4f} ± {g.oe.std():.4f}", "OE (paper)": f"{poe:.4f}"})
    table3 = pd.DataFrame(rows); display(table3)
    table3.to_csv(os.path.join(RES, "table3_comparison.csv"), index=False)

    extra = allruns.groupby(["backbone", "method"])[["accuracy", "precision", "recall", "f1_weighted", "f1_macro",
                                                     "f1_fractured", "brier"]].mean().round(4)
    print("Extra metrics (like the paper's supplementary Table S.I):"); display(extra)

    # ---- Did NeuroBoruta win, as the paper claims? ----
    wins = []
    for bb, g in allruns.groupby("backbone"):
        mean = g.groupby("method")[["f1", "ece", "oe"]].mean()
        wins.append({"Backbone": bb, "Best F1": mean.f1.idxmax(), "Best ECE": mean.ece.idxmin(),
                     "Best OE": mean.oe.idxmin()})
    print("Which method was best (paper: NeuroBoruta best F1 on all; best ECE/OE except EfficientNetB0):")
    display(pd.DataFrame(wins))
else:
    print("No evaluation runs yet.")
''')

code(r'''
# ---- Fig. 2: box plots ----
if len(allruns):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = {"NeuroBoruta": "#1a73e8", "Boruta": "#e8710a", "RFE": "#188038", "AllFeatures": "#9334e6"}
    bbs = [b for b in BACKBONES if b in set(allruns.backbone)]
    for ax, (metric, label) in zip(axes, [("f1", "F1 score"), ("ece", "ECE"), ("oe", "OE")]):
        w = 0.8 / len(METHODS)
        for k, m in enumerate(METHODS):
            data = [allruns[(allruns.backbone == b) & (allruns.method == m)][metric].values for b in bbs]
            pos = [i + (k - (len(METHODS) - 1) / 2) * w for i in range(len(bbs))]
            bp = ax.boxplot(data, positions=pos, widths=w * 0.9, patch_artist=True, showfliers=True)
            for patch in bp["boxes"]: patch.set_facecolor(colors[m]); patch.set_alpha(0.75)
        ax.set_xticks(range(len(bbs))); ax.set_xticklabels(bbs, rotation=30); ax.set_title(label); ax.grid(alpha=.3)
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=colors[m]) for m in METHODS], METHODS, loc="lower left")
    plt.tight_layout(); plt.savefig(os.path.join(RES, "fig2_boxplots.png"), dpi=150); plt.show()
''')

code(r'''
# ---- Table IV: Wilcoxon signed-rank + Bonferroni (x6 comparisons per backbone and metric) ----
if len(allruns):
    rows = []
    for bb, g in allruns.groupby("backbone"):
        piv = {m: g[g.method == m].set_index("run") for m in METHODS}
        for k, (a, b) in enumerate(PAIRS):
            if a not in piv or b not in piv: continue
            common = piv[a].index.intersection(piv[b].index)
            row = {"Backbone": bb, "Comparison": f"{a} v {b}", "Runs": len(common)}
            for j, met in enumerate(["f1", "ece", "oe"]):
                x, z = piv[a].loc[common, met].values, piv[b].loc[common, met].values
                p = 1.0 if len(common) < 2 or np.allclose(x, z) else wilcoxon(x, z).pvalue
                adj = min(p * len(PAIRS), 1.0)
                paper = PAPER_T4[bb][k][j]
                row[f"{met} adj p (ours)"] = round(adj, 4)
                row[f"{met} adj p (paper)"] = paper
                row[f"{met} agrees?"] = "yes" if (adj < .05) == (paper < .05) else "no"
            rows.append(row)
    table4 = pd.DataFrame(rows); display(table4)
    table4.to_csv(os.path.join(RES, "table4_comparison.csv"), index=False)
    agree = table4[[c for c in table4.columns if c.endswith("agrees?")]].values.ravel()
    print(f"Significance agrees with the paper in {np.mean(agree == 'yes') * 100:.0f}% of comparisons "
          f"(note: with fewer than 30 runs, p-values are not comparable).")
''')

md(r'''
## 8. How to read the results
- **Close to the paper:** NeuroBoruta keeps more features than Boruta, which keeps more than RFE. NeuroBoruta has the best or near-best F1 and mostly lower ECE/OE. Most significance decisions agree.
- **Different from the paper:** check the assumptions table at the top first. The usual causes are:
  1. **F1 averaging.** Try `F1_AVERAGE = "macro"` or `"binary"`.
  2. **The 256-dim layer.** The paper's exact setup is unknown.
  3. **The newer dataset version** (4,073 vs 4,083 images).
- Output files in `results/`: `table3_comparison.csv`, `table4_comparison.csv`, `fig2_boxplots.png`, and per-backbone `selected.json`, `arch.json`, `eval_runs.csv`.
''')

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"},
                                 "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
for i, (t, s) in enumerate(cells):
    src = [l + "\n" for l in s.split("\n")]; src[-1] = src[-1].rstrip("\n")
    c = {"cell_type": t, "metadata": {}, "source": src, "id": f"c{i:02d}"}
    if t == "code": c.update(outputs=[], execution_count=None)
    nb["cells"].append(c)

out = sys.argv[1]
with open(out, "w", encoding="utf-8") as f: json.dump(nb, f, indent=1, ensure_ascii=False)

# syntax check of every code cell (display() is a notebook builtin)
import ast
for t, s in cells:
    if t == "code": ast.parse(s)
print("wrote", out, "with", len(cells), "cells; all code cells parse")
