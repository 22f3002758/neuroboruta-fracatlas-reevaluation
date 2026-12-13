# Guide to `fracatlas-neuroboruta-replication.ipynb`

*Written 23 November 2026. This guide explains what each cell and function does, and why each setting has the value it has.*

---

## 1. The big picture

The notebook repeats the experiment of Gharoun et al. (IEEE TETCI 2025) on the FracAtlas fracture X-rays, in the same order as the paper:

```
X-ray images
  → 5 frozen pretrained networks, each giving 256 numbers per image    (cells c06–c07)
  → feature selection on a 70% training part: NeuroBoruta, Boruta,
    RFE, or all features                                               (cells c10–c11, c15)
  → Phase 1: Hyperband picks an MLP shape for each backbone × method   (cells c13, c15)
  → Phase 2: retrain that MLP on 30 random 70/30 splits                (cells c13, c15)
  → tables and figures next to the paper's numbers                     (cells c16–c20)
```

**Why it is built this way:**
- **The paper's own structure:** it has two phases, tuning and then 30-run evaluation, and compares 4 methods on 5 backbones.
- **Kaggle's limits:** a session lasts at most 12 hours, so every step saves its result and can resume.

---

## 2. Cell c00: introduction and the assumptions table

This cell has no code. Its most important part is the **"Paper says / This notebook uses"** table. The paper leaves many details out, and every place where we had to guess is listed there. If the results differ from the paper, these guesses are the first suspects.

| Guess | Why we chose it |
|---|---|
| Current figshare dataset (v7) | The paper's exact version is no longer available. |
| Untrained `Dense(256)` on top of the frozen network | The paper says the "output [is] fixed to 256". With this layer, the parameter counts match the paper's Table I exactly for 3 backbones, which is good evidence that this is what they did. |
| BiT and ViT weights from `timm` | They are the closest public versions of the models the paper names. |
| Weighted F1 | The paper doesn't say. Weighted F1 gives numbers closest to theirs, and the other F1 types are saved too. |
| Boruta with Random Forest impurity importance | This is what the common BorutaPy package does. The paper's text mentions permutation importance (MDA). |
| New noisy shadows every NeuroBoruta round | This is closer to how Boruta normally works. It can be switched off. |
| StandardScaler for "Normalize" | This is the most common reading of the word. |
| Adam, batch size 64 | These are not stated in the paper, so we used standard defaults. |
| Early stopping in phase 2 | Training "1000 epochs" with nothing else would overfit and take far too long. |
| 10 bins for ECE/OE | This is the usual choice in the calibration literature. |

---

## 3. Cell c01: configuration (every parameter explained)

### General

| Parameter | Value | Meaning | Why this value |
|---|---|---|---|
| `QUICK_TEST` | False | True runs a tiny version of the whole pipeline. | It catches bugs in about 20 minutes instead of losing a 9-hour run. |
| `BACKBONES` | 5 networks | The image models that turn X-rays into numbers. | The same 5 as the paper. |
| `METHODS` | 4 | NeuroBoruta, Boruta, RFE and AllFeatures. | The same 4 as the paper. AllFeatures is the "no selection" baseline. |
| `SEED` | 42 | Starting point for all random numbers. | It makes the runs repeatable. 42 is a common convention. |

### Feature selection (paper section IV-C)

| Parameter | Value | Meaning | Why this value |
|---|---|---|---|
| `NB_MAX_ITER` | 100 | Number of NeuroBoruta rounds. | It matches Boruta's usual 100. More rounds give more stable hit counts. |
| `BORUTA_MAX_ITER` | 100 | Number of Boruta rounds. | The BorutaPy default. |
| `C_NOISE` | 3 | Size of the noise added when making "shadow" features. | The paper's value of C. Large noise makes shadows truly useless, so they are a fair "random" baseline. |
| `C_PERTURB` | 3 | Size of the noise used to damage one feature when testing it. | The same C as in the paper. |
| `NB_EPOCHS` | 100 | Training length of the small 64-8 network inside each NeuroBoruta round. | Long enough for the small network to fit. It is not stated exactly in the paper. |
| `NB_REGEN_SHADOWS` | True | Make new shadows every round, or once at the start. | The paper's Algorithm 1 seems to make them once, but new shadows each round avoid luck from one bad shadow set. It is listed as an assumption. |
| `BORUTA_TREES` | 200 | Trees in Boruta's random forest. | Enough for stable importances on 512 columns (256 real plus 256 shadow). |
| `RFE_TREES` | 100 | Trees in RFE's random forest. | RFE fits many forests, one per feature removed, so fewer trees keeps the run time reasonable. |
| `RFE_CV` | 5 | Cross-validation folds inside RFECV. | The usual default. It picks how many features to keep. |
| `RFE_STEP` | 1 | Features removed per RFE step. | One at a time is the most precise and matches the usual setting. It is the slowest choice, so the quick test uses 32. |

### Phase 1: tuning the MLP (Keras Tuner Hyperband)

| Parameter | Value | Meaning | Why this value |
|---|---|---|---|
| `TUNER_MAX_EPOCHS` | 100 | Most epochs any candidate network gets. | The paper's Hyperband setting. |
| `TUNER_FACTOR` | 3 | How many candidates Hyperband keeps at each stage. Only the best third of the candidates survive to train longer. | The Hyperband default and the paper's value. |
| `TUNER_PATIENCE` | 30 | Stop a candidate when its validation loss hasn't improved for 30 epochs. | It saves time on hopeless candidates. |

### Phase 2: evaluation

| Parameter | Value | Meaning | Why this value |
|---|---|---|---|
| `EVAL_RUNS` | 30 | Number of random 70/30 splits. | The paper's protocol. 30 paired runs give enough data for Wilcoxon tests. |
| `EVAL_EPOCHS` | 1000 | Maximum training epochs. | The paper's number. In practice early stopping ends training much sooner. |
| `EVAL_PATIENCE` | 30 | Early stopping patience. | It matches the tuner, so the two phases behave the same. |
| `BATCH` | 64 | Batch size. | A common default. The paper doesn't say. |
| `ECE_BINS` | 10 | Bins for the calibration error. | The standard choice. |
| `F1_AVERAGE` | "weighted" | How F1 is averaged over the two classes. | The paper doesn't say. Weighted F1 is dominated by the large "not fractured" class, which explains the paper's high numbers best. |

### Safety

| Parameter | Value | Meaning | Why this value |
|---|---|---|---|
| `TIME_BUDGET_HOURS` | 9.5 | Stop starting new steps after 9.5 hours. | Kaggle kills sessions at 12 hours. Stopping early leaves time to save the output. It was lowered to 9.5 after a run hit the 12-hour limit (version 9). |
| `WORK`, `RESULTS_NAME` | paths | Where results are saved. | Quick-test results go to a separate folder, so they never mix with the real ones. |

---

## 4. Cell c02: setup and resume

| Piece | What it does | Why |
|---|---|---|
| Imports and `set_memory_growth` | Loads TensorFlow, Keras, keras-tuner, scikit-learn and SciPy. Lets TensorFlow take GPU memory gradually. | Without memory growth, TensorFlow grabs the whole GPU and PyTorch (used for BiT and ViT) can't run. |
| `elapsed_h()` | Hours since the notebook started. | Used for the time budget. |
| `have_time(step)` | Returns False, with a message, once the budget is used up. | Every long step asks it first, so the notebook stops cleanly instead of being killed. |
| Resume block | Searches `/kaggle/input` for an earlier run's `results/<backbone>/features.npz`, and copies all its files into the working folder. | It lets a later session continue where the last one stopped. Finished steps are skipped because their files already exist. |
| `bdir`, `save_json`, `load_json` | Small helpers for each backbone's folder and for JSON files. | They keep the main loop short. |

---

## 5. Cells c03–c05: getting the data

| Piece | What it does | Why |
|---|---|---|
| `FIGSHARE_URL`, `FIGSHARE_MD5` | Download link and checksum for FracAtlas. | The checksum tells you if figshare has changed the file. |
| `find_csv(root)` | Finds `dataset.csv` anywhere below a folder. | Kaggle unpacks datasets in different folder layouts. |
| `NEED_IMAGES` | True only when some backbone's features are still missing. | On a resumed run the 338 MB download is skipped. One run failed when figshare refused the download (error 403), and this check avoids that. |
| Cell c05 | Matches each CSV row to its image file. It prefers files in an `images` folder, drops rows with no image, and makes the labels `y_all` (1 = fractured). It prints our image counts next to the paper's. | Some copies of FracAtlas hold the same file name twice. Printing the counts shows any difference from the paper straight away. |

---

## 6. Cells c06–c07: turning images into 256 numbers

| Function | What it does | Why |
|---|---|---|
| `LOAD_TRUNCATED_IMAGES = True` | Lets PIL read a slightly broken JPEG. | At least one FracAtlas file is truncated, and without this the run crashes. |
| `load_both(path)` | Opens one image as RGB and returns 224×224 and 299×299 copies. | InceptionResNetV2 needs 299 px and the others need 224 px. Making both at once reads each file only once. |
| `get_images()` | Loads every image with 8 threads and keeps them in memory. | It is much faster than reading the disk again for every backbone. |
| `PAPER_PARAMS` | Parameter counts from the paper's Table I. | They are printed next to ours, to check that we built the same model. |
| `extract_keras(name)` | For InceptionResNetV2, DenseNet121 and EfficientNetB0: a frozen ImageNet model with average pooling, then an untrained `Dense(256)` with a fixed seed. It runs in batches of 32. | It is the paper's "frozen backbone, output fixed to 256". The layer is never trained, so it is a fixed random projection. The fixed seed makes it the same every run. |
| `extract_timm(name)` | The same for BiT and ViT, using PyTorch `timm` models with their own normalisation, plus a random `Linear(·, 256)` with Xavier initialisation. | Keras has no good BiT or ViT models. Xavier is Keras's Glorot initialisation, so both paths build the same kind of layer. |
| Main loop | For each backbone, extracts and saves `features.npz` if it is missing, then loads it into `FEATS`. Frees the images at the end. | Saving means extraction never has to run twice. Freeing the images avoids the out-of-memory crash seen in version 7. |

---

## 7. Cells c08–c09: metrics

| Function | What it does | Why |
|---|---|---|
| `ece_oe(y, p)` | Predicts with a 0.5 cut-off and takes each prediction's confidence. It groups the predictions into 10 confidence bins. **ECE** is the weighted average gap between confidence and accuracy. **OE** counts only the over-confident part (confidence above accuracy), weighted by confidence. | These are the paper's two calibration metrics, with the paper's formulas. |
| `f1(y, pred)` | F1 using `F1_AVERAGE`. | One place to switch the averaging type. |
| `all_metrics(y, p)` | F1 (weighted, macro and fractured-class only), accuracy, precision, recall, ECE, OE and Brier. | It saves every metric, so other F1 types can be compared later without re-running. Brier is the mean squared error of the probabilities. |
| `class_weights(y)` | Weight for each class = n / (2 × class count). Fractured images get about 2.8 and not-fractured about 0.6. | Only about 18% of images are fractured. Without weights a network learns to say "not fractured" too often. |

---

## 8. Cells c10–c11: the three feature selectors

### `noisy_shadows(X, C, rng)`

- **What it does:** for every real feature, makes a fake "shadow" copy: the values plus large Gaussian noise (C × the feature's spread), then shuffled across images.
- **Why:** a shadow has the same scale as the real feature but no link to the label. A real feature is only useful if it beats such random copies. This is the core Boruta idea, and NeuroBoruta's Algorithm 1 adds the noise.

### `shallow_ann(d)`

- **What it does:** a small network, d inputs → 64 → 8 → 1, with ReLU layers and a sigmoid output, trained with Adam on cross-entropy.
- **Why:** this is the paper's 64-8 network. It is kept small so it can be trained 100 times quickly.

### `minmax(v)`

- **What it does:** rescales a vector to the range 0–1.
- **Why:** F1, Brier and ECE changes have very different sizes. Scaling makes them comparable.

### `run_neuroboruta(X, y, ckpt)`: one round, step by step

1. Make shadows and put real and shadow features side by side (2 × 256 columns), then standardise.
2. Train the shallow network on all of it, with class weights.
3. Record the baseline F1, Brier and ECE.
4. For **each** of the 512 columns: damage it (add C_PERTURB × its spread of noise, then shuffle) and predict again. Record how much F1 drops, and how much Brier and ECE rise. Negative changes count as 0. Then restore the column.
5. Min-max scale each of the three damage rows.
6. A real feature gets a **hit** if, on **any** of the three measures, its damage is larger than the **best shadow's** damage.
7. Save the hit counts after every round (the checkpoint), so a killed run can resume.

At the end, every feature with at least one hit is kept.

**Why each choice:**
- **Three measures:** this is NeuroBoruta's idea. A feature matters if it helps accuracy *or* calibration.
- **"Beat the best shadow":** the strict Boruta rule. A feature has to beat even the luckiest random column.
- **"At least one hit in 100 rounds" ("one-hit rule"):** our reading of the paper, which gives no statistical test.

**Things to be aware of:**
- **The damage is measured on the same data the network was trained on.** The paper doesn't mention a held-out part, so we followed it.
- **The one-hit rule is very lenient.** It is why NeuroBoruta keeps 90–120 features here.

### `run_boruta(X, y, ckpt)`

- **What it does:** each round, shuffles every column to make shadows (no noise) and fits a 200-tree balanced random forest. A real feature gets a hit when its importance beats the **largest** shadow importance. Features with at least one hit are kept.
- **Why:** this is the classic Boruta loop, with the same one-hit rule as NeuroBoruta so the two are compared fairly.
- **Difference from BorutaPy:** BorutaPy uses a binomial statistical test instead of the one-hit rule.

### `run_rfe(X, y, bb)`

- **What it does:** RFECV with a 100-tree random forest. It removes the least important feature one at a time, scores each feature count by 5-fold cross-validated F1, and keeps the best count. It saves the score curve to `rfe_curve.csv`.
- **Why:** this is the paper's RFE baseline. Cross-validation chooses how many features to keep, instead of a fixed number.

---

## 9. Cell c13: the classifier (phases 1 and 2)

| Function | What it does | Why |
|---|---|---|
| `build_mlp(d, units)` | An MLP with ReLU layers of the given sizes and a sigmoid output, Adam and cross-entropy. `jit_compile=False`. | The paper's classifier. XLA compiling was turned off after it caused crashes in version 8. |
| `tune(Xtr, ytr, name)` | Standardises the data, then runs Hyperband over 1–4 layers of 16–1024 units (step 32). It uses a 20% validation split, class weights and early stopping, keeps the candidate with the best validation accuracy, and returns its layer sizes. | The paper's search space and objective. The search uses only the training part. |
| `fit_eval(...)` | Standardises (fitted on the training part only), builds the chosen MLP and trains it for up to 1000 epochs. It uses early stopping on a 20% validation slice and restores the best weights. Then it predicts the test part and returns `all_metrics`. It clears memory afterwards. | It is one phase-2 run. Clearing memory each time prevents the slow leak that crashed version 7. |

**Note:** the decision cut-off is always **0.5**, with no tuned threshold and no temperature scaling. That is what the paper describes, and it is one reason why our later pipeline, which tunes both, does better.

---

## 10. Cell c15: the main loop

For each backbone:

1. **One fixed 70/30 split** with seed 42.
2. **Feature selection** on that 70% only, for each method. Results go to `selected.json`. If a method keeps 0 features, it falls back to all features, so the run can't crash.
3. **Phase 1:**
   - tune the MLP for each method and save it to `arch.json`;
   - also fit it once and report the score on the 30% part (`phase1_test`), for information only.
4. **Phase 2:**
   - 30 new splits (seeds 1000–1029);
   - every method uses the **same** splits, so the results can be compared run by run (paired);
   - each run is appended to `eval_runs.csv` straight away.

**Why:**
- **Same splits for every method:** a paired Wilcoxon test is only valid when the methods are tested on the same data.
- **Saving after every run:** the notebook can stop and resume at any point.

**Limitation:** the features are selected once, on the seed-42 split, and that data overlaps the test parts of the 30 evaluation splits. The paper seems to do the same. We measured the effect of this kind of overlap in our own pipeline (nested check, about 0.3 F1 points).

---

## 11. Cells c16–c20: comparing with the paper

| Cell / object | What it does |
|---|---|
| `PAPER_FEATS` | The paper's Table II: number of features kept. |
| `PAPER_T3` | The paper's Table III: F1, ECE and OE for every backbone × method. |
| `PAPER_T4`, `PAIRS` | The paper's Table IV: adjusted p-values for the 6 method pairs. |
| Table II (c17) | Our feature counts and MLP shapes next to the paper's. |
| Table III (c18) | Our mean ± standard deviation next to the paper's values. It also prints extra metrics and which method won on each backbone. Saved to `table3_comparison.csv`. |
| Figure 2 (c19) | Box plots of F1, ECE and OE over the 30 runs, like the paper's Figure 2. Saved to `fig2_boxplots.png`. |
| Table IV (c20) | Paired Wilcoxon tests with Bonferroni ×6 (6 pairs per backbone and metric). Each row says whether our significance agrees with the paper's. Saved to `table4_comparison.csv`. |

**Why Bonferroni ×6:** 6 comparisons are made for each backbone and metric, so each p-value is multiplied by 6 to keep false alarms below 5% overall. This is the paper's correction.

---

## 12. Cell c21: how to read the results

The cell lists what "close to the paper" would look like:
- NeuroBoruta keeps more features than Boruta, which keeps more than RFE;
- NeuroBoruta has the best F1.

If the results differ, it suggests checking first:
1. the F1 averaging;
2. the 256-dimension layer;
3. the dataset version.

---

## 13. What the run actually found (for context)

- **Best F1:** 85.6% (BiT, all features), against the paper's best of 92.29%.
- **Significance:** NeuroBoruta was **not** significantly better than Boruta on any of the 5 backbones. The paper reports 5 of 5.
- **Feature counts:** the order was different from the paper. Boruta kept about 250 features (the paper: about 50), and NeuroBoruta kept 90–120 (the paper: 108–163).

The likely reasons are in the assumptions table (section 2): the unknown 256-dimension layer, the dataset version, the F1 averaging and the importance type used by Boruta. The paper doesn't give enough detail to pin down which one causes the gap.

Full details: `F:\Arup_research\replication-report.md`.
