# How to run the notebooks

The notebooks were run on Kaggle as a chain. Many of them read files that an earlier notebook saved, so most cannot run on their own. This guide says, for each one, what hardware it needs, which inputs to attach, how long it takes and what it produces.

To reproduce the paper, you only need notebook 18 (section 1). Notebooks 1 to 17 are the original runs; sections 2 to 6 explain how to run them.

## 1. Notebook 18: the final single notebook

`notebooks/18_fracatlas-our-pipeline.ipynb` reproduces every results table in the paper, except the shadow percentile comparison (that one is in notebook 5), in one run of about 2.6 hours on a Kaggle CPU. It does not repeat the slow steps: it loads the saved features and the features each selector chose, and re-scores them on the same splits with the same code. Results that need a GPU or many hours (the replication, the strict re-training, the paper's Keras network, the 7 damage weightings) are read from the original notebooks' outputs. At the end it compares every recomputed number with the original run.

### What it needs

| Input | Type | What the notebook uses it for |
|---|---|---|
| `fracatlas-better-resume` | dataset | features: fine-tuned ConvNeXt-Tiny, frozen DINOv2 and ConvNeXt-B |
| `fracatlas-ft-big-features` | dataset | features: fine-tuned ConvNeXt-Small and ConvNeXt-Tiny 512 |
| output of 3 `fracatlas-better-model` | notebook output | NeuroBoruta, Boruta and RFE selections and scores |
| output of 5 `fracatlas-uc-fix` | notebook output | UC-Boruta selections on 3 feature sets and scores |
| output of 6 `fracatlas-ensemble-uc` | notebook output | 3-model ensemble scores |
| output of 8 `fracatlas-ens5` | notebook output | UC-Boruta selections on 5 feature sets; 5-model ensemble scores |
| outputs of 10, 11 `fracatlas-nested-uc-a`, `-b` | notebook outputs | UC-Boruta selected inside splits 0 to 9 |
| outputs of 12, 13 `fracatlas-fresh-a`, `-b` | notebook outputs | UC-Boruta selected inside the 10 fresh splits |
| outputs of 9 `fracatlas-strict-ens`, 7 `fracatlas-ft-big` | notebook outputs | strict re-training results |
| outputs of 1, 14, 15, 16, 17 | notebook outputs | replication, temperature scaling and intervals on the paper's setup, UC-Boruta on the paper's backbones, damage weights |

Hardware: CPU. Internet: off. The same list is in `results/18_fracatlas-our-pipeline/kernel-metadata.json`.

### How to run it

The easiest way is from your PC with the Kaggle command-line tool, because it also sets the exact Kaggle environment our runs used (the `docker_image` line in `kernel-metadata.json`). Make a folder with two files: `notebooks/18_fracatlas-our-pipeline.ipynb`, renamed to `fracatlas-our-pipeline.ipynb`, and `results/18_fracatlas-our-pipeline/kernel-metadata.json`. Then run:

```
kaggle kernels push -p <folder>
```

This starts a new version of the private notebook `fracatlas-our-pipeline` with all inputs attached. When it finishes, download the outputs:

```
kaggle kernels output tarikasubhashhedaoo/fracatlas-our-pipeline -p <folder>
```

To run it in the browser instead: open the notebook on Kaggle (Code, then `fracatlas-our-pipeline`), click Edit, check that the inputs listed above are attached and the accelerator is None, then Save version, Save and Run All. If the browser uses a newer Kaggle environment than our runs, a few numbers may differ in the last decimals; section 11 of the notebook will show which.

### Settings at the top of the notebook

| Setting | Default | Meaning |
|---|---|---|
| `RETRAIN` | False | False: use the saved features, so every number equals the paper. True: rebuild the 5 feature sets from the X-ray images first. Needs a GPU, internet and the `orvile/fracatlas` dataset, takes about 5 more hours, gives slightly different numbers, and skips sections 7 to 12 (they depend on the saved selections). Not yet tested end to end. |
| `QUICK_TEST` | False | With `RETRAIN = True`: 600 images, 1 epoch, 2 splits, only to check the code runs. |

### How to check the result

Near the end of the log or the notebook, two lines should appear:

- `ALL NUMBERS MATCH THE PAPER'S RUNS` (sections 1 to 6, the main model)
- `ALL RECOMPUTED TABLES MATCH THE ORIGINAL RUNS` (sections 7 to 9; the table above it gives the largest difference per check)

Our run on 9 December 2026 printed both. Its outputs are in `results/18_fracatlas-our-pipeline/`. Section 12 of the notebook maps each paper section to the notebook section that shows it.

### If it stops early

Each stage saves its results as it finishes. If a session stops, attach that version's output as an extra input and run again; finished stages are loaded instead of recomputed.

### For someone else

The two datasets and the 13 notebook outputs are private to the account `tarikasubhashhedaoo`. Someone else can run notebook 18 only after they are made public, or after rebuilding them with notebooks 1 to 17 (section 5).

## 2. Before you start

- A Kaggle account with phone verification (needed for GPU and internet).
- Kaggle limits: a session stops after 12 hours, and the free GPU quota is about 30 hours a week. Long notebooks save their progress and stop themselves before the limit.
- To run a notebook on Kaggle: Create, then Notebook, then File, then Import notebook, and choose the `.ipynb` file. In the right-hand panel:
  - Session options: set Accelerator to GPU T4 x2 or None (CPU), as listed below, and switch Internet on where listed.
  - Input: Add input, then add the datasets or notebook outputs listed below.
  - Then Save version, Save and Run All (Commit). The outputs appear under the version's Output tab.

## 3. How the chain works

Some notebooks read another notebook's output directly (Kaggle lets you add a notebook's output as an input). Others read a Kaggle dataset that we made by uploading an earlier notebook's output. There are five such helper datasets:

| Helper dataset | What it holds | Made from the output of |
|---|---|---|
| `fracatlas-nb-resume` | The replication's saved progress: features and selections per backbone | 1 (earlier sessions) |
| `fracatlas-better-resume` | Frozen DINOv2, ConvNeXt-B and RAD-DINO features, and the fine-tuned ConvNeXt-Tiny features | 3 (GPU run) |
| `fracatlas-v2-eval-runs` | 30-split scores of NeuroBoruta, Boruta, RFE and all features on the 3 best feature sets | 3 (CPU run) |
| `fracatlas-uc-selected` | The features UC-Boruta (p95) selected on each feature set | 5 |
| `fracatlas-ft-big-features` | Fine-tuned ConvNeXt-Small and ConvNeXt-Tiny-512 features | 7 |

All five, and all the notebooks, are private to the account that made them (`tarikasubhashhedaoo`). Anyone else needs them made public first, or must rebuild them by running the chain (section 5).

The image data is the public Kaggle dataset `orvile/fracatlas`. Notebook 1 downloads its own copy from figshare instead.

```
FracAtlas images
├─ 1 replication ─┬─ 2 fixed shadows ─┐
│                 ├─ 14 temperature scaling, 16 figure data
│                 └─ 15 UC on paper backbones (also needs 2) ─ 17 UC weights
├─ 3 better model ─┬─ fracatlas-better-resume ──┬─ 4 first ensemble (local)
│   (GPU, then CPU)└─ fracatlas-v2-eval-runs ───┴─ 5 UC fix ─ fracatlas-uc-selected ─ 6 ensemble UC
├─ 7 ft big (GPU) ─ fracatlas-ft-big-features ─ 8 ens5 ─┬─ 10, 11 nested (a, b)
│                                                       └─ 12, 13 fresh (a, b)
└─ 9 strict ens (GPU, also needs 7's output and fracatlas-uc-selected)
```

## 4. Running each notebook (with the helper datasets available)

If the helper datasets exist, each notebook can be run by attaching the inputs in its row. Times are from our runs.

| # | Notebook | Hardware | Internet | Attach as input | Time | Main output |
|---|---|---|---|---|---|---|
| 1 | `01_fracatlas-neuroboruta-replication` | GPU for feature extraction, then CPU | On (downloads FracAtlas from figshare, installs keras-tuner) | `fracatlas-nb-resume` to resume; nothing for a fresh start | about 25 GPU h and 16 CPU h, over 5 sessions | `results\<backbone>\` features, selections, 30-split scores |
| 2 | `02_fracatlas-nb-fixed-shadows` | GPU | On | Output of notebook 1 | about 2.5 to 3 h per backbone, over more than one session | NeuroBoruta with shadows made once, per backbone |
| 3 | `03_fracatlas-better-model` | GPU first (stages A and B), then CPU (stages C to E) | On | `orvile/fracatlas`; for the CPU run also `fracatlas-better-resume` (or this notebook's own GPU output) | GPU 1 h 38 min, CPU 7 h 28 min | `better_results\` features, selections, `eval_runs.csv` per feature set |
| 4 | `04_fracatlas-first-ensemble-local.py` | Local PC, CPU | No | The `features` folder of `fracatlas-better-resume` | under 1 h | ensemble scores; see below |
| 5 | `05_fracatlas-uc-fix` | CPU | Off | `fracatlas-better-resume`, `fracatlas-v2-eval-runs` | about 3.4 h | fixed UC-Boruta selections and scores; `uc_p95_selected.json` |
| 6 | `06_fracatlas-ensemble-uc` | CPU | Off | `fracatlas-better-resume`, `fracatlas-uc-selected` | about 20 min | 3-model ensemble scores |
| 7 | `07_fracatlas-ft-big` | GPU | On | `orvile/fracatlas` | about 4.3 h | `ft_big\ft_convnext_s.npz`, `ft_convnext_t512.npz`, strict check |
| 8 | `08_fracatlas-ens5` | CPU | Off | `fracatlas-better-resume`, `fracatlas-ft-big-features`, `fracatlas-uc-selected` | about 1.3 h | `ens5\` 5-model ensemble scores |
| 9 | `09_fracatlas-strict-ens` | GPU | On | `orvile/fracatlas`, `fracatlas-better-resume`, `fracatlas-uc-selected`, output of notebook 7 | about 1.75 h | whole ensemble re-trained inside 5 splits |
| 10 | `10_fracatlas-nested-uc-a` | CPU | Off | `fracatlas-better-resume`, `fracatlas-ft-big-features`, output of notebook 8 | about 6.5 h | nested UC-Boruta, splits 0 to 4 |
| 11 | `11_fracatlas-nested-uc-b` | CPU | Off | same as 10 | about 6.5 h | nested UC-Boruta, splits 5 to 9 |
| 12 | `12_fracatlas-fresh-a` | CPU | Off | same as 10 | about 6.8 h | fresh splits, seeds 2000 to 2004 |
| 13 | `13_fracatlas-fresh-b` | CPU | Off | same as 10 | about 6.8 h | fresh splits, seeds 2005 to 2009 |
| 14 | `14_fracatlas-temperature-scaling` | CPU | Off | `fracatlas-better-resume`, `fracatlas-ft-big-features`, output of notebook 1 | about 2 h | `ts\` scores with and without temperature scaling |
| 15 | `15_fracatlas-uc-paper-backbones` | CPU | On (installs keras-tuner) | Outputs of notebooks 1 and 2 | about 9.2 h | `uc_paper\` three parts |
| 16 | `16_fracatlas-figure-data` | CPU | Off | `fracatlas-better-resume`, `fracatlas-ft-big-features`, outputs of notebooks 1 and 14 | about 0.5 h | `figdata\` per-image probabilities |
| 17 | `17_fracatlas-uc-weights` | CPU | Off | `fracatlas-better-resume`, `fracatlas-v2-eval-runs`, `fracatlas-uc-selected`, outputs of notebooks 1 and 15 | about 3.5 h | `uc_weights\` 7 weight settings |
| 18 | `18_fracatlas-our-pipeline` (final single notebook) | CPU | Off | see section 1 | about 2.6 h | every results table in the paper except the shadow percentile comparison (that one is in notebook 5), and a check that they equal the original runs |

Pairs 10 and 11, and 12 and 13, are independent halves. Run both, at the same time if you like. Their combined files are in the results folders of 11 and 13.

### Notebook 4 (local script)

```
pip install numpy pandas scikit-learn scipy joblib
python notebooks/04_fracatlas-first-ensemble-local.py <features folder> <output folder> [number of splits, default 30]
```

`<features folder>` is the `features` folder inside `fracatlas-better-resume`.

### Resuming a notebook that stopped

Notebooks 1, 2, 3, 7, 9, 10 to 13, 15 and 17 save after every step. If one stops at the 12-hour limit (its log says the time budget was reached), add that version's output as an input to the same notebook and run it again. It copies the saved files and carries on.

## 5. Rebuilding everything from scratch

Without the helper datasets, run in this order and make each helper dataset from an output as you go (in the output tab: New Dataset, or download and upload the folder):

1. Notebook 1 (several sessions, each resumed from the previous output). Then notebook 2.
2. Notebook 3, GPU run. Make `fracatlas-better-resume` from its `better_results` folder.
3. Notebook 3, CPU run, with `fracatlas-better-resume` attached. Make `fracatlas-v2-eval-runs` from the `eval_runs.csv` files (one folder per feature set).
4. Notebook 4 locally (optional; one row of the ablation table).
5. Notebook 5. Make `fracatlas-uc-selected` from its `uc_p95_selected.json`.
6. Notebook 6.
7. Notebook 7. Make `fracatlas-ft-big-features` from its `ft_big` folder.
8. Notebook 8, then 9, then 10 to 13.
9. Notebooks 14, 15, 16 and 17.

GPU fine-tuning (notebooks 3, 7 and 9) is not bit-for-bit repeatable, so a rebuild gives numbers close to the paper's but not identical. Everything after the features is repeatable if the Kaggle environment is the same.

## 6. Getting exactly the paper's numbers

- Use the helper datasets above rather than re-extracting features.
- Pin the Kaggle environment our runs used. Add this line to the notebook's `kernel-metadata.json` when pushing with the Kaggle command-line tool:

  `"docker_image": "gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66"`

  Newer library versions train the small heads slightly differently. On a PC with scikit-learn 1.9.0 the per-image probabilities differed from ours by up to 0.08. With the pinned environment, a re-run of the main pipeline reproduced all 36,750 per-image probabilities exactly.
- Compare with the folder of the same number in `results/`.
