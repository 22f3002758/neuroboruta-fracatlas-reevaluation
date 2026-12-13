# v12: `fracatlas-figure-data`: motivation and plan

Built by `scripts\build_figdata.py`. The notebook code is also saved as `scripts\figdata_code.py`. The upload folder is `kaggle_push_figdata`. Built and pushed on 28 November 2026 to Kaggle CPU; finished in 0.52 hours. Results are in `results\our_model\check5_figure_data\`.

## 1. Where we stood

- **Every claim in the paper has its numbers,** from v1 to v11.
- **But no run saved the prediction for each image.** Every run kept only one row of metrics per split.
- **Without those predictions we cannot draw:**
  - reliability diagrams, the clearest picture of calibration;
  - a real confusion matrix;
  - bootstrap confidence intervals over images.

## 2. Motivation

- The paper's contribution 2 (calibration is cheap) is best shown with reliability diagrams: our pipeline and the paper's setup, each before and after temperature scaling.
- Medical reviewers expect a confusion matrix, with sensitivity and specificity.
- This needs no new method, only the predictions saved.

## 3. The rules

- **The code is copied unchanged** from `fracatlas-temperature-scaling` (v10): the metrics, the head, the temperature fit and the Keras fit. So the results must match v10 split by split.
- **The same 30 splits** (`random_state = 1000 + r`, 70/30) and seeds (`42 + r`).
- **All features in our pipeline,** so there is no selection overlap. On fresh splits, all features scored the same as nested UC-Boruta (93.25 against 93.24).
- **The temperature and the threshold are fitted on validation data only.**

## 4. The plan

| Part | What | Versions saved |
|---|---|---|
| 1 | Our 5 heads and their equal average | A: no scaling. B: temperature scaling. The tuned threshold of version C is saved per split |
| 2 | The paper's setup: EfficientNetB0 + NeuroBoruta and all features, the replication's tuned Keras network | A: as the paper. B: plus temperature scaling. The tuned threshold is also saved |

**Outputs** (in `/kaggle/working/figdata`):

- `part1_probs.csv.gz` and `part2_probs.csv`: one row per test image per split, with the true label and the probability for every model and version;
- `part1_temps.csv` and `part2_temps.csv`: the temperature and the tuned threshold for each split;
- `part1_reliability_bins.csv` and `part2_reliability_bins.csv`: the 10 confidence bins pooled over the 30 splits (count, mean confidence, accuracy), ready to plot;
- `part1_check.csv` and `part2_check.csv`: the mean metrics, printed next to v10's for comparison.

## 5. How the run was organised

- **Kaggle CPU, no internet.** Part 2 needs TensorFlow.
- **Inputs:**
  - the datasets `fracatlas-better-resume` and `fracatlas-ft-big-features`;
  - the outputs of `fracatlas-neuroboruta-replication` (v13), for Part 2;
  - the outputs of `fracatlas-temperature-scaling` (v10), for the check.
- **Saving:** Part 2 saves after every Keras fit, and resumes if it is stopped.
- **Expected time:** Part 1 about 15 minutes, Part 2 about 25 minutes (60 Keras fits).
- **Smoke test** (local, Part 1, 2 splits, 1.8 minutes): passed.
  - F1 matched v10 exactly for all 6 models.
  - ECE matched exactly for 3 heads. ConvNeXt-B and Tiny-512 differed slightly, and the 5-model average by 0.001. That is from scikit-learn giving slightly different networks on a different CPU, not from the code. On Kaggle it should match.
  - Part 2 could not be tested locally, because TensorFlow is not installed. Its Keras code is the same as v10's, which ran.

## 6. What counts as success

- The check lines match v10 within rounding.
- The pooled reliability bins show:
  - A against B on the paper's setup: B close to the diagonal;
  - our ensemble already close to the diagonal in A.

## 7. What actually happened

The run finished in 0.52 hours with all 30 splits. Every check line matched v10 exactly (F1 and ECE, both parts).

The figures were then drawn on the local PC with `scripts\make_figures.py`. Outputs are in `2_reports\figures\`:

| File | What it shows |
|---|---|
| `reliability_diagrams.png` and `.pdf` | Our 5-model average and EfficientNetB0 + NeuroBoruta, each before and after temperature scaling, with the share of predictions in each confidence bin |
| `confusion_matrices.png` and `.pdf` | Mean counts per test split: ours at threshold 0.5, ours with the tuned threshold, and the paper's setup |
| `confidence_intervals.csv` | 95% intervals for weighted F1, accuracy, sensitivity, specificity and AUROC |
| `*_data.csv` | The numbers behind each figure |

### How to describe them in the paper

- **Reliability diagrams:** the points pool the 30 test sets. The ECE in each legend is the mean of the 30 per-split values, the same as everywhere else in the paper. The same image appears in several test sets, so the points are not independent samples.
- **Confidence intervals:** bootstrap over images (1,000 resamples, seed 42). Each resample computes the metric on every split and averages the 30 values. They show the uncertainty from which images are in the dataset, not from training randomness.

### Results

| Model | Weighted F1 % | Sensitivity % | Specificity % | AUROC % |
|---|---|---|---|---|
| Ours: 5-model average, threshold 0.5 | 93.19 [92.47, 93.95] | 76.45 [73.44, 79.64] | 96.90 [96.34, 97.38] | 94.27 [93.17, 95.39] |
| Ours: 5-model average, tuned threshold | 93.10 [92.37, 93.89] | 74.91 [72.06, 78.03] | 97.18 [96.66, 97.62] | 94.27 [93.17, 95.39] |
| Ours: ConvNeXt-Small alone | 92.12 [91.32, 92.88] | 75.40 [72.55, 78.58] | 95.78 [95.21, 96.30] | 91.17 [89.71, 92.64] |
| Paper's setup: EfficientNetB0 + NeuroBoruta | 84.73 [83.77, 85.60] | 65.83 [63.06, 68.78] | 88.09 [87.20, 88.90] | 86.54 [85.22, 87.85] |
| Paper's setup: EfficientNetB0 + all features | 84.06 [83.15, 84.89] | 64.54 [61.91, 67.28] | 87.50 [86.71, 88.24] | 85.53 [84.17, 86.85] |

- **Calibration:** without scaling, both models are slightly overconfident (accuracy below confidence). Temperature scaling moves them to the diagonal; ours ends slightly underconfident in the 0.8 to 0.9 bin.
- **Confusion matrix:** of about 215 fractured images per test set, our average finds 164 and misses 51. The paper's setup finds 142 and misses 74. False alarms drop from 120 to 31.
- **Our model still misses about 1 fracture in 4.** This belongs in the limitations.
- **The 92.29% comparison:** the interval for our average starts at 92.47, just above it. The interval does not include training randomness or any uncertainty in the paper's number, so do not lean on this alone.
