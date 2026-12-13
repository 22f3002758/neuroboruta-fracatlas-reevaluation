# Our Kaggle notebooks in order: starting point, motivation and plan

This file walks through every Kaggle run of our own model, in the order we ran them. Each section has three parts:

- **Starting point:** what the previous run gave us.
- **Motivation:** why the next run was needed.
- **Plan:** what the run was set up to do.

The result of each run appears as the starting point of the next one. The last section covers the three runs started on 24 November 2026, which have no results yet.

**About the numbering:** v1 to v9 are our own sequence numbers for this file. They are not Kaggle's version numbers. For example, our v1 and v2 are both versions of the same notebook, `fracatlas-better-model`. The replication's own v1 to v13 (in `results\replication\earlier_attempts`) are a separate series, summarised under "Before v1".

Each run also has its own detailed file in `2_reports\run_plans\`, named after its Kaggle notebook:

| Our no. | Detailed file |
|---|---|
| v1 | `fracatlas-better-model-v1.md` |
| v2 | `fracatlas-better-model-v2.md` |
| (local) | `ensemble-py-local.md` |
| v3 | `fracatlas-uc-fix.md` |
| v4 | `fracatlas-ensemble-uc.md` |
| v5 | `fracatlas-ft-big.md` |
| v6 | `fracatlas-ens5.md` |
| v7 | `fracatlas-strict-ens.md` |
| v8 | `fracatlas-nested-uc-a-and-b.md` |
| v9 | `fracatlas-nb-fixed-shadows-and-fresh-a-and-b.md` |

## Overview

| Our no. | Kaggle notebook | Machine | Time | Output folder (under `results\our_model\`) | Headline F1 % |
|---|---|---|---|---|---|
| | `fracatlas-neuroboruta-replication` | GPU | 13 versions | `results\replication\v13_final` | 85.59 |
| v1 | `fracatlas-better-model` (GPU run) | GPU T4 | 1 h 38 min | `step1_features_and_finetune_better_v1` | strict check 92.12 |
| v2 | `fracatlas-better-model` (CPU run) | CPU | 7 h 28 min | `step2_selection_and_eval_better_v2` | 92.29 |
| (local) | none, `scripts\ensemble.py` on the PC | local CPU | 20 min | `step3_ensemble_all_features` | 92.37 |
| v3 | `fracatlas-uc-fix` | CPU | 3.4 h | `step4_uc_boruta_fix_uc_fix_v1` | 92.41 |
| v4 | `fracatlas-ensemble-uc` | CPU | 20 min | `step5_ensemble_3_models_ensemble_uc_v1` | 92.96 |
| v5 | `fracatlas-ft-big` | GPU | 4.3 h | `step6_bigger_finetune_ft_big_v1` | strict Small 92.45 |
| v6 | `fracatlas-ens5` | CPU | 1.3 h | `step7_final_ensemble_5_models_ens5_v2` | 93.54 |
| v7 | `fracatlas-strict-ens` | GPU | 1.75 h | `check1_strict_ensemble_strict_ens_v1` | 92.88 |
| v8 | `fracatlas-nested-uc-a` and `-b` | CPU, 2 in parallel | about 6.5 h each | `check2_nested_uc_boruta` | 93.37 |
| v9 | `fracatlas-nb-fixed-shadows`, `fracatlas-fresh-a`, `fracatlas-fresh-b` | 1 GPU, 2 CPU | running | not yet downloaded | |

## Before v1: the replication

**What it was:** 13 versions of `fracatlas-neuroboruta-replication`, rebuilding the paper's experiment for all 5 backbones (EfficientNetB0, DenseNet121, InceptionResNetV2, BiT, ViT).

**What it gave us:**

- Best F1 was **85.59%** (BiT, all features), against the paper's claimed **92.29%**.
- NeuroBoruta was never significantly better than plain Boruta.
- Changing the selector moved F1 by only a point or two, while every backbone sat between 80 and 86%.

## v1: `fracatlas-better-model`, GPU run

**Starting point:** the replication above. We could not reach the paper's number with its method, and we did not know whether 92% was reachable on FracAtlas at all under a clean test.

**Motivation:**

- The features looked like the limit, not the selector. The paper's backbones are older ImageNet models, frozen, and never trained on X-rays. A selector can only drop features; it cannot make weak features strong.
- Leakage was one possible explanation for the paper's number, so any good result of ours had to come with proof that it was not leaking.

**Plan:**

- Extract features with three frozen modern encoders: DINOv2, ConvNeXt-Base and RAD-DINO (an X-ray model).
- Fine-tune ConvNeXt-Tiny on FracAtlas with 5-fold cross-fitting, so no image's features come from a model that saw it.
- Run a strict check: fine-tune from scratch inside 5 evaluation splits and compare with the cross-fitted result.
- Run only the GPU stages, then stop, so no GPU hours go to CPU work.
- Fix the rules before seeing results: the same 30 splits as the replication (`random_state = 1000 + r`), selection on the seed-42 split as in the replication, and everything learned only from each split's training part.

## v2: `fracatlas-better-model`, CPU run

**Starting point (from v1):**

- 4 feature sets extracted in 1 h 38 min.
- Strict check: **92.12%** on 5 splits.

**Motivation:**

- We needed to know which feature sets were worth the expensive selection and evaluation work.
- The main question: does feature selection matter once the features are good? We also wanted to test our calibration-aware selector, UC-Boruta, against the paper's NeuroBoruta.

**Plan:**

- Screen the 4 feature sets with a quick AUROC check and keep the top 3.
- Run 5 selectors on each: UC-Boruta, NeuroBoruta, Boruta, RFE and all features.
- Score every selection with the same calibrated classifier on the 30 splits: 3 small networks plus logistic regression, temperature scaling and an F1-tuned threshold, all fitted on a validation slice of the training part.
- Compare the selectors with paired Wilcoxon tests, Bonferroni corrected.
- Same notebook as v1, run without a GPU and with v1's output attached.

## Local step: ensemble on all features (not a Kaggle run)

**Starting point (from v2):**

- The screen ranked fine-tuned Tiny first (AUROC 0.935), then DINOv2 (0.899), ConvNeXt-Base (0.894) and RAD-DINO (0.846, dropped).
- Best single model: fine-tuned Tiny + RFE, **92.29%**. That is a tie with the paper on F1, with less than half its ECE (0.019 against 0.0435).
- The strict check (92.12%) matched the cross-fitted all-features result (92.16%), so there was no sign of leakage.
- UC-Boruta failed: it kept only 3 features and scored 86.45%.

**Motivation:** a tie is not a win. Combining heads trained on different feature sets is a cheap way to gain. The three feature sets come from different models, so their errors should partly differ.

**Plan:** average the calibrated outputs of the heads (fine-tuned Tiny, DINOv2, ConvNeXt-Base), with weights, temperature and threshold fitted on the validation slice. It needs little compute, so it ran on the local PC in 20 minutes with `scripts\ensemble.py`.

## v3: `fracatlas-uc-fix`

**Starting point:**

- From the local step: the weighted 3-head ensemble reached **92.37%**. The F1 gain was not significant, but ECE (0.014) and Brier improved significantly.
- From v2: UC-Boruta had kept only 3 to 20 features and came last.

**Motivation:**

- UC-Boruta keeping almost nothing looked like a bug, not a property of the data.
- The diagnosis: a hit needs a feature to beat the 95th percentile of the shadows, so a useless feature hits about 5% of the time. The binomial test still assumed 50%, as in classic Boruta. Features hitting 20 to 40% of the time were therefore judged worse than chance and rejected.

**Plan:**

- Set the test's chance level to p0 = 1 − P/100.
- Keep accepted features, plus tentative ones with a hit rate above p0.
- Try P = 95 (the original setting), 80 and 50 on the top 3 feature sets.
- Change nothing else: the same selection split, 30 splits and classifier, so the results compare directly with v2.

The maths is in `uc-boruta-maths.md`.

## v4: `fracatlas-ensemble-uc`

**Starting point (from v3):**

- Fixed UC-Boruta became the best selector on all 3 feature sets.
- It beat NeuroBoruta and Boruta significantly on F1 and Brier.
- Best single model: fine-tuned Tiny + UC-p95, **92.41%** with 213 features.

**Motivation:**

- The ensemble improved calibration but not F1, and UC-Boruta improved each single head.
- Selecting features before ensembling might make each head sharper and less noisy, so the average could gain F1 too.

**Plan:** the same ensemble as the local step, but each head uses only its UC-p95 features: 213 for fine-tuned Tiny, 257 for DINOv2, 324 for ConvNeXt-Base. It ran on Kaggle CPU because the selected-feature files and the evaluation code were already there.

## v5: `fracatlas-ft-big`

**Starting point (from v4):**

- **92.96%** F1, ECE 0.014.
- +0.67 over the paper's 92.29%, with 25 of 30 splits above it.
- Significantly better than every single model.

**Motivation:**

- Every result so far said fine-tuning was the biggest lever: fine-tuned Tiny beat the frozen models by about 3 points.
- A larger model, a higher resolution and a stronger training recipe were the obvious next step. v1 had used the smallest model that fitted one session.
- The GPU quota had to reset first.

**Plan:**

- Fine-tune ConvNeXt-Small at 384 px for 15 epochs, and ConvNeXt-Tiny at 512 px for 12 epochs. Both cross-fitted with the same 5 folds as the Tiny run.
- Use a stronger recipe: more augmentation, stochastic depth 0.2, label smoothing 0.05, flip test-time augmentation.
- Run a strict check of ConvNeXt-Small inside splits 0 to 4, saving the raw logits.
- Save after every fold, so a later session can resume.

## v6: `fracatlas-ens5`

**Starting point (from v5):**

- Two new feature sets: Small (logit AUROC 0.946) and Tiny-512 (0.943).
- Strict ConvNeXt-Small: **92.45%**, against 92.12% for Tiny on the same splits.

**Motivation:** the new models were stronger than Tiny, so adding them to the UC ensemble should raise the score further.

**Plan:**

- Run fixed UC-Boruta (p95) on the two new feature sets.
- Build ensembles over all 5 feature sets: 3 fine-tuned models plus DINOv2 and ConvNeXt-Base.
- Compare 14 combinations (equal or weighted average, UC or all features), with the same 30 splits and head.

**First try failed:** the first Kaggle version stopped after 16 seconds because it could not find the attached file `uc_p95_selected.json`. The log is in `step7_ens5_v1_failed_first_try`. The rerun with the input attached correctly is the result below.

## v7: `fracatlas-strict-ens`

**Starting point (from v6):**

- Equal average of the 5 models on UC features: **93.54% ± 0.68**, ECE 0.014.
- 29 of 30 splits above the paper.

**Motivation:**

- 93.54% rested on two shortcuts:
  1. cross-fitted features for 3 fine-tuned models;
  2. a feature selection made on the seed-42 split, which overlaps the evaluation splits.
- The single-model strict checks had passed, but the full ensemble had never been checked end to end. Before claiming a win over the paper, we needed proof that the ensemble was not leaking.

**Plan:**

- On splits 0 to 4, fine-tune every model from scratch on that split's training part. ConvNeXt-Small reused the v5 strict logits after a check that the splits matched exactly.
- Train the frozen models' heads on the training part only.
- Fit all temperatures and the threshold on a 15% calibration slice.
- Use the test part only for scoring.

## v8: `fracatlas-nested-uc-a` and `fracatlas-nested-uc-b`

**Starting point (from v7):**

- Fully strict 5-model ensemble: **92.88%**.
- That matched the cross-fitted all-features ensemble on the same splits (92.85%), so cross-fitting does not leak.
- With 5 splits, the gap over the paper (+0.59) was not significant (p = 0.12).

**Motivation:**

- v7 did not cover UC-Boruta: the strict ensemble used the fine-tuned networks' own outputs, not heads on selected features.
- Our best model's extra 0.4 points from UC-Boruta could still come from the selection having seen part of each test split. Only nested selection could settle that.

**Plan:**

- Re-run UC-Boruta (p95) inside the training part of each of splits 0 to 9, for all 5 feature sets: 50 selections.
- Evaluate the 5-model ensemble with nested features, not-nested features and all features on those 10 splits.
- Split the work over two CPU notebooks (splits 0 to 4 and 5 to 9), run side by side, about 6.5 h each.

## v9: the three fix runs (started 24 November 2026, still running)

**Starting point (from v8):**

- Nested, fully clean 5-model ensemble: **93.37% ± 0.74**, with all 10 splits above the paper (p = 0.0013).
- About 0.3 points of the 93.54% came from the selection overlap.
- UC-Boruta's gain over all features shrank to +0.17 and was not significant.

**Motivation:** a review of everything up to v8 found three open problems.

1. **No untouched test splits.** Every design choice (models, percentile, which ensemble to report) was made while looking at results on seeds 1000 to 1029. The headline may be slightly optimistic for that reason.
2. **UC-Boruta's final rule is lenient.** At P = 95 over 50 rounds, rejection is impossible. A useless feature with 3 or more hits is kept, which happens about 46% of the time. On fine-tuned Tiny, only 36 of the 213 kept features were accepted by the test itself.
3. **The replication's NeuroBoruta made new shadows every round.** The paper's Algorithm 2 makes them once. Our 85.59% replication may not match the paper's method in that respect.

**Plan:**

| Notebook | Machine | What it does | Problem it addresses |
|---|---|---|---|
| `fracatlas-fresh-a` | CPU | The final 5-model pipeline on 5 new splits (seeds 2000 to 2004), with UC-Boruta nested in each split | 1 and 2 |
| `fracatlas-fresh-b` | CPU | The same on seeds 2005 to 2009 | 1 and 2 |
| `fracatlas-nb-fixed-shadows` | GPU | The replication's NeuroBoruta with shadows made once, EfficientNetB0 first; other methods reused from replication v13 | 3 |

- **Four versions of the ensemble per fresh split:** all features, the old seed-42 selection, nested UC-Boruta with the current rule, and nested UC-Boruta with accepted features only. The run also records how many features each selection kept and how many the test accepted.
- **Why the fresh runs use CPU:** they use scikit-learn only. A GPU would not speed them up and would use up GPU quota.
- **Expected times:** about 6 to 7 h each for the fresh runs. The GPU run takes about 2.5 to 3 h per backbone, so it will probably need a second session, resumed from its own output.
- **How the notebooks were built:** `scripts\build_fix_runs.py`, which reuses the tested code from earlier runs. The fresh-split code passed a local smoke test before it was pushed.
