# v9: the three fix runs (`fracatlas-nb-fixed-shadows`, `fracatlas-fresh-a`, `fracatlas-fresh-b`): motivation and plan

All three notebooks are built by `scripts\build_fix_runs.py`, which reuses tested code from earlier runs:

- the replication notebook builder (`scripts\build_nb.py`), for the GPU run;
- `scripts\uc_fix.py` and `scripts\ens5_tail.py`, for the two CPU runs.

They were pushed on 24 November 2026 and are **still running**, so section 7 lists what to look at, not results. The upload folders are `kaggle_push_nb_fixed_shadows`, `kaggle_push_fresh_a` and `kaggle_push_fresh_b`.

## 1. Where we stood after v8

- **Fully clean headline:** the 5-model ensemble with UC-Boruta nested inside each split, **93.37% ± 0.74** on 10 splits, all above the paper's 92.29% (p = 0.0013).
- About 0.3 points of the earlier 93.54% came from the selection overlap.
- UC-Boruta's gain over all features was +0.17 under nesting, and not significant.

## 2. Motivation: three open problems from the bug review

After v8 we went back over everything we had done. Three problems were still open.

### Problem 1: no untouched test splits

- Every design choice was made while looking at results on the same splits, seeds 1000 to 1029. That includes which models to fine-tune, the percentile, the ensemble type and which of the 14 ensembles to report.
- Even with nested selection, the headline may be slightly optimistic, because the pipeline itself was chosen on those splits.
- The fix is to run the final, frozen pipeline on splits nobody has looked at.

### Problem 2: UC-Boruta's final rule is lenient

- At P = 95 over 50 rounds, the binomial test **can never reject** a feature. Even zero hits is not unlikely enough.
- So everything not accepted ends up tentative, and the final rule keeps any feature with 3 or more hits. That rule keeps about **46%** of useless features.
- On fine-tuned Tiny, only **36 of the 213** kept features were accepted by the test. The rule kept the other 177.
- This could explain why UC-Boruta adds so little once nested.
- The fix to test: keep only the accepted features.

### Problem 3: the replication's NeuroBoruta made new shadows every round

- The paper's Algorithm 2 makes the shadow features **once** and reuses them in every round.
- Our replication (v13) made new shadows every round (`NB_REGEN_SHADOWS = True`).
- So our 85.59% replication of NeuroBoruta may differ from the paper's method in this respect. Before saying the paper could not be reproduced, this deviation had to be removed.

## 3. The rules

### Fresh-split runs (problems 1 and 2)

- **10 new splits:** 70/30, stratified, `random_state = 2000 + r` for r = 0 to 9. None of them had been used before.
- **The pipeline is frozen exactly as in v8:** the same 5 feature sets, UC-Boruta (p95) nested in each split's training part, the same head and the same equal-average ensemble. Nothing is tuned on these splits.
- **The features are the same cross-fitted ones.** Their folds do not depend on the evaluation splits, and v7 showed that cross-fitting does not leak.

### Fixed-shadows run (problem 3)

- **The same replication notebook as v13**, with one change: `NB_REGEN_SHADOWS = False`, so shadows are made once.
- **The old NeuroBoruta results are removed at the start** (from `selected.json`, `arch.json` and `eval_runs.csv`), so nothing from v13's NeuroBoruta carries over.
- **The other methods (Boruta, all features and so on) are reused from v13**, since they do not use NeuroBoruta's shadows.

## 4. The plan

### The three notebooks

| Notebook | Machine | Splits or backbones | What it addresses |
|---|---|---|---|
| `fracatlas-fresh-a` | CPU | Fresh splits, seeds 2000 to 2004 | Problems 1 and 2 |
| `fracatlas-fresh-b` | CPU | Fresh splits, seeds 2005 to 2009 | Problems 1 and 2 |
| `fracatlas-nb-fixed-shadows` | GPU | All 5 backbones, EfficientNetB0 first | Problem 3 |

### Four ensemble versions per fresh split

| Version | Features | What it shows |
|---|---|---|
| All features | No selection | The baseline |
| UC, not nested | The old seed-42 selection | How much the overlap still matters on new splits |
| Nested UC | Selected in this split, current final rule | The v8 headline method on untouched splits |
| **Nested UC, accepted only** | Only features the test accepted. Falls back to the nested selection if fewer than 2 are accepted | Whether a stricter rule helps (problem 2) |

Each split also records how many features each selection kept and how many the test accepted.

### Analysis planned for when the runs finish

- Fresh-split F1 and ECE against the paper's 92.29% and 0.0435, with one-sample tests.
- Paired comparisons of the four versions.
- Fixed-shadows NeuroBoruta against v13's NeuroBoruta, backbone by backbone, especially EfficientNetB0, the paper's best.

## 5. How the runs were organised

- **The fresh-split runs use CPU** because they use scikit-learn only. A GPU would not make them faster and would use up GPU quota. They take about 6 to 7 h each, based on v8.
- **The replication run needs a GPU** to extract the image features. It takes about 2.5 to 3 h per backbone with a 10-hour budget, so it will probably need a second session, resumed from its own output. That push will be confirmed with you first.
- **Backbone order:** EfficientNetB0 first, so that the paper's headline backbone finishes in the first session.
- **Testing before the push:** the fresh-split code passed a local smoke test (1 round, 1 split, no errors, including the fallback for fewer than 2 accepted features). The generated notebooks were checked against the earlier tested ones.

## 6. What counts as success

- **Problem 1:** the frozen pipeline stays above 92.29% on the fresh splits. If it drops, by how much shows how optimistic the earlier number was.
- **Problem 2:** the accepted-only version matches or beats the nested version with far fewer features. If it does worse, the lenient rule was doing useful work and should be described as it is.
- **Problem 3:** either NeuroBoruta with fixed shadows gets close to the paper's 92.29%, which would mean our replication missed something, or it stays near 85%, which would make the replication result stronger.

Any outcome is useful: each one either confirms a claim or tells us how to correct it.

## 7. What actually happened

All three finished on 25 November 2026.

- **Fresh-split outputs:** `results\our_model\check3_fresh_splits\`. The two halves are in `splits_0_to_4` and `splits_5_to_9`. The combined files are `fresh_runs_all10.csv` and `feature_counts_all10.csv`.
- **Replication output:** `results\replication\fixed_shadows\`.

### Fresh splits (problems 1 and 2)

Each fresh-split run took about 6.8 h.

| 5-model equal average, 10 fresh splits (seeds 2000 to 2009) | Features | F1 % | Fractured F1 % | AUROC | ECE | Brier | Splits above 92.29 |
|---|---|---|---|---|---|---|---|
| UC, not nested (old seed-42 selection) | 1226 | 93.54 ± 0.61 | 81.1 | 0.949 | 0.015 | 0.052 | 9 |
| **Nested UC (the headline method)** | about 1233 | **93.24 ± 0.40** | 80.2 | 0.943 | 0.015 | 0.055 | **10** |
| All features | 4096 | 93.25 ± 0.58 | 80.1 | 0.941 | 0.015 | 0.054 | 9 |
| Nested UC, accepted only | about 215 | 93.09 ± 0.49 | 79.7 | 0.935 | 0.016 | 0.056 | 10 |

**Problem 1 (no untouched splits): the result holds.**

- On splits never used before, the clean pipeline scores **93.24%**, against 93.37% on the old splits. The drop is 0.13 points, well inside the split-to-split spread.
- **All 10 fresh splits are above 92.29%** (one-sample t-test p = 0.00002, Wilcoxon p = 0.001).
- **ECE is below the paper's 0.0435 on all 10 splits.**
- So the earlier choices made on seeds 1000 to 1029 did not inflate the result noticeably.

**The selection overlap is confirmed.** The old seed-42 selection still scores 0.29 higher than nested selection on the fresh splits (better on 9 of 10, p = 0.049). Its Brier is also better (p = 0.002). The seed-42 training part overlaps these test parts too, so this is the same overlap effect v8 measured. Only the nested numbers are clean.

**UC-Boruta adds nothing at the ensemble level once nested.** Nested UC against all features: −0.01 F1 (p = 1.0), with no difference in Brier. On the old splits the gap was +0.17 (not significant). Inside the 5-model ensemble, the selection is not doing useful work.

**Problem 2 (lenient final rule): the strict version is not better.**

- Accepted only: 93.09%, which is 0.16 below nested UC (p = 0.11). Brier is significantly worse (p = 0.027).
- It keeps far fewer features (about 215 in total, against about 1233). The test accepted, on average:
  - 28 of 223 for fine-tuned Tiny;
  - 58 of 333 for ConvNeXt-Small;
  - 35 of 252 for DINOv2;
  - 71 of 322 for ConvNeXt-Base;
  - 0 to 6 for Tiny-512, where it often fell back to the nested selection because fewer than 2 were accepted.
- So the lenient rule is not harmful in practice. The extra features it lets through carry a little real signal. The method section should still describe the rule honestly.

### Fixed-shadows NeuroBoruta (problem 3)

- **What ran:** all 5 backbones. ViT reached only 7 of its 30 evaluation runs before the 10-hour budget ran out. The other 4 backbones completed all 30.
- **Fewer features kept:** with shadows made once, NeuroBoruta kept slightly fewer features: 86 to 100, against 91 to 120 in v13.

| NeuroBoruta F1 % (same 30 splits) | v13 (new shadows every round) | Fixed shadows (paper's Algorithm 2) | Difference | Paired Wilcoxon p | Paper |
|---|---|---|---|---|---|
| EfficientNetB0 | 84.77 | 84.59 | −0.17 | 0.63 | 92.29 |
| DenseNet121 | 84.66 | 84.02 | −0.64 | 0.10 | 92.13 |
| InceptionResNetV2 | 83.74 | 82.98 | −0.76 | 0.30 | 92.13 |
| BiT | 84.31 | 84.15 | −0.15 | 0.48 | 91.90 |
| ViT (7 runs only) | 83.43 | 83.04 | −0.39 | 0.58 | 84.44 |

- **The shadow deviation does not explain the gap.** Following the paper's Algorithm 2 exactly changed NeuroBoruta by less than 1 point on every backbone, never significantly. The paper's claims are 7 to 8 points higher.
- **The replication's conclusion stands:** about 85% at best, and NeuroBoruta is not significantly better than Boruta. The best replication number is still 85.59% (BiT, all features), because that row does not use NeuroBoruta.
- **ViT is incomplete:** 23 runs are left. Finishing it needs a second GPU session that resumes from this run's output. It is optional, because ViT is the paper's weakest backbone and none of the conclusions depend on it.
