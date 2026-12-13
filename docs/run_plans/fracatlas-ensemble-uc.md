# v4: `fracatlas-ensemble-uc`: motivation and plan

The plan comes from the script the notebook runs (`scripts\ensemble_uc_kaggle.py`). It is the local ensemble script with the UC-Boruta selections added. The motivation is reconstructed from the report written at the time. Output: `results\our_model\step5_ensemble_3_models_ensemble_uc_v1\`.

## 1. Where we stood

- **From v3:** the fixed UC-Boruta (p95) was the best selector on all 3 feature sets. It kept 213 features for fine-tuned Tiny, 257 for DINOv2 and 324 for ConvNeXt-Base. Best single model: fine-tuned Tiny + UC-p95, 92.41%.
- **From the local ensemble step:** combining heads on all features improved ECE and Brier significantly, but F1 by only +0.20, which was not significant. Best: 92.37%.
- So we had two things that each helped a little, and neither had clearly beaten 92.29% on its own.

## 2. Motivation

- **Combine the two gains.** UC-Boruta made each single head better. Ensembling made the combination better calibrated.
- **Why selection might help the ensemble more than a single model:** with all features, each head carries a lot of shared noise, so their errors stay similar and averaging gains little. Removing noisy features first could make each head sharper and their errors less alike, which is when averaging helps most.
- **Cheap to test:** the selections and features already existed. About 20 minutes of CPU.

## 3. The rules

- The same 30 splits and the same classifier head as v2, v3 and the local step.
- The UC-p95 selections from v3, made on the seed-42 split, as for every selector so far. This overlap with the evaluation splits was a known limit, shared by all methods and by the paper. It was measured later in v8.
- The ensemble weights, temperature and threshold were fitted on the validation slice only.

## 4. The plan

For each split, fit a head on each feature set, both with all features and with its UC-p95 features. Then build and score these combinations:

| Group | Combinations |
|---|---|
| All features (repeats the local step) | ft + DINOv2, ft + ConvNeXt-B, ft + DINOv2 + ConvNeXt-B, all 4 |
| UC features | ft + DINOv2, ft + ConvNeXt-B, ft + DINOv2 + ConvNeXt-B, each as an equal average and a weighted average |
| Mixed | UC features for fine-tuned Tiny, all features for DINOv2 and ConvNeXt-B |
| Single heads | each feature set alone, with and without UC features, for reference |

Then:

- Wilcoxon tests, Bonferroni corrected, against fine-tuned Tiny alone (all features and UC features) and against the same ensemble on all features.
- A one-sample t-test of the 30 split scores against the paper's 92.29%, and a count of how many splits beat it.

## 5. How the run was organised

- Run on Kaggle CPU, not on the local PC. The UC selections from v3 were on Kaggle, uploaded as the dataset `fracatlas-uc-selected`, along with the features in `fracatlas-better-resume`.
- One short run of about 20 minutes, with no resume needed.

## 6. What counted as success

- A mean F1 clearly above 92.29%, with most splits above it and a significant one-sample test.
- A significant F1 gain over the best single model.
- ECE well below the paper's 0.0435.

## 7. What actually happened

- **Best: weighted average of UC features for ft + DINOv2 + ConvNeXt-B: 92.96% ± 0.59**, fractured-class F1 79.3%, AUROC 0.944, ECE 0.014, Brier 0.054.
- **The gains were significant this time:**
  - +0.81 F1 over fine-tuned Tiny with all features;
  - +0.55 over fine-tuned Tiny with UC features;
  - +0.60 over the same ensemble on all features.
- **Against the paper:** +0.67 F1 (t-test p < 0.000001), 25 of 30 splits above 92.29%, and ECE about 3 times lower on every split.
- **Lesson:** selection mattered more inside an ensemble than for a single model. Fine-tuned Tiny was still the strongest head, which pointed to stronger fine-tuning as the next step (v5).
