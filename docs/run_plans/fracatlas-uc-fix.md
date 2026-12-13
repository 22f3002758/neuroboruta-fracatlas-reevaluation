# v3: `fracatlas-uc-fix`: motivation and plan

The plan comes from the code (`scripts\uc_fix.py`, especially the `decide` function and its docstring) and the report written at the time. The full maths of the fix is in `2_reports\uc-boruta-maths.md`. Output: `results\our_model\step4_uc_boruta_fix_uc_fix_v1\`. The short local test logs from before the Kaggle run are in `step4_uc_boruta_fix_local_test_logs\`.

## 1. Where we stood

- **From v2:** UC-Boruta kept only 3 to 20 features and came last or nearly last on every feature set. On fine-tuned Tiny it kept 3 features and scored 86.45%, against 92.16% for all features.
- **From the local ensemble step:** the 3-head ensemble reached 92.37% and improved calibration significantly, but not F1.
- Best single model so far: fine-tuned Tiny + RFE, 92.29%.

## 2. Motivation

### Why we suspected a bug

Keeping 3 out of 768 features on the strongest feature set did not look like a property of the data. Boruta and RFE both kept hundreds of features and did much better. A calibration-aware selector should not be that far behind.

### The diagnosis

- In UC-Boruta, a "hit" means a feature's damage score beats the **95th percentile** of the shadow scores. A useless feature behaves like a shadow, so it hits only about **5%** of the time.
- The binomial test still used **50%** as the chance level, copied from classic Boruta. Classic Boruta compares with the maximum shadow, where 50% is right.
- So a useful but modest feature, hitting 20 to 40% of rounds, looked *worse than chance* and was rejected. Only the very strongest few survived.

### Why it was worth fixing rather than dropping

- If the fixed UC-Boruta worked, it would give a selector that measures damage on held-out data and cares about calibration. That is the method the paper describes, built correctly.
- A fair comparison of selectors was not possible while one of them was broken.

## 3. The rules

- Change only the test inside UC-Boruta. Everything else stays as in v2: the same seed-42 selection split, the same 30 evaluation splits, the same classifier head and the same metrics.
- That way v3's results can be put in the same table as v2's.

## 4. The plan

### The fix

- Chance level in the test: **p0 = 1 − P/100**, so 0.05 at P = 95.
- Final rule after the last round: keep the accepted features, plus tentative features whose hit rate is above p0.

### Three variants

| Variant | Percentile P | Chance level p0 |
|---|---|---|
| UC-p95 | 95 (the original setting, chosen before v2 on synthetic data) | 0.05 |
| UC-p80 | 80 | 0.20 |
| UC-p50 | 50 | 0.50 |

Testing all three shows whether the result depends on the percentile.

### Other settings (unchanged from v2)

50 rounds, 3 networks per round, α = 0.05, damage weights 0.6 Brier / 0.2 ECE / 0.2 F1, shadow noise constant C = 3.

### Feature sets and comparison

- The top 3 sets from v2: fine-tuned Tiny, DINOv2 and ConvNeXt-Base.
- Each variant scored on the 30 splits and compared with v2's methods using Wilcoxon tests, Bonferroni corrected for 5 comparisons within each feature set.

## 5. How the run was organised

- First tested locally on short runs (the local test logs).
- Then run on Kaggle CPU, using v2's outputs and the features from the `fracatlas-better-resume` and `fracatlas-v2-eval-runs` datasets, so the v2 numbers were not recomputed.

## 6. What counted as success

- The fixed UC-Boruta keeps a sensible number of features (hundreds, not single digits).
- It beats NeuroBoruta and at least matches all features on F1 or Brier.
- Ideally, the result holds for all three percentiles, so that it does not depend on picking the best one.

## 7. What actually happened

- The run took 3.4 h on Kaggle CPU.
- **UC-p95 became the best selector on all 3 feature sets:**

| Feature set | UC-p95 (features) | All features | RFE | Boruta | NeuroBoruta | Old UC |
|---|---|---|---|---|---|---|
| ft_convnext_t | **92.41** (213) | 92.16 | 92.29 | 91.97 | 91.11 | 86.45 (3) |
| dinov2_b | **89.40** (257) | 89.17 | 87.81 | 88.93 | 85.19 | 87.36 |
| convnext_b | 89.79 (324) | 89.23 | 89.00 | 89.09 | 87.66 | 84.73 |

- It significantly beat NeuroBoruta and Boruta on F1 and Brier on every feature set.
- Against all features on fine-tuned Tiny, the gain was +0.24 F1 (p = 0.057, not quite significant), with a significantly better Brier.
- All three percentiles beat NeuroBoruta and Boruta, so the conclusion does not rest on picking p95.
- **New best single model:** fine-tuned Tiny + UC-p95, **92.41%**, ECE 0.018, 213 features.
- **Found later (bug review, 24 November 2026):** only 36 of those 213 features were accepted by the test itself. The other 177 were kept by the final rule, which lets through about 46% of useless features. v9 tests a stricter version.
