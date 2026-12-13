# v8: `fracatlas-nested-uc-a` and `fracatlas-nested-uc-b`: motivation and plan

The two notebooks are built by `scripts\build_nested_uc.py` from the tested UC-Boruta code in `scripts\uc_fix.py` and the ensemble code in `scripts\ens5_tail.py`. The plan comes from that code. The motivation is reconstructed from the reports. Output: `results\our_model\check2_nested_uc_boruta\`, with the two halves in `splits_0_to_4` and `splits_5_to_9` and the combined results in `nested_runs_all10.csv`.

## 1. Where we stood after v7

- **Best model (v6):** 93.54% over 30 splits.
- **v7 showed that cross-fitting does not leak:** the fully strict ensemble (92.88%) matched the cross-fitted ensemble on all features (92.85%) on the same splits.
- **One shortcut was still untested:** every UC-Boruta selection had been made once, on the seed-42 split. That split's training part overlaps the test part of each evaluation split. Our best model scored about 0.4 points above the all-features ensemble on splits 0 to 4. Some of that gain could come from the selection having seen part of each test set.

## 2. Motivation

- **Nested selection is the only clean test of a selector.** If the selection is re-run inside each split's training part, it can never see that split's test images. Whatever gain is left is real.
- **It also answers a question about UC-Boruta itself:** does it still help once it cannot see the test part? If the gain over all features disappears, the selector adds little.
- **This was the last shortcut** between our headline and a fully clean number.

## 3. The rules

- Evaluation splits 0 to 9 (`random_state = 1000 + r`, 70/30).
- For each split, UC-Boruta (p95, fixed, the same settings as v3 and v6) runs on that split's **70% training part only**.
- The same classifier head and the same equal-average ensemble as v6.
- Weights, temperatures and thresholds fitted on the validation slice of the training part only.

## 4. The plan

### Part 1: 50 selections

UC-Boruta on all 5 feature sets for each of the 10 splits: 5 × 10 = 50 selections.

- Run 4 at a time, largest feature sets first, so the slowest jobs start early.
- Each selection saved as its own file (`sel_r{r}_{set}.json`) with a log.

### Part 2: evaluation on each split

Three versions of the 5-model equal average, on the same 10 splits:

| Version | Features | What it shows |
|---|---|---|
| Not nested | The seed-42 selections, as in v6 | Re-computes v6 on these splits, as a check |
| **Nested** | Selected inside this split's training part | The fully clean result |
| All features | No selection | Whether nested selection still beats doing nothing |

Then:

- paired Wilcoxon tests: nested against not nested, nested against all features;
- a one-sample t-test against 92.29% and a count of splits above it;
- a table of how many features each nested selection kept, to see if the selection is stable.

## 5. How the run was organised

- **Two CPU notebooks side by side:** part a does splits 0 to 4 and part b splits 5 to 9. One notebook alone would have taken more than a full session.
- **Expected time:** about 6.5 h each.
- **Budget of 10.5 h** per session. Selections not finished by then are left for a resumed session, which picks up saved selections from its own output.
- **Inputs:** all 5 feature sets and the v6 selections (`uc_p95_selected_all5.json`).

## 6. What counted as success

- The nested result stays above 92.29% on most splits, with a significant one-sample test.
- Learn how much of 93.54% came from the overlap.

## 7. What actually happened

- Both halves finished in about 6.5 h each.
- **The not-nested check matched v6** to within 0.04 points on average. The small differences come from the CPU thread count.
- **Results on splits 0 to 9:**

| 5-model equal average | F1 % | Fractured F1 % | AUROC | ECE | Brier |
|---|---|---|---|---|---|
| Not nested (seed-42 selection) | 93.65 ± 0.86 | 81.2 | 0.950 | 0.014 | 0.050 |
| **Nested (fully clean)** | **93.37 ± 0.74** | 80.5 | 0.945 | 0.015 | 0.053 |
| All features | 93.19 ± 0.78 | 79.8 | 0.943 | 0.014 | 0.053 |

- **About 0.3 points of 93.54% came from the overlap.** The fully clean estimate is **93.37%**. Nested against not nested: F1 −0.28 (p = 0.11), Brier worse by 0.003 (p = 0.002).
- **UC-Boruta's gain shrank:** nested against all features, +0.17 F1, better on 8 of 10 splits, but not significant (p = 0.11).
- **Against the paper: all 10 splits above 92.29%** (range 92.30 to 94.58%), t-test p = 0.0013.
- **The selection was stable:** for example, fine-tuned Tiny kept 196 to 242 features across the 10 splits, against 213 on the seed-42 split.
- **What this left open:** the bug review after v8 found three remaining issues. They led to v9.
