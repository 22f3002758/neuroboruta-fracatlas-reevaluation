# v6: `fracatlas-ens5`: motivation and plan

The notebook is built by `scripts\build_ens5.py`. It joins the tested UC-Boruta code from `scripts\uc_fix.py` with the ensemble code in `scripts\ens5_tail.py`. The plan comes from that code and the notebook header. The motivation and success criteria are reconstructed from the reports. Outputs:

- the working run: `results\our_model\step7_final_ensemble_5_models_ens5_v2\`;
- the failed first try: `results\our_model\step7_ens5_v1_failed_first_try\`.

## 1. Where we stood after v5

- **Best model so far (v4):** a weighted average of 3 heads on UC features, **92.96%**.
- **Two new fine-tuned feature sets from v5:**
  - ConvNeXt-Small, logit AUROC 0.946;
  - ConvNeXt-Tiny at 512 px, logit AUROC 0.943.
  - Both were stronger than Tiny-384.
- **Strict ConvNeXt-Small:** 92.45%, the best strict single model.
- UC-Boruta had not yet been run on the two new feature sets.

## 2. Motivation

- **Stronger heads should give a stronger ensemble.** In v4 the fine-tuned head carried about half the weight. Now there were three fine-tuned heads, two of them better than the one we had.
- **Keep what worked in v4:** select features with UC-Boruta before ensembling, which had added about +0.6 F1 at the ensemble level.
- **Is weighting needed?** With 5 heads, a weighted average has more weights to fit on a small validation slice, which can overfit. An equal average has nothing to fit. Testing both settles which one to use.

## 3. The rules

- The same 30 splits and the same classifier head as v2 to v4.
- UC-Boruta (p95, fixed) on the new sets, run on the seed-42 split, as for the other sets. The overlap with the evaluation splits stays a known limit; v8 measured it.
- Weights, temperatures and thresholds fitted on the validation slice only.

## 4. The plan

### Part 1: UC-Boruta on the new sets

Run fixed UC-Boruta (p95) on `ft_convnext_s` and `ft_convnext_t512`. Reuse the v3 selections for the other three sets (file `uc_p95_selected.json`).

### Part 2: ensembles over 5 feature sets

The 5 sets: fine-tuned ConvNeXt-Small, fine-tuned Tiny-512, fine-tuned Tiny-384, DINOv2 and ConvNeXt-Base.

14 ensembles were compared, including:

- equal and weighted averages of all 5, on UC features and on all features;
- the 3 fine-tuned models only;
- the v4 best, re-run, as a check;
- single heads for the new models, with and without UC features.

### Part 3: tests

- Wilcoxon tests against the previous best (v4), the same 5 models on all features, and ConvNeXt-Small alone.
- A one-sample t-test against 92.29%, and a count of splits above it.

## 5. How the run was organised

- Kaggle CPU only, since nothing needs a GPU.
- Inputs: the v5 output dataset `fracatlas-ft-big-features`, the older features from `fracatlas-better-resume`, and the v3 selections from `fracatlas-uc-selected`.

**The first try failed** after 16 seconds. It could not find the attached file `uc_p95_selected.json` (`IndexError: list index out of range` when looking it up), because that dataset was not attached as an input. The second version, with the input attached, is the real run.

## 6. What counted as success

- Beat v4's 92.96% significantly.
- Beat the paper on nearly every split.
- Keep ECE at about 0.014.

## 7. What actually happened

- The run took 1.3 h on Kaggle CPU.
- UC-Boruta kept **346 of 768** features for ConvNeXt-Small and **86 of 768** for Tiny-512.
- **Best: an equal average of all 5 on UC features, 93.54% ± 0.68**, fractured-class F1 81.0%, AUROC 0.950, ECE 0.014, Brier 0.051.
- **Significant gains:**
  - +0.56 over v4's best;
  - +0.45 over the same 5 models on all features;
  - +1.11 over ConvNeXt-Small alone.
- **Against the paper:** +1.25 F1, 29 of 30 splits above 92.29%, t-test p = 7 × 10⁻¹¹.
- **The equal average won**, so the headline does not depend on fitted weights.
- **Best of 14:** the top 5 ensembles were all between 93.3 and 93.5%, so the choice did not drive the conclusion.
- **Open question this left:** 93.54% rested on cross-fitted features and a selection that overlaps the test splits. That led to v7 and v8.
