# Local step between v2 and v3: ensemble on all features: motivation and plan

This step ran on the local PC, not on Kaggle (`scripts\ensemble.py`). It sits between v2 and v3 because v4 builds on it. The plan comes from the script's docstring and settings. The motivation and success criteria are reconstructed from the reports, since they were not written down separately at the time. Output: `results\our_model\step3_ensemble_all_features\`.

## 1. Where we stood after v2

- Best single model: fine-tuned ConvNeXt-Tiny + RFE, **92.29%** F1, ECE 0.019. That is a tie with the paper.
- Using all features on fine-tuned Tiny gave 92.16%.
- Feature selection made almost no difference, and UC-Boruta was broken.
- There were three useful feature sets (fine-tuned Tiny, DINOv2, ConvNeXt-Base) plus the weaker RAD-DINO.

## 2. Motivation

- **A tie is not a win.** To pass the paper clearly, we needed a gain that selection was not giving.
- **The feature sets come from different models.** A fine-tuned CNN, a self-supervised transformer (DINOv2) and a frozen ImageNet CNN should make partly different mistakes. Averaging models whose errors differ usually improves the result, and it often improves calibration too.
- **It is cheap.** The features already existed, so this needed only the small classifier heads, about 20 minutes on a CPU. No Kaggle quota was needed.

## 3. The rules

- The same 30 splits and the same classifier head as v2.
- Nothing fitted on the test part: each head, the ensemble weights, the final temperature and the threshold all use the training part and its 20% validation slice.
- All features for every head, so this step measures ensembling on its own, without selection mixed in.

## 4. The plan

For each split:

1. Fit the usual head on each feature set and get its calibrated logits on the validation slice and the test part.
2. Combine the heads in several ways:

| Combination | Heads |
|---|---|
| Equal average | ft + DINOv2, ft + ConvNeXt-B, ft + DINOv2 + ConvNeXt-B, all 4 including RAD-DINO |
| Weighted average | ft + DINOv2 + ConvNeXt-B, with weights chosen on the validation slice from a grid in steps of 0.1 |
| One head on joined features | ft, DINOv2 and ConvNeXt-B features joined side by side, one head |

3. Re-fit the temperature and the F1 threshold on the validation slice for each combination.
4. Score on the test part.

Then compare each combination with fine-tuned Tiny alone using paired Wilcoxon tests, Bonferroni corrected for 6 comparisons.

## 5. What counted as success

- Higher F1 than fine-tuned Tiny alone (92.16%), ideally significant.
- Better calibration (ECE, Brier) than the single model.

## 6. What actually happened

- The weighted average of ft + DINOv2 + ConvNeXt-B was best: **92.37% ± 0.59**, ECE 0.014, Brier 0.059, AUROC 0.937.
- The weights usually gave about half to the fine-tuned model, for example 0.5 / 0.3 / 0.2.
- **F1 gain over Tiny alone: +0.20, not significant** (adjusted p = 0.16).
- **ECE and Brier improved significantly:** ECE −0.006 (adjusted p = 0.0002), Brier −0.007 (adjusted p < 0.001). AUROC rose from 0.923 to 0.937.
- Joining the features into one head (92.13%) was no better than Tiny alone. Adding RAD-DINO made things worse (91.86%).
- **Lesson:** ensembling improves calibration and ranking but barely moves F1 when every head uses all features. This set up the idea behind v4: select features before ensembling.
