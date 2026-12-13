# v7: `fracatlas-strict-ens`: motivation and plan

The plan comes from the notebook header and code (`scripts\build_strict_ens.py`), written before the run. The motivation is reconstructed from the reports. Output: `results\our_model\check1_strict_ensemble_strict_ens_v1\`.

## 1. Where we stood after v6

- **Best model:** an equal average of 5 heads on UC-Boruta features, **93.54% ± 0.68**, with 29 of 30 splits above the paper's 92.29%.
- **Two shortcuts behind that number:**
  1. The three fine-tuned models' features were **cross-fitted**. They were made in folds that ignore the evaluation splits, so every image's features came from a model that never saw it, but the folds were not the evaluation splits.
  2. UC-Boruta selected features on the **seed-42 split**, which overlaps the test part of each evaluation split.
- **Strict checks existed only for single models:** Tiny-384 (92.12%) and ConvNeXt-Small (92.45%). The full ensemble had never been checked end to end.

## 2. Motivation

- **Before claiming a win over the paper, we had to rule out leakage in the ensemble itself.** Leakage was one of our explanations for the paper's own number, so our number had to pass the same test we would apply to theirs.
- **Strict means:** for each evaluation split, every model that learns from labels is trained only on that split's training part. Nothing about the test images can reach the model.
- **What this checks:** shortcut 1 (cross-fitting). Shortcut 2 (the selection overlap) is not covered, because the strict ensemble uses the fine-tuned networks' own outputs, not heads on selected features. That was left for v8.

## 3. The rules

- Evaluation splits 0 to 4 (`random_state = 1000 + r`, 70/30).
- Inside each training part: 85% `fit` for training and 15% `cal` for calibration (`random_state = r`).
- **Fine-tuned models** are trained from scratch on `fit` only.
- **Frozen models** (DINOv2, ConvNeXt-Base) get the usual head, trained on `fit` only.
- **Every temperature**, the ensemble temperature and the F1 threshold are fitted on `cal`.
- **The test part is used only for scoring.**

## 4. The plan

### The 5 models, per split

| Model | How it is made strict |
|---|---|
| ConvNeXt-Tiny-384 | Fine-tuned from scratch on `fit` with the v1 recipe, 12 epochs |
| ConvNeXt-Tiny-512 | Fine-tuned from scratch on `fit` with the v5 recipe, 12 epochs |
| ConvNeXt-Small | Reuses the logits of the v5 strict run, which used the same splits. The code checks that the `cal` and test indices match exactly and stops if they do not |
| DINOv2 | Frozen features, head trained on `fit` |
| ConvNeXt-Base | Frozen features, head trained on `fit` |

### Two versions of the ensemble

1. **Fully strict:** the frozen heads use all features.
2. **UC (not nested):** the frozen heads use the UC-Boruta features selected on the seed-42 split. This is labelled as not nested, because that selection overlaps the test part.

Also reported: the 3 fine-tuned models only, and each strict model alone.

### The comparison that answers the question

The strict ensemble on splits 0 to 4 is compared with the cross-fitted 5-model ensemble on **the same 5 splits**. If the two match, cross-fitting is not inflating the score.

## 5. How the run was organised

- Kaggle GPU, about 1.75 h, because two models are fine-tuned 5 times each.
- Saved per model and split, with resume from its own output.
- Inputs: the v5 strict state (`strict_convnext_s_state.npz`), the frozen features and the UC selections.

## 6. What counted as success

- The fully strict ensemble matches the cross-fitted ensemble on the same splits, within the noise.
- It stays above 92.29%.

## 7. What actually happened

- **Fully strict 5-model ensemble: 92.88% ± 0.68**, ECE 0.014.
- **Cross-fitted ensemble on all features, same 5 splits: 92.85%.** The two match, so there is **no leakage from cross-fitting**.
- **Our best model (cross-fitted, UC features) on the same splits: 93.27%.** Splits 0 to 4 are harder than average: 93.27% here against 93.54% over all 30.
- **The UC-Boruta part of the gain (about +0.4) was not covered** by this check, as planned. That had to be tested by nested selection (v8).
- **Against the paper:** +0.59, with 4 of 5 splits above 92.29%. With only 5 splits this was not significant (p = 0.12).
