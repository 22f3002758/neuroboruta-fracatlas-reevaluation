# v5: `fracatlas-ft-big`: motivation and plan

The plan comes from the notebook's header and settings cell (`scripts\build_ft_big.py`), written before the run. The motivation and success criteria are reconstructed from the reports. Output: `results\our_model\step6_bigger_finetune_ft_big_v1\`.

## 1. Where we stood after v4

- Best model: a weighted average of 3 heads on UC-Boruta features, **92.96%** F1, ECE 0.014. That is +0.67 over the paper, with 25 of 30 splits above it.
- In every comparison so far, the fine-tuned model was the strongest part:
  - fine-tuned Tiny beat the frozen models by about 3 points on its own;
  - the ensemble weights usually gave it about half the weight.
- v1 had used ConvNeXt-Tiny at 384 px, the smallest setup that fitted 5 folds and a strict check into one GPU session. It also used a plain training recipe.

## 2. Motivation

- **Fine-tuning was the biggest lever, and we had used the smallest version of it.** A larger model, a higher resolution and a stronger training recipe were the obvious ways to make the best head better.
- **Higher resolution for fractures:** fractures can be thin lines. At 512 px the model sees more detail than at 384 px.
- **Two new models also mean two new heads for the ensemble.** If they make different mistakes from Tiny-384, the ensemble gains too.
- **A strict check was needed again.** Any new fine-tuned model must be checked end to end, as Tiny was in v1, before its cross-fitted features can be trusted.
- **Timing:** the GPU quota had to reset before this run, since it needed about 5 GPU hours.

## 3. The rules

- **The same folds and image order** as the v1 Tiny run: `StratifiedKFold(5, shuffle=True, random_state=7)`, with images sorted by `image_id`. Each image's features come from a model that never saw it.
- **The strict check uses the same splits as before** (`random_state = 1000 + r`, 70/30). Inside the training part, 15% (`random_state = r`) is held back for temperature and threshold.
- **The last epoch is always used**, so no held-out data decides when to stop training.
- **Raw logits are saved**, so the metrics can be recomputed later without the GPU.

## 4. The plan

### The three jobs

| Job | Model | Size | Epochs | What | Planned time |
|---|---|---|---|---|---|
| `ft_convnext_s` | ConvNeXt-Small, ImageNet-22k | 384 | 15 | 5-fold cross-fitted features | about 2 h |
| `ft_convnext_t512` | ConvNeXt-Tiny, ImageNet-22k | 512 | 12 | 5-fold cross-fitted features | about 1.5 h |
| `strict_convnext_s` | ConvNeXt-Small | 384 | 15 | Fine-tuned from scratch inside evaluation splits 0 to 4 | about 1.75 h |

**Why ConvNeXt-Small and not something larger:** it is the next size up from Tiny with the same ImageNet-22k pretraining. A larger model would not fit the cross-fitting and the strict check into the GPU budget.

### The stronger training recipe

- AdamW with a one-cycle cosine schedule and mixed precision; learning rate 1e-4, batch 32.
- Class-weighted loss with label smoothing of 0.05.
- Stochastic depth of 0.2.
- Augmentation: random crop (scale 0.6 to 1), flip, ±15° rotation, brightness and contrast jitter.
- Flip test-time augmentation.

The aim of the recipe: less overfitting on a small dataset (about 4,000 images, 17.6% fractured).

## 5. How the run was organised

- Saved after every fold and every split. A session budget of 11 hours stops it from starting a fold that might not finish before Kaggle's 12-hour limit.
- A later session can resume by attaching this notebook's own output as input.
- Images are decoded and resized once per size and cached in memory, to save time across folds.

## 6. What counted as success

- The new models' cross-fitted features rank cases better than Tiny-384's (higher logit AUROC).
- The strict ConvNeXt-Small check beats strict Tiny on the same 5 splits (92.12%).

## 7. What actually happened

- The run used **4.3 GPU hours**.
- **Cross-fitted features:**
  - ConvNeXt-Small: logit AUROC **0.946**;
  - Tiny-512: logit AUROC **0.943**.
- **Strict ConvNeXt-Small: 92.45% ± 0.69** on splits 0 to 4, against 92.12% for strict Tiny on the same splits. That was the best strict single model.
- Both new feature sets were ready for UC-Boruta and the 5-model ensemble in v6.
