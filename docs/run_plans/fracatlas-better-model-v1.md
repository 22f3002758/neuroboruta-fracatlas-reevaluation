# Our model, run v1: motivation and plan

This file records why we started building our own model and what the first Kaggle run (`fracatlas-better-model`, version 1, GPU) was meant to do. It is reconstructed from the plan written at the top of that notebook before it ran (`scripts\build_better.py`, the first markdown cell and the CONFIG cell) and from the replication report. The outcome is summarised briefly at the end, for contrast with the plan.

## 1. Where we stood before v1

- Our replication of NeuroBoruta reached **85.59%** weighted F1 at best (BiT, all features). The paper claims **92.29%** (NeuroBoruta + EfficientNetB0).
- NeuroBoruta was never significantly better than plain Boruta in our replication.
- So we could not reproduce the paper's number, and we did not know whether 92% was reachable on FracAtlas at all under a clean test.

## 2. Motivation

### What we thought was holding the replication back

The replication showed that the choice of feature selector moved F1 by only a point or two, while every backbone sat in the 80 to 86% range. That pointed to the **features** as the limit, not the selector:

1. The paper's backbones (EfficientNetB0, DenseNet121, InceptionResNetV2, BiT, ViT) are older ImageNet models. None of them saw an X-ray during training.
2. In the paper's setup the backbone is frozen, followed by a Dense(256) layer. The paper does not say that layer was trained, so in the replication it stayed random, which throws away information.
3. A selector can only remove features. If the features do not separate fractured from not fractured well, no selector can fix that.

### What we wanted to find out

- **Can a clean pipeline reach or pass 92.29%?** If yes, the paper's number is plausible on this data even though its method did not get there for us.
- **Do better features matter more than feature selection?** We expected yes.
- **Does a calibration-aware selector help?** This is where UC-Boruta came in: NeuroBoruta's idea (use calibration damage to judge features) with a held-out measurement and a statistical test.

### Why we cared about leakage from the start

The replication report lists data leakage as one possible explanation for the paper's 92%. If our own model reached 92%, the first question would be "is it leaking?". So the rules were fixed before any results were seen, and a strict check was built into the very first run.

## 3. The rules, fixed before the run

- The same 30 evaluation splits as the replication: 70/30, stratified, `random_state = 1000 + r`. This makes our numbers directly comparable with the replication and with the paper's protocol.
- Feature selection uses only the 70% training part of the `random_state = 42` split, exactly as in the replication.
- Inside every evaluation split, everything that learns (classifier, temperature, decision threshold) uses only that split's training part. The test part is used once, for scoring.
- Frozen encoders use no labels, so their features cannot leak.
- The fine-tuned model does use labels, so it gets two protections:
  - **5-fold cross-fitting:** each image's features come from a model trained on the other four folds, so no image is scored by a model that saw it.
  - **A strict check:** on 5 of the evaluation splits, the model is fine-tuned from scratch on that split's training part only. If the strict scores match the cross-fitted scores, cross-fitting is not inflating anything.

## 4. The plan for the backbones

| Name | What it is | Image size | Why we included it |
|---|---|---|---|
| `dinov2_b` | DINOv2 ViT-Base, frozen | 448 | A strong modern self-supervised model whose general features often transfer well to new image types |
| `convnext_b` | ConvNeXt-Base (ImageNet-22k), frozen | 384 | A strong modern CNN, to test whether simply using a newer, larger ImageNet model closes the gap |
| `raddino` | RAD-DINO (Microsoft), frozen | 518 | Trained on X-rays. We expected it to help because it is closest to the target domain |
| `ft_convnext_t` | ConvNeXt-Tiny (ImageNet-22k), **fine-tuned on FracAtlas** | 384 | Tests the idea that teaching the backbone what a fracture looks like matters most |

All frozen encoders also averaged each image's features with those of its mirror image (flip test-time augmentation), a cheap way to make the features a little more stable.

**Why ConvNeXt-Tiny for fine-tuning, and not something bigger:**

- Five folds have to be fine-tuned inside one Kaggle GPU session (a T4), on top of the frozen feature extraction and the strict check. At 384 px, 12 epochs took about 10 minutes per fold for Tiny. A larger model would not have fitted with the strict check in the same session.
- It has the same ImageNet-22k pretraining as ConvNeXt-Base, so the frozen Base and fine-tuned Tiny results can be compared: any gap between them comes from fine-tuning, not from a better starting point.
- Fine-tuning settings: 12 epochs, learning rate 1e-4, batch 32.

Bigger models (ConvNeXt-Small, Tiny at 512 px) came later, in step 6, once Tiny had shown that fine-tuning was where the gain was.

## 5. The plan for selection and evaluation

These stages were planned in v1 but run in v2 (CPU), because they need no GPU.

### Selection methods compared

| Method | Why it was in the comparison |
|---|---|
| UC-Boruta | Our calibration-aware selector |
| NeuroBoruta | The paper's method, re-implemented as in the replication |
| Boruta | The classic baseline that NeuroBoruta extends |
| RFE | A standard non-Boruta selector |
| All features | The "no selection" baseline. If nothing beats it, selection is not adding value |

Selection was run on the top 3 feature sets only, chosen by a quick AUROC screen, to keep the CPU run within its time budget.

### Same classifier for every method

Every selection fed the same final classifier, so differences come from the selection alone:

- an average of 3 small neural networks (256 hidden units) and 1 logistic regression;
- temperature scaling for calibration and an F1-tuned decision threshold, both fitted on a 20% validation part cut from the training data.

### Metrics and tests

- Weighted F1 (as in the paper), ECE with 10 bins, overconfidence error, Brier score and AUROC.
- Paired Wilcoxon tests across the 30 splits, with Bonferroni correction.

## 6. How the run was organised

| Stage | What | Hardware | Planned time |
|---|---|---|---|
| A | Frozen encoders to features (DINOv2, ConvNeXt-Base, RAD-DINO) | GPU | about 15 min |
| B | Fine-tuned ConvNeXt-Tiny, 5-fold cross-fitted features, plus the strict check on 5 splits | GPU | about 60 min |
| C | Feature selection with the 5 methods | CPU | |
| D | 30-split evaluation with the shared classifier | CPU | |
| E | Comparison with the paper and the replication, Wilcoxon tests | CPU | |

- **v1 (this run)** had a GPU attached, so it ran stages A and B and then stopped. That kept GPU hours from being spent on CPU work.
- **v2** was the same notebook run without a GPU, with v1's output attached, for stages C to E.
- Every step saved its results, so a run that hit the 9.5-hour budget could resume where it stopped.
- A local smoke test with fake features (`BETTER_SMOKE=1`) checked the code paths before anything was pushed.

## 7. What counted as success

- **Main goal:** a mean F1 over the 30 splits at or above 92.29%, with the strict check agreeing with the cross-fitted result.
- **Secondary goal:** better calibration than the paper's ECE of 0.0435.
- **For UC-Boruta:** beating All features and NeuroBoruta on F1 or Brier.

## 8. What actually happened (for contrast with the plan)

- v1 finished in 1 h 38 min on a T4. Each fine-tuning fold took about 10 minutes, as planned.
- **Fine-tuning was the big win.** The AUROC screen ranked `ft_convnext_t` first (0.935), ahead of DINOv2 (0.899) and ConvNeXt-Base (0.894).
- **RAD-DINO was the weakest** (0.846) and was dropped. Its chest X-ray training did not transfer to bone fractures, the opposite of what we expected.
- **The strict check passed:** 92.12% on 5 splits, in line with the 92.16% from 30 cross-fitted splits using all features.
- In v2, fine-tuned ConvNeXt-Tiny + RFE tied the paper at 92.29% F1, with less than half its ECE (0.019).
- **UC-Boruta failed in its first version.** It kept only 3 features and scored 86.45%. The cause was the wrong chance level in its binomial test (see `uc-boruta-maths.md`, section 4). The fixed version (step 4) kept 213 features and scored 92.41%.
- The main finding, that fine-tuning the backbone matters much more than selection, held throughout the later steps.
