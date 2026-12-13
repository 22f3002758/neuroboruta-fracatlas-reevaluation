# Building a Better Model than NeuroBoruta on FracAtlas

*Report date: 20 November 2026*

---

## 1. Summary

> **Fully clean estimate (23 November 2026, section 5.10):** with UC-Boruta re-run inside each split (nested), the 5-model ensemble scores **93.37%** on 10 splits, and all 10 beat 92.29%. About 0.3 points of the 93.54% below came from the selection overlap.
>
> **Latest headline (21 November 2026, section 5.8):** our best model reaches **93.54% F1 (± 0.68), ECE 0.014, AUROC 0.950 and fractured-class F1 81.0%** over 30 splits.
>
> - **Our model:** an equal average of 5 heads (fine-tuned ConvNeXt-Small, Tiny-512 and Tiny, plus DINOv2 and ConvNeXt-Base), each using UC-Boruta-selected features.
> - **Against the paper's claimed 92.29%:** +1.25 points, with 29 of 30 splits above it.
> - **Against the paper's method as we reproduced it (85.59%):** +7.95 points.
>
> **Earlier headline (20 November 2026):** our best model reaches **92.96% F1 (± 0.59) with ECE 0.014 and AUROC 0.944** over 30 splits.
>
> - **Our model:** a weighted ensemble of three heads, all using features selected by our fixed **UC-Boruta**: fine-tuned ConvNeXt-Tiny, DINOv2 and ConvNeXt-Base.
> - **Against the paper's claimed best** (92.29%, ECE 0.0435): 0.67 F1 points higher and about 3× better calibrated. 25 of 30 splits beat the paper's number.
> - **Against the paper's method as we reproduced it** (85.59%): 7.4 points higher.
> - **Details:** section 5.7.
>
> The bullets below were written earlier and are kept for the record.

- **Goal:** beat the best result claimed in the NeuroBoruta paper (Gharoun et al., IEEE TETCI 2025) on the FracAtlas fracture X-ray dataset. The paper claims an F1 of **92.29%** with an ECE of **0.0435**.
- **Our best model** is ConvNeXt-Tiny, fine-tuned on FracAtlas, followed by RFE feature selection. It scored **92.29% F1 (± 0.51) with an ECE of 0.019**, averaged over 30 random splits.
- **On F1** this ties the paper's claimed number. It does not beat it.
- **On calibration** it is clearly better: the ECE is less than half of the paper's.
- **Against what the paper's method really achieved** in our replication (85.59%), our model is **6.7 points better**.
- **UC-Boruta fix (section 5.6):**
  - **The bug:** the binomial test used the wrong chance level.
  - **After fixing it:** UC-Boruta became the best selector on all 3 feature sets, and significantly beats NeuroBoruta and Boruta on F1 and Brier.
  - **Best single model:** fine-tuned ConvNeXt-Tiny + fixed UC-Boruta, at **92.41% F1, ECE 0.018 and AUROC 0.929**, using 213 features.
- **Ensemble update (section 5.5):** a weighted average of three heads (fine-tuned ConvNeXt-Tiny, DINOv2 and ConvNeXt-Base) reaches **92.37% F1, ECE 0.014 and AUROC 0.937**. The gain in F1 is not significant, but the gains in calibration and Brier score are.
- **Our new feature selection method, UC-Boruta, did not work.** It kept too few features and came last or near last everywhere.
- **Main finding:** the gain comes from **fine-tuning the backbone, not from feature selection.** Using all features does almost as well as the best selector.

---

## 2. Background

The replication report (`replication-report.md`) explains the earlier work. In short:

- We rebuilt the paper's experiment for all 5 backbones (BiT, ViT, DenseNet121, EfficientNetB0 and InceptionResNetV2).
- Our best F1 was **85.59%**, from BiT using all features. The paper claims up to **92.29%**.
- NeuroBoruta was never significantly better than plain Boruta.

So the paper's headline number could not be reproduced. We then set out to build a model that genuinely reaches or passes it, under a clean and fair test.

---

## 3. What we built

### 3.1 Better feature extractors (backbones)

The paper uses older ImageNet backbones that were never trained on X-rays. We tried four newer ones:

| Name | What it is | Image size |
|---|---|---|
| `dinov2_b` | DINOv2 ViT-Base: a strong self-supervised model, kept frozen | 448 |
| `convnext_b` | ConvNeXt-Base, ImageNet-22k: a strong CNN, kept frozen | 384 |
| `raddino` | RAD-DINO: Microsoft's chest X-ray model, kept frozen | 518 |
| `ft_convnext_t` | ConvNeXt-Tiny, **fine-tuned on FracAtlas** | 384 |

- The frozen models also average each image with its mirror copy (flip test-time augmentation).
- **Avoiding cheating with the fine-tuned model:** a fine-tuned model must never see the images it later scores. We used 5-fold cross-fitting. The data is split into 5 parts, and each part's features come from a model trained on the other 4.

### 3.2 UC-Boruta (our new selection method)

UC-Boruta is a Boruta-style method that we designed to also care about calibration:

- It scores each feature by how much **damage** removing it does on held-out data. The damage combines Brier score (weight 0.6), ECE (0.2) and F1 (0.2).
- It uses an ensemble of 3 small neural networks.
- A feature counts as a "hit" when its damage beats the 95th percentile of the shadow (random) features.
- It uses the same statistical test as BorutaPy, with Bonferroni correction.

### 3.3 Same final classifier for every method

To keep the comparison fair, every selection method feeds the same final classifier:

- An average of 3 small neural networks and 1 logistic regression.
- Temperature scaling for calibration, and a decision threshold tuned for F1.
- All of this is fitted on a validation part cut from the training data. The test part is never used.

### 3.4 How we tested

- **30 random 70/30 splits**, the same splits for every method, compared with paired tests. This is the same protocol as the paper.
- Wilcoxon signed-rank tests with Bonferroni correction.
- **Metrics:**
  - F1: weighted, as in the paper.
  - ECE: calibration error.
  - OE: overconfidence error.
  - Brier score.
  - AUROC: how well the model ranks fractured above not fractured.

---

## 4. How it was run

| Run | Hardware | Time | What it did |
|---|---|---|---|
| v1 | Kaggle GPU (T4) | 1 h 38 min | Extracted all 4 feature sets, fine-tuned ConvNeXt-Tiny (5 folds) and ran the strict check |
| v2 | Kaggle CPU | 7 h 28 min | Screened the feature sets, ran all 5 selection methods on the top 3, ran 30 evaluation splits and the tests |

We first screened all four feature sets with a quick AUROC check:

| Feature set | Features | Screen AUROC |
|---|---|---|
| ft_convnext_t | 768 | **0.935** |
| dinov2_b | 768 | 0.899 |
| convnext_b | 1024 | 0.894 |
| raddino | 768 | 0.846 (dropped) |

**Surprise:** the X-ray model, RAD-DINO, was the weakest. It was trained on chest X-rays, which look very different from bone fracture X-rays.

---

## 5. Results

### 5.1 Full results (mean of 30 splits)

| Feature set | Method | Features kept | F1 % | ECE | Brier | AUROC |
|---|---|---|---|---|---|---|
| **ft_convnext_t** | **RFE** | 504 | **92.29 ± 0.51** | 0.019 | 0.066 | 0.923 |
| ft_convnext_t | All features | 768 | 92.16 ± 0.55 | 0.020 | 0.066 | 0.923 |
| ft_convnext_t | Boruta | 257 | 91.97 ± 0.65 | 0.019 | 0.068 | 0.923 |
| ft_convnext_t | NeuroBoruta | 28 | 91.11 ± 0.85 | 0.018 | 0.076 | 0.907 |
| ft_convnext_t | UC-Boruta | 3 | 86.45 ± 0.73 | 0.036 | 0.149 | 0.826 |
| convnext_b | All features | 1024 | 89.23 | 0.020 | 0.081 | 0.899 |
| convnext_b | Boruta | 267 | 89.09 | 0.019 | 0.084 | 0.896 |
| convnext_b | RFE | 104 | 89.00 | 0.020 | 0.087 | 0.894 |
| convnext_b | NeuroBoruta | 41 | 87.66 | 0.019 | 0.097 | 0.884 |
| convnext_b | UC-Boruta | 11 | 84.73 | 0.033 | 0.138 | 0.843 |
| dinov2_b | All features | 768 | 89.17 | 0.019 | 0.082 | 0.901 |
| dinov2_b | Boruta | 281 | 88.93 | 0.020 | 0.085 | 0.898 |
| dinov2_b | RFE | 40 | 87.81 | 0.018 | 0.096 | 0.884 |
| dinov2_b | UC-Boruta | 20 | 87.36 | 0.020 | 0.108 | 0.879 |
| dinov2_b | NeuroBoruta | 19 | 85.19 | 0.023 | 0.125 | 0.843 |

### 5.2 Head-to-head with the paper

| | F1 % | ECE |
|---|---|---|
| **Ours: fine-tuned ConvNeXt-Tiny + RFE** | **92.29** | **0.019** |
| Paper's claimed best: NeuroBoruta + EfficientNetB0 | 92.29 | 0.044 |
| Paper's method, as we reproduced it | 85.59 | 0.038 |

### 5.3 Strict check (no shortcuts)

Cross-fitting is clean, but we wanted extra proof. On 5 of the splits, we fine-tuned the model from scratch using only that split's training part, then scored its test part:

| Split | F1 % | ECE |
|---|---|---|
| 0 | 91.94 | 0.011 |
| 1 | 93.14 | 0.023 |
| 2 | 92.77 | 0.008 |
| 3 | 92.20 | 0.016 |
| 4 | 90.53 | 0.017 |
| **Mean** | **92.12 ± 1.00** | **0.015** |

This agrees with the 30-split result (92.16% using all features), so the score is **not** inflated by information leaking between training and test.

### 5.4 UC-Boruta statistical tests

We compared UC-Boruta with each other method using Wilcoxon tests with Bonferroni correction:

- **Fine-tuned ConvNeXt-Tiny and ConvNeXt-Base:** UC-Boruta was significantly **worse** than every other method on F1, ECE and Brier.
- **DINOv2:**
  - It was significantly **better than NeuroBoruta** on F1 (+2.2 points) and Brier.
  - It was significantly worse than Boruta and All features.
  - It was not significantly different from RFE.

### 5.5 Ensemble (added 20 November 2026)

We combined the classifier heads of several feature sets, all using all features, by averaging their calibrated logits. The setup:

- The same 30 splits and the same head as above.
- The ensemble weights, final temperature and threshold were all fitted on the training part's validation slice. The test part was never used for fitting.
- It ran on the local CPU in 20 minutes, using no Kaggle quota.
- Script: `scripts/ensemble.py`. Output: `results\our_model\step3_ensemble_all_features/`.

| Method | F1 % | AUROC | ECE | Brier |
|---|---|---|---|---|
| **Weighted average: ft + DINOv2 + ConvNeXt-B** | **92.37 ± 0.59** | **0.937** | **0.014** | **0.059** |
| Average: ft + ConvNeXt-B | 92.30 | 0.934 | 0.016 | 0.060 |
| Average: ft + DINOv2 | 92.21 | 0.936 | 0.016 | 0.060 |
| ft_convnext_t alone (re-run, same as 5.1) | 92.16 | 0.923 | 0.020 | 0.066 |
| One head on concatenated ft + DINOv2 + ConvNeXt-B | 92.13 | 0.928 | 0.018 | 0.063 |
| Average: ft + DINOv2 + ConvNeXt-B | 92.06 | 0.937 | 0.015 | 0.060 |
| Average: all 4, including RAD-DINO | 91.86 | 0.935 | 0.015 | 0.061 |

**Weights:** the validation slice usually gave about half the weight to the fine-tuned model. The most common choices were 0.5 / 0.3 / 0.2 and 0.5 / 0.2 / 0.3 (ft / DINOv2 / ConvNeXt-B).

**Tests against the fine-tuned model alone** (Wilcoxon, Bonferroni ×6):
- **F1:** +0.20 points for the weighted ensemble. This is **not significant** (adjusted p = 0.16).
- **ECE:** −0.006, which is **significant** (adjusted p = 0.0002).
- **Brier:** −0.007, which is **significant** (adjusted p < 0.001).

So the ensemble makes the model better calibrated and better at ranking cases (AUROC 0.923 → 0.937), but it barely moves F1.

**Against the paper:**

| | F1 % | ECE |
|---|---|---|
| **Ours: weighted ensemble** | **92.37** | **0.014** |
| Paper's claimed best | 92.29 | 0.044 |
| Paper's method, as we reproduced it | 85.59 | 0.038 |

Our F1 is now 0.08 points above the paper's claim. That is far smaller than the spread between splits (± 0.59), so honestly it is still **a tie on F1**. Our ECE, however, is about **3× lower**.

### 5.6 UC-Boruta fixed (added 20 November 2026)

**The flaw in the first version:**
- A round counted as a "hit" only when a feature beat the **95th percentile** of the shadow features, so a useless feature hits about **5%** of the time.
- But the binomial test assumed chance was **50%**, as in standard Boruta.
- So useful-but-modest features, hitting 20–40% of the time, were judged worse than random and rejected. Only 3–20 features survived.

**The fix:**
- The test's chance level is now p0 = 1 − percentile/100.
- At the end, accepted features are kept, plus any undecided features whose hit rate is above p0.
- Everything else is unchanged: the same selection split (seed 42), the same 30 evaluation splits and the same classifier head.
- We tried 3 percentiles: 95, which is the original setting, plus 80 and 50.
- It ran on Kaggle CPU in 3.4 hours (notebook `fracatlas-uc-fix`). Output: `results/our_model/step4_uc_boruta_fix_uc_fix_v1/uc_fix_results/`.

**Results** (mean of 30 splits, F1 %):

| Feature set | UC-p95 (fixed) | UC-p80 | UC-p50 | All features | RFE | Boruta | NeuroBoruta | UC-old |
|---|---|---|---|---|---|---|---|---|
| ft_convnext_t | **92.41** (213) | 92.26 (389) | 92.28 (431) | 92.16 (768) | 92.29 (504) | 91.97 (257) | 91.11 (28) | 86.45 (3) |
| dinov2_b | **89.40** (257) | 89.39 (451) | 89.28 (566) | 89.17 (768) | 87.81 (40) | 88.93 (281) | 85.19 (19) | 87.36 (20) |
| convnext_b | 89.79 (324) | **89.93** (511) | 89.55 (697) | 89.23 (1024) | 89.00 (104) | 89.09 (267) | 87.66 (41) | 84.73 (11) |

*(numbers in brackets = features kept)*

**Best single model: fine-tuned ConvNeXt-Tiny + fixed UC-Boruta (p95):** F1 **92.41% ± 0.56**, AUROC 0.929, ECE 0.018, Brier 0.0625, using 213 of 768 features.

**Tests for UC-p95** (Wilcoxon, Bonferroni ×5 within each feature set):

| Compared with | ft_convnext_t | dinov2_b | convnext_b |
|---|---|---|---|
| NeuroBoruta | **F1 +1.30**, Brier better (both significant) | **F1 +4.21**, Brier better | **F1 +2.14**, Brier better |
| Boruta | **F1 +0.43**, Brier better | **F1 +0.47**, Brier better | **F1 +0.70**, Brier better |
| RFE | F1 +0.12 (not significant), **Brier better** | **F1 +1.59**, Brier better | **F1 +0.79**, Brier better |
| All features | F1 +0.24 (p = 0.057), **Brier better** | F1 +0.24 (not significant), Brier same | **F1 +0.56**, Brier better |
| UC-old | **F1 +5.95**, ECE and Brier better | **F1 +2.04**, Brier better | **F1 +5.07**, ECE and Brier better |

ECE differences between the selection methods were not significant, except against UC-old.

**What this shows:**
- After the fix, UC-Boruta is the **best feature selector on all 3 feature sets**.
- It significantly beats NeuroBoruta and Boruta on F1 and Brier everywhere.
- It always beats or matches RFE and using all features, with half to two-thirds fewer features.
- The paper's NeuroBoruta is the worst of the working selectors on every feature set.

**Honesty note:**
- We tried 3 percentiles and report the best. But p95 was the setting chosen *before* this run (on synthetic data), and all three variants beat NeuroBoruta and Boruta. So the conclusion doesn't rest on picking the best one.
- UC-Boruta's selection still uses the 70% part of the seed-42 split, which overlaps the evaluation splits. This is the same protocol as the paper and the replication, and every method shares it.

### 5.7 Ensemble with fixed UC-Boruta features: our best model (added 20 November 2026)

**The setup:**
- This is the ensemble from section 5.5, but each head uses only the features that the fixed UC-Boruta (p95) selected: 213 from fine-tuned ConvNeXt-Tiny, 257 from DINOv2 and 324 from ConvNeXt-Base.
- Same 30 splits and same head. The weights, temperature and threshold were fitted on the training part's validation slice only.
- It ran on Kaggle CPU in 20 minutes (notebook `fracatlas-ensemble-uc`). Output: `results/our_model/step5_ensemble_3_models_ensemble_uc_v1/ensemble_uc/`.

| Method | F1 % | F1 fractured % | AUROC | ECE | Brier |
|---|---|---|---|---|---|
| **Weighted avg, UC features: ft + DINOv2 + ConvNeXt-B** | **92.96 ± 0.59** | **79.3** | **0.944** | 0.014 | **0.054** |
| Avg, UC features: ft + ConvNeXt-B | 92.94 | 79.1 | 0.942 | 0.014 | 0.056 |
| Weighted avg: UC ft + full DINOv2 + full ConvNeXt-B | 92.86 | 78.9 | 0.942 | 0.015 | 0.056 |
| Avg, UC features: ft + DINOv2 + ConvNeXt-B | 92.80 | 79.0 | 0.944 | 0.013 | 0.056 |
| Single head: UC ft (section 5.6) | 92.41 | 77.5 | 0.929 | 0.018 | 0.063 |
| Weighted avg, all features (section 5.5) | 92.36 | 77.6 | 0.937 | 0.014 | 0.059 |
| Single head: ft, all features | 92.15 | 76.6 | 0.923 | 0.020 | 0.066 |

**Tests** (Wilcoxon, Bonferroni-corrected) for the weighted UC ensemble:

| Compared with | F1 gain | Significant? |
|---|---|---|
| Fine-tuned ConvNeXt-Tiny, all features | **+0.81** | Yes (adj. p < 0.0001); ECE and Brier also significantly better |
| Fine-tuned ConvNeXt-Tiny, UC features | **+0.55** | Yes (adj. p = 0.0001); Brier also significantly better |
| The same ensemble on all features | **+0.60** | Yes (p < 0.0001) |

**Against the paper's claimed best (92.29% F1, ECE 0.0435):**
- Mean F1 is **92.96%**, which is **+0.67 points** higher. A one-sample t-test of the 30 split scores against 92.29 gives t = 6.2, p < 0.000001.
- **25 of the 30 splits** score above 92.29% (range 91.83–94.15%).
- ECE is **0.014**, about **3× lower**. All 30 splits have a lower ECE than the paper's.

**Why it works:**
- Ensembling the heads improves ranking and calibration, as section 5.5 showed.
- On its own, an ensemble barely moved F1.
- Removing noisy features with UC-Boruta *before* ensembling makes each head sharper and less correlated, so the average gains about +0.6 F1 more.

### 5.8 Stronger fine-tuning + 5-model UC ensemble: new best (added 21 November 2026)

**New GPU run** (`fracatlas-ft-big`, 4.3 GPU hours):

| Model | Size | Epochs | Result |
|---|---|---|---|
| ConvNeXt-Small | 384 | 15 | Cross-fitted features; logit AUROC 0.946 |
| ConvNeXt-Tiny | 512 | 12 | Cross-fitted features; logit AUROC 0.943 |
| ConvNeXt-Small, **strict check** (5 splits) | 384 | 15 | **F1 92.45% ± 0.69** (Tiny on the same splits: 92.12%) |

The training recipe:
- stronger augmentation: crop scale 0.6–1, ±15° rotation, brightness and contrast jitter;
- stochastic depth 0.2 and label smoothing 0.05;
- flip test-time augmentation.

**Then on Kaggle CPU** (`fracatlas-ens5`, 1.3 h):
- Fixed UC-Boruta (p95) on the new sets kept **346 of 768** features for ConvNeXt-Small and **86 of 768** for Tiny-512.
- Ensembles were then built over the 5 feature sets, using the same 30 splits and the same head.

| Method | Features | F1 % | F1 fractured % | AUROC | ECE | Brier |
|---|---|---|---|---|---|---|
| **Equal average, UC features, all 5 models** | 1226 | **93.54 ± 0.68** | **81.0** | **0.950** | 0.014 | **0.051** |
| Weighted average, UC features, 3 fine-tuned models only | 645 | 93.53 | 80.8 | 0.944 | 0.017 | 0.053 |
| Weighted average, UC features, all 5 | 1226 | 93.49 | 81.1 | 0.948 | 0.015 | 0.051 |
| Equal average, all features, all 5 | 4096 | 93.09 | 79.6 | 0.943 | 0.014 | 0.054 |
| Previous best (section 5.7), re-run | 794 | 92.98 | 79.3 | 0.944 | 0.014 | 0.054 |
| ConvNeXt-Small single head, UC features | 346 | 92.52 | 77.7 | 0.920 | 0.021 | 0.063 |
| ConvNeXt-Small single head, all features | 768 | 92.42 | 77.1 | 0.912 | 0.023 | 0.066 |

*The 5 models are fine-tuned ConvNeXt-Small, fine-tuned ConvNeXt-Tiny-512, fine-tuned ConvNeXt-Tiny, DINOv2 and ConvNeXt-Base.*

**Tests for the best model**, the equal-average UC ensemble of all 5 (Wilcoxon):

| Compared with | F1 | Other metrics |
|---|---|---|
| Previous best (section 5.7) | **+0.56**, adj. p = 0.0002 | Brier significantly better |
| The same 5 models on all features | **+0.45**, p < 0.0001 | Brier and AUROC significantly better; ECE equal |
| ConvNeXt-Small alone | **+1.11**, adj. p < 0.0001 | ECE and Brier significantly better |

**Against the paper's claimed best (92.29%):**
- Mean F1 is **93.54%**, which is **+1.25 points** higher.
- **29 of 30 splits** beat it (range 91.96–94.80%).
- A one-sample t-test gives p = 7 × 10⁻¹¹.
- ECE is 0.014, against the paper's 0.044.

**Notes:**
- **No tuned weights.** The best model is a plain equal average, so its result doesn't depend on fitting weights.
- **UC-Boruta still matters at the ensemble level:** the same 5 models on all features score 0.45 points lower.
- **Choosing the best of 14:** we compared 14 ensembles and report the best. The top 5 are all within 0.2 points of each other (93.3–93.5%), and every one of them beats the paper on most splits, so the conclusion doesn't hinge on the choice.

### 5.9 Strict end-to-end check of the ensemble (added 21 November 2026)

**The setup** (`fracatlas-strict-ens`, Kaggle GPU, 1.75 h):
- **Splits:** evaluation splits 0–4.
- **Fine-tuned models:** each was trained from scratch on that split's training part only.
  - ConvNeXt-Tiny-384 and Tiny-512 were trained in this run.
  - ConvNeXt-Small reuses the logits of the earlier strict run, after a check that its splits match exactly.
- **Frozen models (DINOv2, ConvNeXt-Base):** their heads were trained on the training part only.
- **Combining:** all temperatures and the threshold come from the 15% calibration slice. The test part was used only for scoring.
- **What it uses:** the fine-tuned models contribute their own network logits, not a head on selected features, so UC-Boruta is not part of the fine-tuned half here.

| Method (5 splits) | F1 % | Fractured F1 % | AUROC | ECE | Brier |
|---|---|---|---|---|---|
| **Fully strict 5-model ensemble** | **92.88 ± 0.68** | 79.1 | 0.941 | 0.014 | 0.056 |
| Strict, 3 fine-tuned models only | 92.98 ± 0.65 | 78.9 | 0.945 | 0.016 | 0.055 |
| Strict, 5 models, UC features on the frozen models (selection not nested) | 92.85 ± 0.60 | 78.9 | 0.943 | 0.013 | 0.055 |
| Strict ConvNeXt-Small alone | 92.45 | 78.2 | 0.933 | 0.017 | 0.059 |
| Strict ConvNeXt-Tiny-512 alone | 92.43 | 77.6 | 0.935 | 0.019 | 0.063 |
| Strict ConvNeXt-Tiny alone | 91.71 | 75.0 | 0.932 | 0.016 | 0.060 |

**Compared with the cross-fitted pipeline on the same 5 splits:**

| Pipeline (splits 0–4) | F1 % |
|---|---|
| Cross-fitted, 5 models on all features | 92.85 |
| **Fully strict, 5 models** | **92.88** |
| Cross-fitted, 5 models with UC features (our best model) | 93.27 |

**What this shows:**
- **No leakage.** The strict ensemble matches the cross-fitted all-features ensemble on the same splits (92.88 against 92.85), so cross-fitting does not inflate the scores.
- **UC-Boruta's extra gain is not covered by this check.** The +0.4 points our best model gets from UC-Boruta on the fine-tuned features is not part of the strict pipeline. That gain can only be confirmed by nested selection.
- **Against the paper:**
  - The fully strict ensemble scores **92.88%**, +0.59 over 92.29%, and 4 of 5 splits are above it.
  - With only 5 splits this is **not statistically significant** on its own (t-test p = 0.12).
  - Splits 0–4 are harder than average: our best model scores 93.27% on them, against 93.54% over all 30.

### 5.10 Nested UC-Boruta (added 23 November 2026)

**The setup:**
- UC-Boruta (p95) was re-run on the 70% training part of each of evaluation splits 0–9, for all 5 feature sets: 50 selections in total. The selection never saw that split's test part.
- The same head and ensembling were used as in section 5.8.
- It ran as two Kaggle CPU notebooks side by side (`fracatlas-nested-uc-a` and `-b`), about 6.5 h each.
- The not-nested row re-computes section 5.8 on these 10 splits as a check. It matches to within 0.04 points on average; the small differences come from the CPU thread count.

| 5-model equal average (splits 0–9) | Features | F1 % | Fractured F1 % | AUROC | ECE | Brier |
|---|---|---|---|---|---|---|
| UC features selected once on the seed-42 split (not nested, section 5.8) | 1226 | 93.65 ± 0.86 | 81.2 | 0.950 | 0.014 | 0.050 |
| **Nested UC features (fully clean)** | about 1235 | **93.37 ± 0.74** | **80.5** | **0.945** | **0.015** | **0.053** |
| All features | 4096 | 93.19 ± 0.78 | 79.8 | 0.943 | 0.014 | 0.053 |

**Paired tests** (Wilcoxon, 10 splits):
- **Nested against not nested:** F1 −0.28 (p = 0.11, not significant). Brier is worse by 0.003 (p = 0.002).
- **Nested against all features:** F1 +0.17, better on 8 of 10 splits, but not significant (p = 0.11).
- **Against the paper's 92.29%:** **all 10 splits** are above it (range 92.30–94.58%). A one-sample t-test gives p = 0.0013.

**Features kept** by the nested selections, compared with the single seed-42 selection:

| Feature set | Nested (10 splits) | Seed-42 selection |
|---|---|---|
| ConvNeXt-Small | 299–355 | 346 |
| Tiny-512 | 87–159 | 86 |
| Tiny | 196–242 | 213 |
| DINOv2 | 225–264 | 257 |
| ConvNeXt-Base | 312–359 | 324 |

So the selection is stable from split to split.

**What this shows:**
- **About 0.3 points of the 93.54% came from the selection overlap.** The honest, fully clean estimate for the 5-model ensemble is about **93.4%** (93.37% on these 10 splits).
- **UC-Boruta's gain at the ensemble level is small once nested:** about +0.2 F1 over all features, and not significant with 10 splits. Inside the ensemble, most of the gain comes from fine-tuning and ensembling.
- **The conclusion against the paper holds:** the fully clean pipeline beats 92.29% on every one of the 10 splits.

### 5.11 Fresh, untouched splits (added 25 November 2026)

**The setup:** the final pipeline, frozen as in section 5.10, was run on 10 new splits (`random_state = 2000 + r`) that no earlier choice had looked at. UC-Boruta was nested in each split. One extra version keeps only the features accepted by UC-Boruta's binomial test. Notebooks: `fracatlas-fresh-a` and `-b`, Kaggle CPU, about 6.8 h each. Output: `results\our_model\check3_fresh_splits\`.

| 5-model equal average (fresh splits) | Features | F1 % | AUROC | ECE | Brier | Splits above 92.29 |
|---|---|---|---|---|---|---|
| UC, not nested | 1226 | 93.54 ± 0.61 | 0.949 | 0.015 | 0.052 | 9 |
| **Nested UC** | about 1233 | **93.24 ± 0.40** | 0.943 | 0.015 | 0.055 | **10** |
| All features | 4096 | 93.25 ± 0.58 | 0.941 | 0.015 | 0.054 | 9 |
| Nested UC, accepted only | about 215 | 93.09 ± 0.49 | 0.935 | 0.016 | 0.056 | 10 |

**What this shows:**

- **The clean result holds on untouched splits:** 93.24%, with all 10 splits above 92.29% (t-test p = 0.00002) and ECE below 0.0435 on every split.
- **The selection overlap is real:** the not-nested selection scores 0.29 higher than nested (p = 0.049).
- **Nested UC-Boruta adds nothing over all features** inside the ensemble (−0.01, p = 1.0).
- **Keeping only accepted features is slightly worse** (−0.16 F1, p = 0.11; Brier worse, p = 0.027). The lenient final rule does not hurt in practice.

---

### 5.12 Temperature scaling, per-image metrics and figures (added 29 November 2026)

**Temperature scaling** (`fracatlas-temperature-scaling`, all features, 30 splits, threshold 0.5):

| Model | ECE, no scaling | ECE, scaled | ECE, no balancing and no scaling | F1 %, scaled |
|---|---|---|---|---|
| ConvNeXt-B (frozen) | 0.0362 | 0.0195 | 0.0273 | 89.41 |
| DINOv2 (frozen) | 0.0338 | 0.0193 | 0.0253 | 89.12 |
| ConvNeXt-Small | 0.0321 | 0.0234 | 0.0272 | 92.12 |
| ConvNeXt-Tiny | 0.0330 | 0.0203 | 0.0260 | 91.84 |
| ConvNeXt-Tiny 512 | 0.0286 | 0.0199 | 0.0210 | 91.92 |
| 5-model average | 0.0192 | 0.0138 | 0.0171 | 93.19 |

- Scaling lowers ECE on every model (p below 0.001).
- Most of the ensemble's low ECE comes from averaging: it is 0.019 before any scaling.
- Without class balancing, single fine-tuned models gain 0.8 to 1.0 F1 points (p below 0.001). On the average the difference is not significant.

**Per-image metrics** (`fracatlas-figure-data`, matching the run above exactly; 95% intervals from a bootstrap over images):

| Model | Weighted F1 % | Sensitivity % | Specificity % | AUROC % |
|---|---|---|---|---|
| 5-model average, threshold 0.5 | 93.19 [92.47, 93.95] | 76.45 [73.44, 79.64] | 96.90 [96.34, 97.38] | 94.27 [93.17, 95.39] |
| 5-model average, tuned threshold | 93.10 [92.37, 93.89] | 74.91 [72.06, 78.03] | 97.18 [96.66, 97.62] | 94.27 [93.17, 95.39] |
| ConvNeXt-Small alone | 92.12 [91.32, 92.88] | 75.40 [72.55, 78.58] | 95.78 [95.21, 96.30] | 91.17 [89.71, 92.64] |

The tuned threshold does not help the 5-model average.

**Figures** are in `2_reports\figures\`: pipeline diagram, ablation chart, reliability diagrams, confusion matrices and F1 box plot, each with the numbers behind it. They are drawn by `scripts\make_figures.py` and `scripts\make_figures_overview.py`.

## 6. What we learned

1. **Fine-tuning is what helps.** A small CNN fine-tuned on FracAtlas beats every frozen backbone by about 3 points, and the paper's frozen backbones (as we reproduced them) by about 6.7 points.
2. **Feature selection matters only a little, but the method matters.** After the fix, UC-Boruta adds about +0.2 to +0.6 F1 over using all features, and improves Brier. Over-aggressive selectors (NeuroBoruta, UC-old) lose 1–4 points. *Original finding, before the fix:* On the best feature set, every reasonable selector lands within about 1.2 points of using all features. RFE's tiny edge (+0.13) is within the noise. This goes against the paper's central claim that NeuroBoruta's selection drives the performance.
3. **Aggressive selection hurts.**
   - NeuroBoruta kept 19–41 features and lost 1–4 points against using all features.
   - UC-Boruta kept 3–20 features and lost even more.
4. **Calibration comes cheap with a good classifier head.** Temperature scaling on a validation part gave an ECE of about 0.02 for almost every method, including all features. That is better than any ECE in the paper.
5. **A domain model is not automatically better.** RAD-DINO (chest X-rays) was the weakest feature extractor for bone fractures.

---

## 7. Limitations

- **Selection overlap (now measured).** UC-Boruta selected features on the seed-42 split, which overlaps the evaluation splits. Nested selection (section 5.10) shows this added about 0.3 F1. The clean estimate is 93.37% on 10 splits.
- **The strict ensemble check covers 5 splits only** (92.88%, section 5.9), and it does not include UC-Boruta on the fine-tuned features.
- **Weighted F1 flatters the majority class.** Only 17.6% of images are fractured. Fractured-class F1 is 81.0% for the best model.
- **Best of 14 ensembles.** The top 5 are all within 93.3–93.5%, so the choice doesn't drive the conclusion.
- **The paper's number may not be comparable.** We could not reproduce how the paper got 92.29%.

---

## 8. Next steps

See `final-summary.md` for the overall summary.

1. **Contact the authors** with the replication result (85.59%) and this result (93.54%).
2. **Optional hardening:**
   - a strict from-scratch check of the 5-model ensemble (GPU);
   - fully nested UC-Boruta (CPU).
3. **Write up** a short paper or technical note.

---

## Appendix: files

| What | Where |
|---|---|
| Notebook | `F:\Arup_research\notebooks\fracatlas-better-model\fracatlas-better-model.ipynb` |
| Notebook generator | `F:\Arup_research\scripts\build_better.py` |
| GPU run output (v1) | `F:\Arup_research\results\our_model\step1_features_and_finetune_better_v1` |
| CPU run output (v2) | `F:\Arup_research\results\our_model\step2_selection_and_eval_better_v2\better_results` |
| Summary table | `better_v2\better_results\summary.csv` |
| Every evaluation run | `better_v2\better_results\<feature set>\eval_runs.csv` |
| Statistical tests | `better_v2\better_results\tests_uc_boruta.csv` |
| Strict check | `better_v2\better_results\strict_check.csv` |
| Kaggle notebook (private) | `tarikasubhashhedaoo/fracatlas-better-model` |
| Saved features dataset (private) | `tarikasubhashhedaoo/fracatlas-better-resume` |
