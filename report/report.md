# Is Calibration-Aware Feature Selection Needed? A Re-evaluation of NeuroBoruta on FracAtlas

**Tarika Subhash Hedaoo**

Empirical study · Fracture detection, feature selection and calibration · Draft of 12 December 2026

This study re-examines Gharoun et al., *Leveraging Neural Networks and Calibration Measures for Confident Feature Selection* (IEEE TETCI, vol. 9, no. 3, June 2025) [1], which introduced NeuroBoruta. That paper argues that a feature selector should judge features by how they affect calibration as well as accuracy, and it reports 92.29% weighted F1 with an expected calibration error (ECE) of 0.0435 on the FracAtlas fracture X-ray dataset. We test whether calibration-aware selection is what delivers those numbers, using the same dataset, the same 30-split protocol and the same statistical tests.

## 1. Summary

NeuroBoruta extends Boruta [3] in three ways. It replaces the random forest with a shallow neural network, it adds scaled noise to the shuffled shadow features, and it counts a "hit" when removing a feature worsens F1, Brier score or ECE by more than removing the best shadow does. On FracAtlas the authors pass each X-ray through one of five frozen ImageNet backbones, reduce it to 256 features, select features with NeuroBoruta and classify with a tuned multilayer perceptron.

We asked whether the selection step is where the accuracy and calibration come from. Our answer is no, for three reasons.

1. Fine-tuning matters far more than selection. A ConvNeXt fine-tuned on FracAtlas, with no feature selection, matches the reported 92.29% on its own (92.13 to 92.42% over 30 splits, no significant difference) and is about twice as well calibrated (ECE 0.020 to 0.023). Frozen backbones, including the paper's own, stay about 2 to 12 points below 92.29%, depending on the backbone, selector and classifier.
2. Calibration is cheap. An equal average of five simple heads already has ECE 0.019 with no calibration step, and temperature scaling on a validation slice lowers it to 0.014. On the paper's own setup (EfficientNetB0 + NeuroBoruta, as we rebuilt it), temperature scaling halves ECE from 0.0424 to 0.0208. NeuroBoruta and using all features differ by at most 0.005 in ECE on that backbone, before or after scaling.
3. Calibration-aware selection adds little once it is evaluated without leakage. Our own calibration-aware selector, UC-Boruta (Uncertainty-Calibrated Boruta), matches or beats NeuroBoruta on every feature set we tried. But when it is re-run inside each training split, it adds +0.17 F1 points over using all features on one set of 10 splits (p = 0.11) and −0.01 on 10 fresh splits (p = 1.0), and it does not lower ECE.

Our final pipeline, a 5-model ensemble with nested selection, scores 93.37% ± 0.74 weighted F1 and ECE 0.0145 on 10 splits, and 93.24% ± 0.40 with ECE 0.015 on 10 fresh splits that no design choice had seen. Every one of those 20 splits is above 92.29%, and every one has ECE below 0.0435. The same pipeline without any selection scores the same.

We also rebuilt the paper's experiment on all five backbones. The best score we reached was 85.59%, and NeuroBoruta was not significantly better than plain Boruta on any backbone. Appendix A gives the details. Because we could not reproduce the reported numbers, we compare with them as published and do not claim to beat NeuroBoruta on the same splits.

## 2. What the reference work settles, and what it leaves open

### 2.1 What it settles

- Judging features only by error rate ignores confidence. A model can be accurate and still overconfident, so it is reasonable to ask a selector to look at calibration too.
- Plain permutation is a weak null for Boruta. Adding noise to the shadows makes it harder for a useless feature to win by chance.
- On frozen deep features, aggressive selection by recursive feature elimination (RFE) [4] hurts. In our runs RFE scored below using all features on every frozen feature set, and in the paper it did so on four of five backbones.

### 2.2 What it leaves open

1. Whether the selector or the classifier produces the calibration. The paper compares selectors with an uncalibrated network on top. It never applies a standard post-hoc calibration step, so we cannot tell how much of the reported ECE gap temperature scaling would close.
2. Whether fine-tuning would make selection unnecessary. All five backbones are frozen ImageNet models. Fine-tuning is the usual first step in medical imaging, and the paper does not test it.
3. Whether the selection is evaluated without leakage. If features are selected once and then scored on splits that overlap the selection data, the score is optimistic [8]. The paper does not say whether selection was repeated inside each split.
4. Whether the reported numbers reproduce. No code, splits or per-split scores are released.
5. Whether weighted F1 tells the clinical story. Only 17.6% of FracAtlas images show a fracture. Weighted F1 is dominated by the normal class, and the paper reports neither sensitivity nor specificity.

## 3. Our approach

We built a pipeline from known parts, chosen to separate the effect of the backbone, the selector, the classifier and the calibration step. Figure 1 shows it.

![Figure 1](figures/pipeline_diagram.png)

*Figure 1. The pipeline. Each X-ray goes through five backbones: three ConvNeXt models fine-tuned on FracAtlas (blue) and two frozen models (grey). Feature selection is optional, shown dashed, because Section 7 finds it adds little. Each feature set feeds the same temperature-scaled head, and the five heads' logits are averaged with equal weights, scaled again and thresholded.*

### 3.1 Backbones

Table 1. Backbones

| Backbone | Training | Input size | Features |
|---|---|---|---|
| ConvNeXt-Small [7] | fine-tuned | 384 | 768 |
| ConvNeXt-Tiny | fine-tuned | 512 | 768 |
| ConvNeXt-Tiny | fine-tuned | 384 | 768 |
| DINOv2 ViT-Base [9] | frozen | 448 | 768 |
| ConvNeXt-Base (ImageNet-22k) | frozen | 384 | 1024 |

Each backbone turns an X-ray into one feature vector. The image is resized to the backbone's input size and normalised. For a frozen backbone, the classification layer is removed, and its pooled output (768 or 1,024 numbers) is the feature vector. It never sees our labels. A fine-tuned backbone is first trained on FracAtlas with a single fracture output, and its feature vector is then the 768 numbers that feed that output. Because a fine-tuned backbone has learned from the labels, its vectors must come from images it did not train on, which is what cross-fitting does (Section 3.2). All backbones except ConvNeXt-Tiny 384 average each image's vector with that of its mirror copy.

All three fine-tuned models start from ImageNet weights and train every layer with AdamW (learning rate at most 0.0001, weight decay 0.05, batch size 32, one-cycle schedule), a class-weighted loss and random left-right flips. We use the last epoch, so no held-out data decides when to stop. The other settings differ, because ConvNeXt-Tiny 384 was trained first:

Table 2. Fine-tuning settings

| Setting | ConvNeXt-Tiny 384 | ConvNeXt-Small 384 and ConvNeXt-Tiny 512 |
|---|---|---|
| Epochs | 12 | 15 (Small), 12 (Tiny 512) |
| Random crop scale | 0.7 to 1 | 0.6 to 1 |
| Rotation | up to 10° | up to 15° |
| Brightness and contrast jitter | none | 0.2 |
| Stochastic depth | none | 0.2 |
| Label smoothing | none | 0.05 |

We also tried RAD-DINO, a model trained on chest X-rays. It was the weakest of the three frozen candidates (screening AUROC 0.846, against 0.894 for ConvNeXt-Base and 0.899 for DINOv2), so we dropped it.

### 3.2 Cross-fitting

A fine-tuned model must never score an image it trained on. We split the data into five folds and take each image's features from a model trained on the other four. To check that cross-fitting does not inflate the results, we also re-trained every model from scratch inside 5 of the evaluation splits (Section 6.5).

### 3.3 The head and temperature scaling

Every feature set, and every selector, feeds the same head: three small MLPs and a logistic regression, averaged. The head is fitted on the training part of each split. A 20% validation slice cut from that training part is used to fit a temperature for the logits [5] and, where stated, a decision threshold tuned for F1. (In the strict re-training checks, the models are fine-tuned on 85% of the training part, and the other 15% is held back to fit the temperature.) The test part is used only for scoring.

### 3.4 The ensemble

The five heads' calibrated logits are averaged with equal weights, and the average is temperature-scaled again on the same validation slice. No ensemble weights are tuned.

### 3.5 UC-Boruta, the calibration-aware selector we test

To test calibration-aware selection fairly, we needed a version of it that works on our features. UC-Boruta stands for Uncertainty-Calibrated Boruta. It keeps NeuroBoruta's idea and changes how hits are counted and tested.

- Each round, it makes new shuffled shadows, trains three small networks on 80% of the training part, and damages each column in turn on the held-out 20%.
- A column's damage is a weighted sum of the rise in Brier score, ECE and 1 − F1, with weights 0.6, 0.2 and 0.2. These weights were set by hand and not tuned; Section 7.5 shows the results hold under six other settings.
- A feature scores a hit when its damage exceeds the 95th percentile of the shadow damages. The single best of several hundred shadows is often high by chance, and a weak but useful feature then loses to it. A low bar lets useless features score too often. The 95th percentile lies between the two and gives a useless feature a 5% chance of a hit per round. We set it by hand before this comparison; Section 7.5 compares it with the 80th and 50th percentiles.
- After each round, a two-sided binomial test with Bonferroni correction accepts or rejects features. Because a useless feature beats the 95th percentile about 5% of the time, the chance level is p₀ = 1 − P/100 = 0.05. Our first version used p₀ = 0.5, as standard Boruta does, and rejected almost every useful feature.
- After 50 rounds, accepted features are kept, plus undecided features whose hit rate is above p₀.

That final rule is lenient. At P = 95, rejection is impossible within 50 rounds, and a pure-noise feature reaches 3 or more hits out of 50 with probability about 0.46. We report a stricter "accepted only" version as well (Section 7.5).

## 4. How this differs from the reference method

Table 3. How this study differs from the reference method

| Axis | NeuroBoruta (reference) | This study |
|---|---|---|
| Backbones | Five frozen ImageNet models | Three fine-tuned ConvNeXt models and two frozen ones |
| Features per image | 256, through an added Dense(256) layer | 768 to 1024, the backbone's own pooled output |
| Role of selection | The method under study | One optional step, tested with and without |
| Classifier | One Hyperband-tuned MLP per backbone | The same small head for every feature set and selector |
| Calibration | None after training | Temperature scaling fitted on a validation slice |
| Combining backbones | Not done; each backbone is a separate experiment | Equal average of five heads |
| Where selection is fitted | Not stated | Inside each split's training part (nested), and once outside for comparison |
| Leakage checks | Not reported | Strict re-training inside splits, nested selection, 10 fresh splits |
| Metrics | Weighted F1, ECE, OE, Brier | The same, plus fractured-class F1, AUROC, sensitivity, specificity and 95% intervals |

## 5. Research questions

1. RQ1. How much of the gap between frozen and fine-tuned features can a feature selector close?
2. RQ2. Does calibration-aware selection lower ECE more than a standard post-hoc calibration step does?
3. RQ3. Does calibration-aware selection improve F1 or calibration once it is fitted inside each training split?
4. RQ4. Does a pipeline without calibration-aware selection reach the reported F1 and ECE, and does that hold on splits never used during development?
5. RQ5. Do the reported NeuroBoruta results reproduce when the method is rebuilt from its description?

## 6. Experimental design

### 6.1 Data

FracAtlas [2] contains 4,083 musculoskeletal X-rays, each labelled fractured or not fractured. Our pipeline uses the Kaggle copy, which has 717 fractured images (17.6%). The replication used the figshare copy, which has 719. The paper reports 713. Images are resized to each model's input size and normalised with ImageNet statistics.

### 6.2 Protocol

We mirror the reference study. Each experiment uses 30 stratified 70/30 splits (`random_state = 1000 + r`, model seeds 42 + r), the same splits for every method, so comparisons are paired. A test part holds 1,225 images, about 215 of them fractured.

Two further sets of splits guard against overfitting the protocol:

- Nested check: splits 0 to 9 of the 30, with UC-Boruta re-run on each split's training part (50 selections in all).
- Fresh splits: 10 new splits (`random_state = 2000 + r`) that no design choice had looked at. The whole pipeline was frozen before they were run.

### 6.3 Baselines

- NeuroBoruta, reimplemented from the published algorithm (64-8 network, noise strength C = 3, hits on F1, Brier or ECE, 100 rounds).
- Boruta with a 200-tree random forest.
- RFE with a 100-tree random forest and five-fold cross-validation.
- All features, with no selection.

Every baseline feeds the same head as UC-Boruta (Section 3.3). On the paper's own backbones we also report the paper's Hyperband-tuned Keras network, as in our replication.

### 6.4 Metrics

Weighted F1, ECE [6] (10 equal-width bins on the top-label confidence), overconfidence error (OE) and Brier score match the reference study. We add fractured-class F1, AUROC, sensitivity and specificity. For the headline models we also give 95% intervals from a bootstrap over images (1,000 resamples), which capture uncertainty from which images are in the dataset but not from training randomness.

Paired comparisons use the Wilcoxon signed-rank test with Bonferroni correction, as in the reference study. Comparisons with the reported 92.29% and 0.0435 use one-sample t-tests and Wilcoxon tests, both two-sided, because the paper's per-split scores are not available.

### 6.5 Leakage controls

Table 4. Leakage controls

| Possible leak | Control | Result |
|---|---|---|
| Fine-tuned features scored on images the model trained on | Five-fold cross-fitting, then strict re-training of every model inside 5 evaluation splits | Strict 5-model ensemble 92.88%, cross-fitted all-features ensemble on the same splits 92.85% |
| Features selected on data that overlaps the test parts | UC-Boruta re-run inside each split | Selecting once outside the splits inflated F1 by about 0.3 points (Section 7.5) |
| Design choices tuned on the evaluation splits | 10 fresh splits run once, after the pipeline was frozen | 93.24% against 93.37% on the development splits |
| Temperature or threshold fitted on test data | Both fitted on a validation slice of the training part | Not applicable |

## 7. Results

### 7.1 Headline

Table 5. Headline results

| Model | Splits | Weighted F1 % | Fractured F1 % | AUROC | ECE | Brier |
|---|---|---|---|---|---|---|
| 5-model ensemble, nested UC-Boruta | 10 | 93.37 ± 0.74 | 80.5 | 0.945 | 0.0145 | 0.053 |
| 5-model ensemble, all features | same 10 | 93.19 ± 0.78 | 79.8 | 0.943 | 0.0141 | 0.053 |
| 5-model ensemble, nested UC-Boruta | 10 fresh | 93.24 ± 0.40 | 80.2 | 0.943 | 0.0152 | 0.055 |
| 5-model ensemble, all features | same 10 fresh | 93.25 ± 0.58 | 80.1 | 0.941 | 0.0147 | 0.054 |
| 5-model ensemble, every model re-trained inside the split | 5 | 92.88 ± 0.68 | 79.1 | 0.941 | 0.0140 | 0.056 |
| NeuroBoruta + EfficientNetB0, as reported | 30 | 92.29 | not reported | not reported | 0.0435 | not reported |

Against the reported 92.29%, the nested ensemble is higher on all 10 development splits (t-test p = 0.0013, Wilcoxon p = 0.002) and on all 10 fresh splits (t-test p = 0.00004, Wilcoxon p = 0.002). Its ECE is below 0.0435 on all 20 (t-test p below 10⁻⁶ in both sets). The lowest development split, at 92.30%, beats 92.29% by only 0.01 points. The strict ensemble beats 92.29% on 4 of 5 splits, which is not significant with 5 splits (p = 0.12).

The paper's 92.29% comes from one network on one backbone, so Table 6 compares single models. With a tuned threshold, each fine-tuned ConvNeXt is within 0.2 points of 92.29%, and none differs from it significantly. Each has roughly half the reported ECE. The frozen backbones are about 3 points lower on F1 with the same head.

Table 6. Single models against the reported 92.29%

| Single model, all features, 30 splits | Weighted F1 %, tuned threshold | p against 92.29 | ECE | Splits with ECE below 0.0435 |
|---|---|---|---|---|
| ConvNeXt-Small, fine-tuned | 92.42 ± 0.75 | 0.34 | 0.0234 | 30 |
| ConvNeXt-Tiny, fine-tuned | 92.14 ± 0.56 | 0.15 | 0.0204 | 30 |
| ConvNeXt-Tiny 512, fine-tuned | 92.13 ± 0.70 | 0.21 | 0.0200 | 30 |
| ConvNeXt-Base, frozen | 89.26 ± 0.77 | below 10⁻¹⁸ | 0.0195 | 30 |
| DINOv2, frozen | 89.16 ± 0.66 | below 10⁻²⁰ | 0.0193 | 30 |
| ConvNeXt-Small, re-trained inside each split (5 splits) | 92.45 ± 0.69 | not tested | 0.017 | 5 |

*p-values are two-sided one-sample t-tests. At threshold 0.5 the fine-tuned models score 91.84 to 92.12%, slightly below 92.29%; the tuned threshold adds 0.2 to 0.3 points.*

So a single fine-tuned model matches the reported F1 and roughly halves the reported ECE, and the ensemble adds about one more point of F1. The paper does not ensemble, so that last point is not a like-for-like gain.

### 7.2 Where the gain comes from

![Figure 2](figures/ablation_chart.png)

*Figure 2. F1 and ECE at each step of development, against the reported 92.29% and 0.0435 (orange). Steps 1 to 5 were run on the 30 development splits with UC-Boruta selected once on a fixed split, so they include the selection overlap measured in Section 7.5, and step 2 is the best of several ensembles tried. For step 2 the figure shows the first local run (92.37), and the table shows the later Kaggle run of the same weighted average (92.36). In steps 2 and 4 the ensemble weights were chosen on the validation slice. Only the last point, nested selection on fresh splits, is free of both.*

Table 7. Development steps

| Step | Weighted F1 % | ECE |
|---|---|---|
| The paper's method as we rebuilt it (best backbone) | 85.59 | 0.038 |
| Frozen modern backbone (DINOv2 or ConvNeXt-B), our head | 89.2 | 0.019 |
| 1. Fine-tuned ConvNeXt-Tiny + RFE | 92.29 ± 0.51 | 0.0194 |
| 2. First ensemble (3 heads, all features) | 92.36 ± 0.64 | 0.0140 |
| 3. Fine-tuned ConvNeXt-Tiny + UC-Boruta | 92.41 ± 0.56 | 0.0178 |
| 4. 3-model ensemble on UC-Boruta features | 92.96 ± 0.59 | 0.0138 |
| 5. 5-model ensemble on UC-Boruta features, selected once | 93.54 ± 0.68 | 0.0144 |
| Clean: nested selection, 10 fresh splits | 93.24 ± 0.40 | 0.0152 |

Fine-tuning gives the largest step: about 3 points over the best frozen backbone and about 6.7 over our rebuild of the paper's method. Ensembling adds about one more point and lowers ECE from about 0.020 to 0.014. The selection steps (3 and 5) looked useful at the time, but most of what they added disappears once selection is nested (Section 7.5).

### 7.3 Calibration

![Figure 3](figures/reliability_diagrams.png)

*Figure 3. Reliability diagrams pooled over the 30 test parts, before and after temperature scaling: (a) our 5-model average with all features, (b) EfficientNetB0 + NeuroBoruta with the paper's tuned network, from our replication. Bars show the share of predictions in each confidence bin. Legend ECEs are means of the 30 per-split values. The same image appears in several test parts, so the points are not independent.*

Table 8. ECE before and after temperature scaling

| Model (30 splits) | ECE, no scaling | ECE, temperature-scaled |
|---|---|---|
| Our 5-model average, all features | 0.0192 | 0.0138 |
| ConvNeXt-Small, fine-tuned | 0.0321 | 0.0234 |
| DINOv2, frozen | 0.0338 | 0.0193 |
| EfficientNetB0 + NeuroBoruta, paper's network | 0.0424 | 0.0208 |
| EfficientNetB0 + all features, paper's network | 0.0464 | 0.0258 |

On EfficientNetB0 + NeuroBoruta, the setup behind the reported 92.29%, 15 of 30 splits have ECE below 0.0435 without scaling and all 30 with it. Our 5-model average is below 0.0435 on all 30 splits even without scaling.

Temperature scaling lowers ECE on every model we tried (p below 0.002 everywhere), and by 0.014 to 0.025 on all ten backbone and selector combinations of the paper's setup. On that setup the ECE gap between NeuroBoruta and all features is at most 0.008, before or after scaling. After scaling, NeuroBoruta is slightly better calibrated than all features on InceptionResNetV2 (−0.008, p = 0.0003 after Bonferroni correction over the five backbones) and not significantly different on the other four.

Our ensemble is already well calibrated before any scaling (0.019). Averaging five heads does most of the work. Without scaling, both models in Figure 3 are slightly overconfident. After scaling, both lie close to the diagonal, and ours becomes slightly underconfident in the 0.8 to 0.9 bin.

The answer to RQ2 is therefore no. A temperature fitted on a validation slice lowers ECE by 0.014 to 0.025, against a gap of at most 0.008 between NeuroBoruta and no selection, at almost no cost.

### 7.4 Sensitivity and errors

![Figure 4](figures/confusion_matrices.png)

*Figure 4. Mean counts per test part (1,225 images) over the 30 splits: our 5-model average at threshold 0.5 and with the tuned threshold, and EfficientNetB0 + NeuroBoruta with the paper's network.*

Table 9. Weighted F1, sensitivity, specificity and AUROC, with 95% intervals

| Model (30 splits) | Weighted F1 % | Sensitivity % | Specificity % | AUROC % |
|---|---|---|---|---|
| 5-model average, threshold 0.5 | 93.19 [92.47, 93.95] | 76.45 [73.44, 79.64] | 96.90 [96.34, 97.38] | 94.27 [93.17, 95.39] |
| 5-model average, tuned threshold | 93.10 [92.37, 93.89] | 74.91 [72.06, 78.03] | 97.18 [96.66, 97.62] | 94.27 [93.17, 95.39] |
| ConvNeXt-Small alone, threshold 0.5 | 92.12 [91.32, 92.88] | 75.40 [72.55, 78.58] | 95.78 [95.21, 96.30] | 91.17 [89.71, 92.64] |
| EfficientNetB0 + NeuroBoruta, paper's network | 84.73 [83.77, 85.60] | 65.83 [63.06, 68.78] | 88.09 [87.20, 88.90] | 86.54 [85.22, 87.85] |
| EfficientNetB0 + all features, paper's network | 84.06 [83.15, 84.89] | 64.54 [61.91, 67.28] | 87.50 [86.71, 88.24] | 85.53 [84.17, 86.85] |

*Brackets are 95% intervals from a bootstrap over images.*

Of about 215 fractured images in a test part, our ensemble finds 164 and misses 51, with 31 false alarms among about 1,010 normal images. The paper's setup, as we rebuilt it, finds 142, misses 74 and raises 120 false alarms.

Weighted F1 can be raised by finding fewer fractures. On the paper's setup, an F1-tuned threshold adds 0.7 to 1.9 points of weighted F1 while sensitivity falls from about 0.65 to about 0.50. Any F1 reported with a tuned threshold should therefore come with its sensitivity. In our ensemble the tuned threshold changes F1 by −0.08 points, not significant, so we report threshold 0.5 as the main setting.

### 7.5 Does calibration-aware selection help?

Against other selectors, on our features. With UC-Boruta selected once on a fixed split (30 splits, the same head for every method):

Table 10. Selectors on our feature sets, selected once

| Feature set | UC-Boruta | NeuroBoruta | Boruta | RFE | All features |
|---|---|---|---|---|---|
| ConvNeXt-Tiny, fine-tuned | 92.41 (213) | 91.11 (28) | 91.97 (257) | 92.29 (504) | 92.16 (768) |
| DINOv2, frozen | 89.40 (257) | 85.19 (19) | 88.93 (281) | 87.81 (40) | 89.17 (768) |
| ConvNeXt-B, frozen | 89.79 (324) | 87.66 (41) | 89.09 (267) | 89.00 (104) | 89.23 (1024) |

*Weighted F1 %, features kept in brackets.*

UC-Boruta beats NeuroBoruta by 1.3 to 4.2 points and Boruta by 0.4 to 0.7 points, significantly on every feature set (Wilcoxon, Bonferroni-corrected). NeuroBoruta keeps 19 to 41 features and loses 1 to 4 points against using all of them. ECE differences between selectors are not significant, because the head is temperature-scaled.

On the paper's own backbones. We ran UC-Boruta on the five frozen 256-feature sets from our replication, with both our head and the paper's network:

Table 11. UC-Boruta on the paper's backbones

| Backbone | Our head: UC-Boruta | Our head: NeuroBoruta | Our head: all features | Paper's network: UC-Boruta | Paper's network: NeuroBoruta | Paper's network: all features |
|---|---|---|---|---|---|---|
| EfficientNetB0 | 86.90 | 86.73 | 86.92 | 84.37 | 84.77 | 83.83 |
| DenseNet121 | 86.92 | 86.67 | 86.87 | 84.74 | 84.66 | 84.35 |
| InceptionResNetV2 | 86.54 | 86.30 | 86.32 | 83.80 | 83.74 | 83.20 |
| BiT | 87.63 | 87.60 | 87.31 | 85.62 | 84.31 | 85.59 |
| ViT | 86.67 | 86.47 | 86.85 | 84.78 | 83.45 | 85.25 |

With our head, every selector except RFE lies within 0.5 points of the others on each backbone, and RFE is 2 to 3 points worse. With the paper's network, UC-Boruta beats NeuroBoruta on BiT (+1.32, p = 0.0001) and ties on the other four. UC-Boruta never beats all features significantly. Swapping the paper's network for our head gains 1.6 to 3.3 points on every backbone and halves ECE, while changing the selector, RFE aside, moves F1 by at most 1.8 points.

Under nested evaluation. Inside the 5-model ensemble:

Table 12. Selection once against nested selection, inside the 5-model ensemble

| 5-model ensemble | Development splits 0 to 9 | Fresh splits |
|---|---|---|
| UC-Boruta selected once on a fixed split | 93.65 ± 0.86 | 93.54 ± 0.61 |
| UC-Boruta re-run inside each split | 93.37 ± 0.74 | 93.24 ± 0.40 |
| All features | 93.19 ± 0.78 | 93.25 ± 0.58 |
| UC-Boruta inside each split, accepted features only | not run | 93.09 ± 0.49 |

Selecting once on a split whose training part overlaps the test parts added about 0.3 points on both sets of splits (p = 0.11 on the development splits, p = 0.049 on the fresh splits). With selection nested, UC-Boruta adds +0.17 points over all features on the development splits (p = 0.11) and −0.01 on the fresh splits (p = 1.0). ECE and Brier do not change. Keeping only the features the binomial test accepts, about 215 instead of about 1,233, is slightly worse (−0.16 F1, p = 0.11; Brier worse, p = 0.027). The answer to RQ3 is that UC-Boruta, selected once, beats NeuroBoruta and Boruta on our feature sets, but it does not beat using all features once its selection is nested. We did not run the other selectors nested.

Sensitivity to the damage weights. The weights 0.6/0.2/0.2 were set by hand, so we re-ran UC-Boruta under six other settings fixed in advance: Brier only, ECE only, F1 only, equal weights, ECE heavy (0.2/0.6/0.2) and F1 heavy (0.2/0.2/0.6). Everything else, including the selection split and the 30 evaluation splits, stayed the same. The original setting reproduced the earlier selections exactly on all four feature sets.

Table 13. Sensitivity to the damage weights

| Feature set | UC-Boruta F1 across the 7 settings | NeuroBoruta | All features | Features kept by UC-Boruta |
|---|---|---|---|---|
| Fine-tuned ConvNeXt-Tiny | 92.23 to 92.53 | 91.11 | 92.16 | 85 to 244 |
| DINOv2 | 88.79 to 89.43 | 85.19 | 89.17 | 110 to 279 |
| ConvNeXt-Base | 89.63 to 90.04 | 87.66 | 89.23 | 177 to 362 |
| EfficientNetB0 (paper's backbone) | 86.73 to 87.12 | 86.73 | 86.92 | 140 to 171 |

On the three modern feature sets, UC-Boruta beats NeuroBoruta under every setting, by 1.1 to 4.2 points (Wilcoxon, Bonferroni corrected over 14 tests per set, all p below 0.001). On EfficientNetB0 every setting ties with NeuroBoruta. The settings select quite different features (Jaccard overlap with the original setting 0.28 to 0.81), yet F1 moves by at most 0.64 points, and no setting changes ECE significantly against NeuroBoruta. The original setting is not the best one on any feature set. So the result does not depend on the hand-picked weights. It also suggests that the advantage over NeuroBoruta comes from keeping enough features, not from measuring calibration damage: weighting by F1 alone scores higher than weighting by ECE alone on three of the four feature sets, and 0.5 points lower on DINOv2. These selections were made once on a fixed split, so their gain over all features carries the optimism described above.

Sensitivity to the shadow percentile. We also re-ran UC-Boruta with the 80th and 50th percentiles as the bar for a hit, with p₀ set to match (0.20 and 0.50). The selection split, the 30 evaluation splits and the head stayed the same.

Table 14. Sensitivity to the shadow percentile

| Feature set | 95th percentile | 80th | 50th | NeuroBoruta | Boruta | All features |
|---|---|---|---|---|---|---|
| ConvNeXt-Tiny, fine-tuned | 92.41 (213) | 92.26 (389) | 92.28 (431) | 91.11 (28) | 91.97 (257) | 92.16 (768) |
| DINOv2, frozen | 89.40 (257) | 89.39 (451) | 89.28 (566) | 85.19 (19) | 88.93 (281) | 89.17 (768) |
| ConvNeXt-B, frozen | 89.79 (324) | 89.93 (511) | 89.55 (697) | 87.66 (41) | 89.09 (267) | 89.23 (1024) |

*Weighted F1 %, features kept in brackets.*

F1 moves by less than 0.4 points across the three percentiles. All three beat NeuroBoruta significantly on every feature set (Wilcoxon, Bonferroni corrected over five tests per setting and feature set). All three also score above Boruta, significantly except for the 50th percentile on DINOv2 (p = 0.087). The 95th percentile keeps the fewest features at about the same F1, and the 80th is slightly better on ConvNeXt-B. We did not test values between 80 and 95 or above 95. As with the weights, these selections were made once on a fixed split.

Cost. Per column and round, the two selectors cost about the same on a Kaggle CPU (0.04 to 0.06 s). On the same 256 features, UC-Boruta took 5.8 minutes running alone and 29 minutes sharing four CPUs with three other selections, against 33 to 52 minutes for NeuroBoruta running alone. It runs half as many rounds and predicts on a 20% slice only. The implementations differ (scikit-learn against Keras), so these times are indicative.

### 7.6 Spread over splits

![Figure 5](figures/f1_boxplot.png)

*Figure 5. Weighted F1 over the 30 splits at threshold 0.5, all features, temperature-scaled. The orange line is the reported 92.29%.*

Table 15. Weighted F1 over the 30 splits

| Model | Mean F1 % | Splits above 92.29% |
|---|---|---|
| EfficientNetB0 + NeuroBoruta, paper's network (our rebuild) | 84.73 | 0 of 30 |
| DINOv2, frozen | 89.12 | 0 |
| ConvNeXt-B, frozen | 89.41 | 0 |
| ConvNeXt-Tiny 384, fine-tuned | 91.84 | 6 |
| ConvNeXt-Tiny 512, fine-tuned | 91.92 | 8 |
| ConvNeXt-Small 384, fine-tuned | 92.12 | 14 |
| 5-model average | 93.19 | 28 |

At threshold 0.5 the single fine-tuned models sit slightly below 92.29%. Only the ensemble is clearly above it.

### 7.7 Reproducing the reference results

We rebuilt the paper's experiment on all five backbones from its description: frozen backbones with a Dense(256) layer, the four selection methods fitted on the training part, a Hyperband-tuned network, 30 splits and Wilcoxon tests with Bonferroni correction. The best score was 85.59% (BiT, all features), against the reported 92.29%. NeuroBoruta was best on only one backbone (EfficientNetB0, by 0.5 points) and was not significantly better than Boruta on any of the five. Making the shadows once, as the paper's Algorithm 2 does, instead of every round changed NeuroBoruta by less than 1 point. Appendix A gives the full tables.

## 8. Discussion

RQ1, fine-tuning against selection. No selector closed the gap between frozen and fine-tuned features. On the paper's backbones, leaving RFE aside, the choice of selector moved F1 by under 0.5 points with our head and by at most 1.8 with the paper's network, while fine-tuning added about 3 points over the best modern frozen backbone. For fracture detection on FracAtlas, effort spent on the backbone pays more than effort spent on the selector.

RQ2, calibration. NeuroBoruta's case rests on calibration, but calibration responds far more to the classifier than to the features it sees. Temperature scaling halves ECE on the paper's own setup, and averaging five heads gets most of the way without it. A selector that optimises ECE is competing with a one-parameter fix fitted on a validation slice.

RQ3, nested selection. Our own selector looked like a real gain while it was selected once outside the splits (+0.45 points, p below 0.0001 on 30 splits). Nested, the gain shrank to 0.17 points and then to nothing on fresh splits. Studies of feature selection on repeated splits should re-run selection inside each split, or say clearly that they did not.

RQ4, reaching the reported numbers without calibration-aware selection. A pipeline with no selection at all scores 93.25% and ECE 0.015 on fresh splits. A single fine-tuned model matches 92.29% at about half the ECE.

RQ5, reproduction. We could not reach the reported numbers with the paper's method. Possible causes include details the paper does not state: whether the Dense(256) layer was trained and on which images, how Boruta was configured (ours kept 241 to 252 features against the reported 46 to 82), image preprocessing, and how F1 was averaged. Without the authors' code we cannot say which one matters. We therefore compare with the reported numbers and say so wherever we do.

Why RAD-DINO was weak. A model pretrained on chest X-rays was the weakest frozen extractor for bone fractures, so pretraining on a different anatomy did not help here.

## 9. Limitations

Table 16. Limitations

| Limitation | What we did about it |
|---|---|
| One dataset, no external test set | Fresh splits guard against overfitting the protocol, but not against a different hospital or scanner. An external set such as MURA or GRAZPEDWRI-DX is future work. |
| We compare with reported numbers, not with NeuroBoruta run on the same splits | Our rebuild of NeuroBoruta is reported in full (Appendix A), and on the paper's backbones UC-Boruta is compared with it on identical splits. |
| Our headline is an ensemble; the paper's is a single model | Single-model results are reported next to it (Table 6). |
| Weighted F1 favours the normal class | Fractured-class F1, sensitivity and specificity are reported. Our ensemble still misses about 1 fracture in 4. |
| The nested and fresh checks use 10 splits each, not 30 | Both agree with each other and with the 30-split runs. The lowest development split beats 92.29% by 0.01 points. |
| Test parts overlap across splits, so split scores are not independent | p-values against the reported numbers should be read as somewhat optimistic. Bootstrap intervals do not include training randomness. |
| Development steps 1 to 5 chose the best of several variants | The final pipeline was frozen and re-checked on fresh splits. |
| The fine-tuning settings (learning rate, weight decay, batch size, schedule, epochs) were set by hand | They are common values for fine-tuning ConvNeXt and were never tuned, so no test data shaped them. Other values might score higher. |
| UC-Boruta's loss weights (0.6, 0.2, 0.2) were set by hand | They were never tuned. Under six other settings fixed in advance, UC-Boruta still beats NeuroBoruta on all three modern feature sets and F1 moves by at most 0.64 points (Section 7.5). |
| Two copies of FracAtlas differ by two fractured labels (717 against 719) | Each experiment uses one copy throughout. |

## 10. Data, code and compute

### 10.1 Data

Table 17. Data

| Dataset | Size | Access | Licence | Notes |
|---|---|---|---|---|
| FracAtlas | 4,083 X-ray images | Figshare (article 22363012) and Kaggle | CC BY 4.0 (to confirm at submission) | Abedeen et al., Scientific Data, 2023; already de-identified |

The data is public and de-identified, so no ethics approval was needed for this secondary analysis.

### 10.2 Compute

All runs used free Kaggle notebooks: an NVIDIA T4 GPU for feature extraction and fine-tuning, and 4-core CPUs for selection and evaluation.

Table 18. Compute

| Stage | Hardware | Time |
|---|---|---|
| Replication of the paper, 5 backbones | Kaggle GPU, then CPU | about 25 GPU hours and 16 CPU hours, over 5 sessions |
| Feature extraction and ConvNeXt-Tiny fine-tuning, 5 folds | GPU | 1 h 38 min |
| Selection and 30-split evaluation, 5 selectors | CPU | 7 h 28 min |
| ConvNeXt-Small and Tiny-512 fine-tuning, strict single-model check | GPU | 4.3 h |
| Strict re-training of the whole ensemble, 5 splits | GPU | 1.75 h |
| Nested UC-Boruta, 10 splits | CPU, two notebooks in parallel | about 6.5 h each |
| Fresh splits, 10 splits | CPU, two notebooks in parallel | about 6.8 h each |
| Temperature scaling, 30 splits | CPU | 2.0 h |
| UC-Boruta on the paper's backbones | CPU | 9.2 h |
| UC-Boruta under 7 damage weightings, 4 feature sets | CPU | 3.5 h |
| Per-image predictions for the figures | CPU | 0.5 h |

### 10.3 Code

The notebooks, the scripts that build them and the scripts that draw every figure will be released with the paper. Seeds and split definitions are fixed and given in Section 6.2.

The work ran as a chain of Kaggle notebooks, because each Kaggle session has a time limit. Each notebook saved its outputs as a Kaggle dataset that the next one loaded. The table maps each part of the paper to the notebooks that produced it.

Table 19. Notebooks behind each part of the paper

| Paper section | Notebook |
|---|---|
| Appendix A, replication | `fracatlas-neuroboruta-replication`, plus `fracatlas-nb-fixed-shadows` for the shadow check |
| 3, features and fine-tuning | `fracatlas-better-model`, `fracatlas-ft-big` |
| 7.5, selector comparison | `fracatlas-better-model` (CPU run), `fracatlas-uc-fix` |
| 7.2, ablation steps 2 and 4 | `fracatlas-ensemble-uc` (both 3-model ensembles; step 2 was first run locally with `scripts/ensemble.py`) |
| 7.1, final 5-model ensemble | `fracatlas-ens5` |
| Leak checks | `fracatlas-strict-ens`, `fracatlas-nested-uc-a` and `-b`, `fracatlas-fresh-a` and `-b` |
| 7.3, temperature scaling | `fracatlas-temperature-scaling` |
| 7.5, UC-Boruta on the paper's backbones | `fracatlas-uc-paper-backbones` |
| 7.5, sensitivity to the damage weights | `fracatlas-uc-weights` |
| 7.5, sensitivity to the shadow percentile | `fracatlas-uc-fix` |
| Figures, sensitivity | `fracatlas-figure-data` |

One notebook is not needed for the paper: `fracatlas-ft-small`, which no reported result uses.

A single notebook, `fracatlas-our-pipeline`, reproduces every results table in the paper except the shadow percentile comparison in Section 7.5, which comes from `fracatlas-uc-fix`. It re-scores the saved features and selections on the same splits with the same code, and loads the results that need a GPU or many hours (the replication, the strict re-training, the paper's Keras network and the damage-weight selections). On Kaggle, all 1,290 recomputed split results were identical to the original runs. The two frozen rows of Table 6 come from `fracatlas-temperature-scaling`; the single notebook gives values within 0.02 F1 points and 0.001 ECE of them.

## 11. Contributions

1. A controlled re-evaluation of calibration-aware feature selection on FracAtlas, separating the effects of the backbone, the selector, the classifier and the calibration step under the reference study's own protocol.
2. Evidence that fine-tuning and a standard calibration step, not the selector, account for high F1 and low ECE. A single fine-tuned model matches the reported F1 at about half the reported ECE, and temperature scaling halves ECE on the reference method's own setup.
3. A nested and fresh-split evaluation of selection, showing that selecting features once outside the splits inflated our own result by about 0.3 points, and that the gain from calibration-aware selection disappears once selection is nested.
4. UC-Boruta, with a corrected chance level for percentile thresholds (p₀ = 1 − P/100). Selected once, it beats NeuroBoruta and Boruta on all three modern feature sets, and its lead over NeuroBoruta holds there under seven damage weightings. On the reference study's own backbones it ties with NeuroBoruta, apart from one win (BiT with the paper's network).
5. A reproduction of the reference experiment on all five backbones, reported in full, with per-image sensitivity and specificity for the reference setup.

## 12. Conclusion

On FracAtlas, the accuracy and calibration that NeuroBoruta attributes to calibration-aware feature selection can be reached without it. Fine-tuning the backbone moves F1 by several points, temperature scaling or a small ensemble brings ECE well below the reported value, and our own calibration-aware selector adds nothing measurable once it is fitted inside each training split. NeuroBoruta, selected once, scores below using all features on every modern feature set. We recommend that future work on calibration-aware selection compare against a fine-tuned backbone and a post-hoc calibrated classifier, re-run selection inside each split, and report sensitivity next to weighted F1.

## Appendix A. Reproduction of the reference results

Table A1. Weighted F1 %, ours / reported (frozen backbones, 256 features, the paper's tuned network, 30 splits)

| Backbone | NeuroBoruta | Boruta | RFE | All features |
|---|---|---|---|---|
| BiT | 84.3 / 91.9 | 84.8 / 89.9 | 83.3 / 85.6 | 85.6 / 88.8 |
| ViT | 83.5 / 84.4 | 83.7 / 82.1 | 82.7 / 81.2 | 85.3 / 73.3 |
| DenseNet121 | 84.7 / 92.1 | 85.1 / 87.5 | 81.2 / 90.5 | 84.4 / 92.1 |
| EfficientNetB0 | 84.8 / 92.3 | 84.3 / 91.7 | 80.6 / 88.8 | 83.8 / 91.8 |
| InceptionResNetV2 | 83.7 / 92.1 | 84.6 / 90.2 | 81.2 / 88.7 | 83.2 / 91.4 |

Our split-to-split standard deviation was about 1.3 to 2.9 points.

Table A2. ECE, ours / reported

| Backbone | NeuroBoruta | Boruta | RFE | All features |
|---|---|---|---|---|
| BiT | 0.041 / 0.044 | 0.046 / 0.055 | 0.048 / 0.073 | 0.038 / 0.058 |
| ViT | 0.039 / 0.052 | 0.039 / 0.057 | 0.046 / 0.067 | 0.043 / 0.088 |
| DenseNet121 | 0.044 / 0.042 | 0.048 / 0.065 | 0.050 / 0.049 | 0.044 / 0.044 |
| EfficientNetB0 | 0.042 / 0.044 | 0.043 / 0.043 | 0.051 / 0.056 | 0.045 / 0.045 |
| InceptionResNetV2 | 0.047 / 0.041 | 0.038 / 0.050 | 0.048 / 0.057 | 0.045 / 0.045 |

Table A3. Features kept out of 256, ours / reported

| Backbone | NeuroBoruta | Boruta | RFE |
|---|---|---|---|
| BiT | 120 / 136 | 250 / 54 | 65 / 12 |
| ViT | 104 / 108 | 252 / 82 | 32 / 9 |
| DenseNet121 | 91 / 142 | 248 / 50 | 37 / 17 |
| EfficientNetB0 | 113 / 163 | 248 / 63 | 20 / 16 |
| InceptionResNetV2 | 111 / 146 | 241 / 46 | 32 / 19 |

Significance. NeuroBoruta was significantly better than Boruta on F1 on 0 of 5 backbones in our runs, against 5 of 5 reported. Using all features was significantly better than NeuroBoruta on BiT and ViT. No ECE difference between methods was significant in our runs. Overall, our significance results agreed with the paper's on 30 of 90 comparisons (30 pairs of methods and backbones, three metrics each).

What reproduced. RFE was the weakest selector on every backbone in our runs and on four of five in the paper, NeuroBoruta kept a similar number of features to the paper on BiT and ViT, and ECE values were in the same range.

Settings we had to assume. The Dense(256) layer was left untrained, because the paper does not say it was trained. Boruta used the one-hit rule as the paper describes it. F1 was weighted. Shadows were remade every round; making them once, as in Algorithm 2, changed NeuroBoruta by −0.15 to −0.76 points, never significantly (30 splits per backbone, except ViT with 7).

## References

*Nine works, each cited in the text. The paper's five backbones (EfficientNetB0, DenseNet121, InceptionResNetV2, BiT, ViT) are cited through [1]. Bibliographic details checked against the publishers' records on 7 December 2026.*

1. H. Gharoun, N. Yazdanjue, M. S. Khorshidi, F. Chen and A. H. Gandomi, "Leveraging neural networks and calibration measures for confident feature selection," IEEE Trans. Emerg. Topics Comput. Intell., vol. 9, no. 3, pp. 2179–2193, Jun. 2025, doi: 10.1109/TETCI.2025.3535659.
2. I. Abedeen et al., "FracAtlas: A dataset for fracture classification, localization and segmentation of musculoskeletal radiographs," Scientific Data, vol. 10, 2023, doi: 10.1038/s41597-023-02432-4.
3. M. B. Kursa and W. R. Rudnicki, "Feature selection with the Boruta package," J. Stat. Softw., vol. 36, no. 11, pp. 1–13, 2010, doi: 10.18637/jss.v036.i11.
4. I. Guyon, J. Weston, S. Barnhill and V. Vapnik, "Gene selection for cancer classification using support vector machines," Machine Learning, vol. 46, pp. 389–422, 2002, doi: 10.1023/A:1012487302797.
5. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. 34th Int. Conf. Machine Learning (ICML), PMLR vol. 70, pp. 1321–1330, 2017.
6. M. P. Naeini, G. F. Cooper and M. Hauskrecht, "Obtaining well calibrated probabilities using Bayesian binning," in Proc. AAAI Conf. Artificial Intelligence, vol. 29, no. 1, pp. 2901–2907, 2015, doi: 10.1609/aaai.v29i1.9602.
7. Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie, "A ConvNet for the 2020s," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), pp. 11976–11986, 2022, doi: 10.1109/CVPR52688.2022.01167.
8. C. Ambroise and G. J. McLachlan, "Selection bias in gene extraction on the basis of microarray gene-expression data," Proc. Natl. Acad. Sci. USA, vol. 99, no. 10, pp. 6562–6566, 2002, doi: 10.1073/pnas.102102699.
9. M. Oquab et al., "DINOv2: Learning robust visual features without supervision," Trans. Machine Learning Research (TMLR), 2024.
