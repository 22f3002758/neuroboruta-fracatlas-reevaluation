# v10: `fracatlas-temperature-scaling`: motivation and plan

Built by `scripts\build_ts.py` (the notebook code is also saved as `scripts\ts_code.py`). Pushed on 27 November 2026 to Kaggle CPU; finished the same day in 2.0 hours. Results are in `results\our_model\check4_temperature_scaling\`. The upload folder is `kaggle_push_ts`.

## 1. Where we stood after v9

- **Clean result:** 93.24% F1 on 10 fresh splits and 93.37% on 10 nested splits, with ECE about 0.015, against the paper's 0.0435.
- **Feature selection adds nothing** once tested cleanly, neither UC-Boruta nor NeuroBoruta.
- **The replication** still gives about 85% for the paper's method, even with shadows made once.

## 2. Motivation

The paper's second contribution says that low calibration error comes from a cheap calibration step (temperature scaling), not from feature selection. Every number so far included temperature scaling, so there was no direct evidence for that claim. Two questions:

1. In our pipeline, how much of the low ECE comes from temperature scaling?
2. Does temperature scaling also fix calibration on the paper's own setup (frozen EfficientNetB0 features, NeuroBoruta selection, the tuned network)? If it does, the claim holds even on their backbone, and calibration-aware selection is not needed to get low ECE.

## 3. The rules

- **The same 30 splits** as before (`random_state = 1000 + r`, 70/30).
- **All features in Part 1**, so selection plays no part and there is no selection overlap.
- **The temperature and the threshold are fitted only on validation data from the training part.** The test part is used only for scoring.
- **The same ECE definition** as every earlier run: 10 equal-width bins, top-label confidence.

## 4. The plan

### Part 1: our pipeline (5 feature sets and the 5-model equal average)

| Version | Class balancing in training | Temperature | Threshold |
|---|---|---|---|
| A | yes | no | 0.5 |
| B | yes | yes | 0.5 |
| C (our pipeline) | yes | yes | tuned for F1 |
| D | no | no | 0.5 |

Comparing A with B shows what temperature scaling does on its own. D shows how well calibrated a plain head is without any balancing or scaling.

### Part 2: the paper's setup (replication v13)

- **What is reused:** all 5 frozen backbones, the NeuroBoruta and all-features selections, and the Hyperband-tuned Keras network.
- **How it is trained:** exactly as in the replication, with class weights and early stopping on the last 20% of the training part.
- **Versions:**
  - A: as the paper, with no scaling and threshold 0.5;
  - B: plus temperature scaling;
  - C: plus temperature scaling and a tuned threshold.
- **Where the temperature is fitted:** on the same 20% slice used for early stopping.

The run also records sensitivity and specificity, which the paper checklist asks for.

## 5. How the run was organised

- **Kaggle CPU,** because Part 2 needs TensorFlow, which is not installed on the local PC.
- **Inputs:** the datasets `fracatlas-better-resume` and `fracatlas-ft-big-features`, plus the replication notebook's output (v13).
- **Saving:** Part 2 saves after every fit and can resume from its own output if it reaches the 11-hour budget.
- **Testing:** a local smoke test of Part 1 (2 splits, 1 minute) passed. Part 2 could not be tested locally. Its inputs were checked against the saved replication files.

## 6. What counts as success

- **Part 1:** ECE in version A is clearly higher than in B. That would show the low ECE comes from temperature scaling.
- **Part 2:** version B on EfficientNetB0 + NeuroBoruta has ECE well below the paper's 0.0435. That would show a cheap calibration step beats calibration-aware selection on the paper's own setup.

## 7. What actually happened

The run finished in 2.0 hours with all 30 splits for every model and version. Files: `results\our_model\check4_temperature_scaling\ts\` (`part1_summary.csv`, `part2_summary.csv`, and the per-split `_runs` files). Tests below are paired Wilcoxon tests over the 30 splits.

### Part 1: our pipeline

| Model | ECE, A (no scaling) | ECE, B (temperature) | ECE, D (no balancing) | F1, B | F1, C (tuned threshold) | F1, D |
|---|---|---|---|---|---|---|
| ConvNeXt-B (frozen) | 0.0362 | 0.0195 | 0.0273 | 89.41 | 89.26 | 89.45 |
| DINOv2 (frozen) | 0.0338 | 0.0193 | 0.0253 | 89.12 | 89.16 | 89.06 |
| ConvNeXt-Small (fine-tuned) | 0.0321 | 0.0234 | 0.0272 | 92.12 | 92.42 | 93.13 |
| ConvNeXt-Tiny (fine-tuned) | 0.0330 | 0.0203 | 0.0260 | 91.84 | 92.15 | 92.66 |
| ConvNeXt-Tiny-512 (fine-tuned) | 0.0286 | 0.0199 | 0.0210 | 91.92 | 92.11 | 92.92 |
| **5-model average** | **0.0192** | **0.0138** | **0.0171** | **93.19** | **93.10** | **93.28** |

- **Temperature scaling lowers ECE on every model** (p below 0.001 on all six). The drop is 0.009 to 0.017 on single models, and 0.005 on the ensemble.
- **It does not change F1 at threshold 0.5,** as expected: it only stretches or shrinks the probabilities around 0.5.
- **Most of the ensemble's low ECE does not come from temperature scaling.** Without any scaling, the 5-model average already has ECE 0.019 (0.017 without class balancing), below the paper's 0.0435 on all 30 splits. Averaging five heads does most of the work; temperature scaling takes it from 0.019 to 0.014.
- **Class balancing costs F1 on the fine-tuned models.** Without it (D), single fine-tuned models gain 0.8 to 1.0 F1 points over B (p below 0.001), with lower Brier, at the price of lower sensitivity. On the 5-model average the difference is small and not significant (93.28 against 93.19, p = 0.16).
- **The tuned threshold barely matters in our pipeline:** +0.2 to +0.3 points on fine-tuned single models, −0.07 on the ensemble (not significant).

### Part 2: the paper's setup

Version A reproduces the replication: EfficientNetB0 + NeuroBoruta gives 84.73% F1 and ECE 0.0424 (v13: 84.77% and 0.0421).

| Backbone | Method | ECE, A (as the paper) | ECE, B (temperature) | Splits below 0.0435, A → B | F1, A | F1, C (tuned threshold) | Sensitivity, A → C |
|---|---|---|---|---|---|---|---|
| EfficientNetB0 | NeuroBoruta | 0.0424 | 0.0208 | 15 → 30 | 84.73 | 85.93 | 0.66 → 0.52 |
| EfficientNetB0 | All features | 0.0464 | 0.0258 | 14 → 27 | 84.06 | 85.42 | 0.65 → 0.50 |
| DenseNet121 | NeuroBoruta | 0.0416 | 0.0214 | 19 → 30 | 84.30 | 85.77 | 0.67 → 0.51 |
| DenseNet121 | All features | 0.0440 | 0.0227 | 15 → 29 | 84.41 | 85.76 | 0.65 → 0.53 |
| InceptionResNetV2 | NeuroBoruta | 0.0465 | 0.0219 | 13 → 30 | 83.74 | 85.51 | 0.64 → 0.49 |
| InceptionResNetV2 | All features | 0.0445 | 0.0301 | 15 → 28 | 83.20 | 85.07 | 0.63 → 0.49 |
| BiT | NeuroBoruta | 0.0446 | 0.0254 | 15 → 27 | 84.26 | 86.19 | 0.67 → 0.50 |
| BiT | All features | 0.0369 | 0.0212 | 20 → 30 | 85.56 | 86.67 | 0.65 → 0.52 |
| ViT | NeuroBoruta | 0.0400 | 0.0253 | 20 → 30 | 84.08 | 85.71 | 0.65 → 0.50 |
| ViT | All features | 0.0446 | 0.0235 | 17 → 30 | 85.37 | 86.03 | 0.60 → 0.51 |

- **Temperature scaling roughly halves ECE on the paper's own setup,** on every backbone and both methods (drops of 0.015 to 0.025, all p below 0.002).
- **On EfficientNetB0 + NeuroBoruta, the paper's best setup, ECE goes from 0.0424 to 0.0208,** below the paper's 0.0435 on all 30 splits (against 15 of 30 without it).
- **The selector matters much less than the scaling.** The ECE gap between NeuroBoruta and all features is at most 0.008 in either version, while temperature scaling moves ECE by 0.015 to 0.025. After scaling, NeuroBoruta has slightly lower ECE than all features on EfficientNetB0 (−0.005, p = 0.03, not significant after Bonferroni over 5 backbones) and InceptionResNetV2 (−0.008, p below 0.01). On the other three there is no significant difference.
- **The tuned threshold raises weighted F1 by 0.7 to 1.9 points here, but only by finding fewer fractures:** sensitivity falls from about 0.65 to about 0.50, while specificity rises from about 0.88 to about 0.94. Weighted F1 rewards this because about four in five images have no fracture. Even so, the best is 86.7%, far from the reported 92.29%.

### Both success criteria were met

- **Part 1:** ECE in A is clearly higher than in B on every model.
- **Part 2:** version B on EfficientNetB0 + NeuroBoruta has ECE 0.0208, half the paper's 0.0435.

### What this changes in the paper

- **Contribution 2 needs rewording.** "Temperature scaling gives the low ECE" is only half true in our pipeline, because the 5-model average is already at 0.019 without it. Better: "Calibration is cheap. An average of simple heads already reaches ECE 0.019, and temperature scaling lowers it to 0.014. On the paper's own setup, temperature scaling halves ECE (0.042 to 0.021), far more than the choice of selector changes it."
- **Sensitivity and specificity** are now available for every model, as the checklist asks.
- **A warning to add:** weighted F1 can be raised by lowering sensitivity. Report sensitivity next to F1 for any tuned threshold.
