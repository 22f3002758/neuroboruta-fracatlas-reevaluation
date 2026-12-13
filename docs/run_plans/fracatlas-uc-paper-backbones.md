# v11: `fracatlas-uc-paper-backbones`: motivation and plan

Built by `scripts\build_uc_paper.py`. The notebook code is also saved as `scripts\uc_paper_code.py`. It reuses the tested UC-Boruta and classifier code from `scripts\uc_fix.py`, and the replication's Keras code from `scripts\build_nb.py`. It was pushed on 27 November 2026 to Kaggle CPU and finished the same day in 9.2 hours. Results are in `results\replication\uc_paper_backbones\`. The upload folder is `kaggle_push_uc_paper`.

## 1. Where we stood

- **UC-Boruta beat NeuroBoruta on modern backbones** (v3), by 1.3 to 4.2 F1 points, significant on all 3 feature sets, including the two frozen ones (DINOv2 and ConvNeXt-Base).
- **We had never run UC-Boruta on the paper's own backbones:** EfficientNetB0, DenseNet121, InceptionResNetV2, BiT and ViT.
- **On those backbones, NeuroBoruta does not over-prune much.** It keeps 86 to 120 of 256 features, and in the replication it is within about 1 point of Boruta and all features.

## 2. Motivation

- **A reviewer can say:** "You beat NeuroBoruta on your features, but not in the setup it was designed for." This run gives a like-for-like table on the paper's own backbones.
- **The outcome is not obvious.** On the modern backbones, UC-Boruta's advantage came mainly from NeuroBoruta keeping too few features. That may not happen here.
- **It is cheap:** CPU only, using features and selections we already have.

## 3. The rules

- **The features are the replication's (v13):** 256 per image, from each frozen backbone.
- **The other selections are reused unchanged:**
  - NeuroBoruta, Boruta, RFE and all features from v13;
  - NeuroBoruta with shadows made once, from `fracatlas-nb-fixed-shadows`.
- **UC-Boruta (p95, fixed) uses the same protocol as every other selector:** the 70% training part of the seed-42 split.
- **The same 30 evaluation splits** (`random_state = 1000 + r`) and seeds (`42 + r`) as the replication, so every comparison is paired run by run.

## 4. The plan

| Part | What | Classifier |
|---|---|---|
| 1 | UC-Boruta on each of the 5 backbones. The run also records the features the test accepted, for an "accepted only" version | none |
| 2 | All 7 selections scored on the 30 splits: UC-Boruta, UC-Boruta accepted only, NeuroBoruta, NeuroBoruta with shadows made once, Boruta, RFE, all features | Our calibrated head, the same for every method |
| 3 | UC-Boruta scored with the paper's classifier, then compared with the replication's own runs on the same splits | Hyperband-tuned Keras network, trained exactly as in the replication |

- **Part 2 is the fair comparison:** one classifier for all methods, so the differences come from the selection alone.
- **Part 3 is the faithful comparison:** the paper's full pipeline, with only the selector swapped.
- **Tests:** paired Wilcoxon tests of UC-Boruta against each other method, Bonferroni corrected, on F1, ECE and Brier.

## 5. How the run was organised

- **Kaggle CPU, with internet on,** so `keras-tuner` can be installed, as in the replication.
- **Inputs:** the outputs of `fracatlas-neuroboruta-replication` (v13) and `fracatlas-nb-fixed-shadows`.
- **Saving:** the run saves after every selection and every Keras fit, and resumes from its own output if it reaches the 11-hour budget.
- **Testing:**
  - A local smoke test of Parts 1 and 2 passed (2 backbones, 2 rounds, 2 splits).
  - Part 3 could not be tested locally, because TensorFlow is not installed.

## 6. What counts as success

There is no outcome we are hoping for. The run answers a question, and each result has a sentence ready for the paper:

- **UC-Boruta beats NeuroBoruta:** it does so on both modern and the paper's own backbones.
- **They tie:** on the paper's backbones every selector is within noise of using all features.
- **UC-Boruta loses:** we report it, and any claim about UC-Boruta gets weaker.

## 7. What actually happened

The run finished on 27 November 2026 in 9.2 hours, with all three parts complete (30 splits each). Files: `results\replication\uc_paper_backbones\uc_paper\`. Tests are paired Wilcoxon tests over the 30 splits, Bonferroni corrected over the comparisons for each backbone. The ViT "shadows once" selection has 7 runs only, as in `fixed_shadows`.

### Part 1: features kept

| Backbone | UC-Boruta | UC-Boruta, accepted only | NeuroBoruta | NeuroBoruta, shadows once | Boruta | RFE |
|---|---|---|---|---|---|---|
| EfficientNetB0 | 171 | 68 | 113 | 86 | 248 | 20 |
| DenseNet121 | 168 | 69 | 91 | 89 | 248 | 37 |
| InceptionResNetV2 | 165 | 81 | 111 | 89 | 241 | 32 |
| BiT | 181 | 93 | 120 | 100 | 250 | 65 |
| ViT | 160 | 92 | 104 | 98 | 252 | 32 |

UC-Boruta rejected no feature on any backbone, the same weakness as on the modern features (section 6 of `uc-boruta-maths.md`).

### Part 2: the fair comparison (our calibrated head for every method), F1 %

| Backbone | UC-Boruta | NeuroBoruta | Boruta | All features | RFE |
|---|---|---|---|---|---|
| EfficientNetB0 | 86.90 | 86.73 | 86.80 | 86.92 | 83.69 |
| DenseNet121 | 86.92 | 86.67 | 86.66 | 86.87 | 84.28 |
| InceptionResNetV2 | 86.54 | 86.30 | 86.46 | 86.32 | 83.89 |
| BiT | 87.63 | 87.60 | 87.21 | 87.31 | 85.73 |
| ViT | 86.67 | 86.47 | 86.86 | 86.85 | 84.66 |

- **UC-Boruta against NeuroBoruta:** +0.03 to +0.25 F1 points, not significant on any backbone. Brier is significantly better on DenseNet121 and InceptionResNetV2, by 0.002 to 0.003.
- **UC-Boruta against all features:** −0.18 to +0.32 points, not significant anywhere.
- **Every method except RFE is within 0.5 points of the others** on each backbone. RFE is 2 to 3 points worse everywhere (p below 0.001).
- **ECE is about 0.02 for every method,** because the head is temperature scaled.
- **Accepted only is worse than UC-Boruta's full selection** on 4 of 5 backbones (−0.56 to −0.79 F1 points, p below 0.02), and its Brier is worse on all 5.

### Part 3: the faithful comparison (the paper's tuned Keras network), F1 %

| Backbone | UC-Boruta | NeuroBoruta | Boruta | All features |
|---|---|---|---|---|
| EfficientNetB0 | 84.37 | 84.77 | 84.27 | 83.83 |
| DenseNet121 | 84.74 | 84.66 | 85.07 | 84.35 |
| InceptionResNetV2 | 83.80 | 83.74 | 84.62 | 83.20 |
| BiT | 85.62 | 84.31 | 84.84 | 85.59 |
| ViT | 84.78 | 83.45 | 83.69 | 85.25 |

- **UC-Boruta against NeuroBoruta:** significantly better on BiT (+1.32 points, p = 0.0001). Also +1.33 on ViT, not significant (p = 0.11). Within ±0.4 points on the other three, including EfficientNetB0, the paper's best (−0.39, p = 1).
- **UC-Boruta against all features:** not significant on any backbone.
- **ECE:** 0.037 to 0.047 for every selector except RFE (about 0.05), with no significant difference between UC-Boruta and NeuroBoruta. Without temperature scaling the Keras network stays near the paper's 0.0435 whatever the selector.

### The classifier matters more than the selector

On the same features and splits, our calibrated head beats the paper's Keras network on every backbone and method:

| Backbone | All features: head − Keras | NeuroBoruta: head − Keras | ECE, head against Keras (all features) |
|---|---|---|---|
| EfficientNetB0 | +3.09 | +1.96 | 0.021 against 0.045 |
| DenseNet121 | +2.52 | +2.01 | 0.021 against 0.044 |
| InceptionResNetV2 | +3.12 | +2.56 | 0.018 against 0.045 |
| BiT | +1.72 | +3.30 | 0.021 against 0.038 |
| ViT | +1.60 | +3.02 | 0.021 against 0.043 |

All differences have p below 0.000001. Swapping the classifier gains 1.6 to 3.3 points and halves ECE. Swapping the selector changes F1 by under 0.5 points with our head, and by under 1.4 with Keras. Even the best case, 87.6%, is still about 5 points below the reported 92.29%.

### Selection time

Four selections ran in parallel on Kaggle's 4 CPUs, at about 30 s per round (28.7 to 29.2 min each). ViT ran alone afterwards at about 7 s per round (5.8 min in all). NeuroBoruta in the replication ran alone at 20 to 31 s per round for 100 rounds (33 to 52 min). Added to the cost table in section 9 of `uc-boruta-maths.md`.

### What this means for the paper

- **Against the reviewer's question:** on the paper's own backbones and with its own classifier, UC-Boruta matches NeuroBoruta on 4 backbones and beats it on BiT. It never loses significantly. So UC-Boruta is at least as good as NeuroBoruta in both settings, but it is not better than using all features.
- **This supports the main finding:** on frozen embeddings, the choice of selector hardly matters, while the classifier and calibration step matter a lot.
- **A new point for the replication section:** part of the gap to the paper is the classifier. A simple calibrated head on the same frozen features gives 86.3 to 87.6%, against 83.2 to 85.6% with the tuned Keras network.
