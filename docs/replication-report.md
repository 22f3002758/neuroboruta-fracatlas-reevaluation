# Replicating NeuroBoruta on FracAtlas: 5 Backbones

*Report date: 19 November 2026*

---

## 1. Summary

The paper's main claim did **not** reproduce. When we followed the paper's description on all 5 backbones, NeuroBoruta was not better than plain Boruta or than simply using all 256 features.

- **What we did:** re-ran the paper's FracAtlas experiment from scratch on Kaggle. That covered 5 backbones, 4 feature selection methods and 30 repeated train/test splits each, so 600 evaluated models in total.
- **Main result:** NeuroBoruta had the best F1 on only 1 of 5 backbones (EfficientNetB0, by 0.5 points). In the paper it is best on all 5.
- **Significance:** NeuroBoruta was never significantly better than Boruta. On BiT and ViT, using all features was significantly *better* than NeuroBoruta.
- **Scores:** our F1 was about 7–9 points lower than the paper's on 4 of 5 backbones, for every method. Our calibration error (ECE) was close to, or lower than, the paper's.
- **What did reproduce:** RFE was the weakest selector on every backbone in our runs, and on 4 of 5 backbones in the paper (not DenseNet121).

---

## 2. The paper and its claim

The paper says NeuroBoruta picks features that make a model both more accurate and more confident (better calibrated) than Boruta or RFE.

- **Paper:** Gharoun et al., *Leveraging Neural Networks and Calibration Measures for Confident Feature Selection*, IEEE Transactions on Emerging Topics in Computational Intelligence, 9(3), June 2025. DOI 10.1109/TETCI.2025.3535659.
- **NeuroBoruta in one line:** Boruta, with three changes. It uses a small neural network instead of a random forest, makes "shadow" copies of the features with added noise, and counts a feature as useful when removing it worsens F1, Brier score or ECE.
- **Dataset:** FracAtlas, 4,083 X-ray images labelled *fractured* or *not fractured*. Only about 18% show a fracture.
- **Backbones:** 5 pre-trained image networks turn each X-ray into 256 numbers (features): InceptionResNetV2, DenseNet121, EfficientNetB0, BiT and ViT.
- **Compared methods:** NeuroBoruta, Boruta, RFE (recursive feature elimination) and all 256 features with no selection.
- **What the paper reports:** NeuroBoruta has the best F1 on all 5 backbones (about 92% on four of them, 84.4% on ViT), with low calibration error. Its wins are statistically significant in almost every comparison.

---

## 3. What we did

We followed the paper's description step by step, filling gaps with standard choices. Each backbone went through the same six steps.

1. **Get the data.** We downloaded FracAtlas from its official figshare page (article 22363012) and checked the file. We found 4,083 images: 719 fractured and 3,364 not. The paper says 713 and 3,366.
2. **Turn images into features.** Each X-ray went through a frozen pre-trained backbone, then a pooling layer and a Dense(256) layer, giving 256 numbers per image. These layers match the paper's parameter counts (Table I). We did **not** train the Dense layer, because the paper doesn't say it was trained.
3. **Select features.** We ran all four methods on the 70% training part only.
   - **NeuroBoruta:** a 64-8 neural network, noise strength C = 3, hits counted on F1, Brier or ECE.
   - **Boruta:** a 200-tree random forest, with a feature kept if it ever beat the best shadow feature (the "one-hit" rule from the paper's description).
   - **RFE:** a 100-tree random forest, 5-fold cross-validation, removing one feature at a time.
   - **All features:** all 256 features, no selection.
4. **Tune the classifier.** Keras Tuner (Hyperband) chose a small neural network (1 to 4 layers, 16 to 1,024 units each) for each method, as in the paper.
5. **Evaluate 30 times.** We made 30 different random 70/30 splits. On each split we trained the chosen network for up to 1,000 rounds with early stopping, then measured F1, ECE, OE and Brier score on the 30% test part.
6. **Test for significance.** We compared each pair of methods with a Wilcoxon signed-rank test, multiplying the p-values by 6 (Bonferroni correction), as in the paper.

Everything ran in one Kaggle notebook. It saved its progress after every step, so a stopped session could pick up where it left off.

---

## 4. How the runs went

The full run took 5 Kaggle sessions over 3 days (17 to 19 November 2026). Two crashed and one failed at the start, and each problem was fixed before the next try.

| Version | Date | Hardware | What happened | Fix for the next try |
|---|---|---|---|---|
| v7 | 17 Nov | GPU | Ran out of memory after 6.2 h, at BiT evaluation run 12 | Free memory after each model. Save results to a private Kaggle dataset. |
| v8 | 17–18 Nov | GPU | Couldn't find the saved results, so started from scratch. Crashed after 5.4 h. | Search all inputs for saved results. Turn off XLA compiling. |
| v9 | 18 Nov | GPU | Finished BiT and ViT. Hit Kaggle's 12 h limit during DenseNet121 tuning. | Lowered the time budget to 9.5 h |
| v10 | 18 Nov | GPU | Failed in the first minute: figshare refused the download (error 403) | Skip the download when all features are already saved |
| v11 | 18 Nov | GPU | Stopped by hand after 1.5 h to save GPU hours | Moved to CPU. The remaining work doesn't need a GPU. |
| v12 | 18–19 Nov | CPU | Finished DenseNet121, did most of EfficientNetB0, stopped at the 9.5 h budget | None needed |
| v13 | 19 Nov | CPU | Finished EfficientNetB0 and all of InceptionResNetV2 in 5.9 h. Built the final tables and figure. | None needed |

About 25 GPU hours and 16 CPU hours were used. Moving to the CPU made no difference to speed, because the small networks and random forests barely use a GPU.

---

## 5. Results for each backbone

Values are the **average of 30 runs**. Format: **ours / paper**. Bold marks our best F1 for that backbone.

### F1 score (%), higher is better

| Backbone | NeuroBoruta | Boruta | RFE | All features |
|---|---|---|---|---|
| BiT | 84.3 / 91.9 | 84.8 / 89.9 | 83.3 / 85.6 | **85.6** / 88.8 |
| ViT | 83.5 / 84.4 | 83.7 / 82.1 | 82.7 / 81.2 | **85.3** / 73.3 |
| DenseNet121 | 84.7 / 92.1 | **85.1** / 87.5 | 81.2 / 90.5 | 84.4 / 92.1 |
| EfficientNetB0 | **84.8** / 92.3 | 84.3 / 91.7 | 80.6 / 88.8 | 83.8 / 91.8 |
| InceptionResNetV2 | 83.7 / 92.1 | **84.6** / 90.2 | 81.2 / 88.7 | 83.2 / 91.4 |

Our run-to-run spread (standard deviation) was about 1.3–2.9 F1 points.

### Calibration error (ECE), lower is better

| Backbone | NeuroBoruta | Boruta | RFE | All features |
|---|---|---|---|---|
| BiT | 0.041 / 0.044 | 0.046 / 0.055 | 0.048 / 0.073 | 0.038 / 0.058 |
| ViT | 0.039 / 0.052 | 0.039 / 0.057 | 0.046 / 0.067 | 0.043 / 0.088 |
| DenseNet121 | 0.044 / 0.042 | 0.048 / 0.065 | 0.050 / 0.049 | 0.044 / 0.044 |
| EfficientNetB0 | 0.042 / 0.044 | 0.043 / 0.043 | 0.051 / 0.056 | 0.045 / 0.045 |
| InceptionResNetV2 | 0.047 / 0.041 | 0.038 / 0.050 | 0.048 / 0.057 | 0.045 / 0.045 |

OE (overconfidence error) followed the same pattern as ECE. The full values are in `table3_comparison.csv`.

### Number of features kept (out of 256)

| Backbone | NeuroBoruta | Boruta | RFE |
|---|---|---|---|
| BiT | 120 / 136 | 250 / 54 | 65 / 12 |
| ViT | 104 / 108 | 252 / 82 | 32 / 9 |
| DenseNet121 | 91 / 142 | 248 / 50 | 37 / 17 |
| EfficientNetB0 | 113 / 163 | 248 / 63 | 20 / 16 |
| InceptionResNetV2 | 111 / 146 | 241 / 46 | 32 / 19 |

---

## 6. Statistical tests

A difference counts as **significant** when its adjusted p-value is below 0.05.

| Comparison | Paper: F1 difference significant on | Ours: F1 difference significant on |
|---|---|---|
| NeuroBoruta vs Boruta | 5 of 5 backbones | **0 of 5** |
| NeuroBoruta vs RFE | 5 of 5 | 4 of 5 (not ViT), NeuroBoruta better |
| NeuroBoruta vs All features | 4 of 5 | 2 of 5 (BiT, ViT), but **All features better** |
| Boruta vs RFE | 4 of 5 | 4 of 5 |
| RFE vs All features | 5 of 5 | 5 of 5 |

**Calibration:** the paper finds most ECE and OE differences significant. In our runs **no** ECE difference was significant, and only one OE difference was (BiT, NeuroBoruta vs RFE). So the calibration benefit the paper reports was too small to detect in our runs.

Overall, our significance results agreed with the paper on only 30 of the 90 comparisons (30 pairs × 3 metrics): 19 of 30 for F1, 6 of 30 for ECE and 5 of 30 for OE. Most F1 agreements involve RFE being worse.

---

## 7. What reproduced and what did not

**Reproduced**
- RFE is the weakest method on every backbone in our runs. In the paper it is the weakest selector on 4 of 5.
- NeuroBoruta keeps a similar number of features to the paper on BiT and ViT.
- Calibration error values are in the same range as the paper's.

**Did not reproduce**
- NeuroBoruta being the best method. It was best on only 1 of 5 backbones.
- NeuroBoruta being significantly better than Boruta. It never was.
- The F1 level of about 92%. We got about 84–85%.
- Boruta keeping 46–82 features. Ours kept 241–252.
- The paper's ViT all-features score of 73.3%. We got 85.3%.

**Likely reasons**
1. **The Dense(256) layer may have been trained.** We left it untrained (random), which loses information for every method. If the authors trained it on the labels, especially on all images including the test images (data leakage), that could explain the 7–9 point gap.
2. **Boruta was set up differently.** Standard BorutaPy uses a statistical test over many rounds and keeps far fewer features than the one-hit rule.
3. **Details the paper doesn't give:** how F1 was averaged, image pre-processing, the optimiser and its settings. These usually change results by a little, not by 8 points.

---

## 8. Limitations of our replication

- The paper leaves some choices unstated (Dense layer training, F1 type, Boruta settings). We used the most direct reading, but it may differ from what the authors did.
- Our image count differs slightly (719 fractured vs the paper's 713), probably because the dataset was updated.
- The ViT weights from `timm` have about 0.4 million fewer parameters than the paper reports (86.0 M vs 86.4 M).
- The tuning step (Hyperband) has some randomness, so a re-run can pick a slightly different network.
- We did not have the authors' code, so we can't confirm which difference matters most.

---

## 9. Next steps

**To explain the gap (diagnostic tests)**
- Train the Dense(256) layer on the 70% training split only (the fair version) and on all images (the leaky version). If the leaky version gives about 92%, the paper's numbers most likely come from leakage.
- Re-run Boruta with standard BorutaPy settings.
- Ask the authors for their code or extracted features.

**To build a better model than the paper claims**
1. **Better features:** fine-tune ConvNeXt or DINOv2 at 448 px on the training split only, and try X-ray-trained models such as RAD-DINO.
2. **A better selection method:** Boruta with uncertainty from a model ensemble, a proper significance test and stability selection, or learned feature gates with a calibration penalty.
3. **A better classifier and calibration:** model ensembles, TabPFN, temperature scaling and F1 threshold tuning.
4. **The same strict evaluation:** the same 30 splits and Wilcoxon tests, with nothing tuned on test data.

---

## 10. Appendix: settings, files and links

**Key settings**

| Setting | Value |
|---|---|
| Train/test split | 70/30, stratified, seeds 1000–1029 for the 30 runs |
| Feature selection seed | 42 (+ iteration number per round) |
| NeuroBoruta | 64-8 ReLU network, C = 3, hits on F1 / Brier / ECE |
| Boruta | Random forest, 200 trees, balanced class weights, one-hit rule |
| RFE | Random forest, 100 trees, 5-fold CV, step 1 |
| Tuning | Hyperband: 1–4 layers, 16–1,024 units (step 32), max 100 epochs, factor 3, validation split 0.2, patience 30 |
| Evaluation | Up to 1,000 epochs, early stopping, patience 30, best weights restored |
| Calibration metrics | ECE, OE, Brier score, 10 bins |
| Statistics | Wilcoxon signed-rank, Bonferroni × 6 |
| Software | TensorFlow 2.21, Keras 3.13, keras-tuner 1.4.8, timm (BiT, ViT) |

**Files on this computer**
- `notebooks\fracatlas-neuroboruta-replication\fracatlas-neuroboruta-replication.ipynb`: the notebook
- `results\replication\v13_final\results\table3_comparison.csv`: F1, ECE and OE, ours vs the paper
- `results\replication\v13_final\results\table4_comparison.csv`: all adjusted p-values, ours vs the paper
- `results\replication\v13_final\results\fig2_boxplots.png`: our version of Fig. 2
- `results\replication\v13_final\results\<backbone>\`: per-run results, selected features and tuned networks

**Links**
- FracAtlas on figshare: https://figshare.com/articles/dataset/The_dataset/22363012

---

## 11. Rerun with shadows made once (added 25 November 2026)

**Why:** our NeuroBoruta made new shadow features in every round (`NB_REGEN_SHADOWS = True`), while the paper's Algorithm 2 makes them once and reuses them. We reran NeuroBoruta with shadows made once and kept everything else the same. The other methods were reused from v13.

**Run:** notebook `fracatlas-nb-fixed-shadows`, Kaggle GPU, 10 h. ViT finished only 7 of its 30 evaluation runs before the time budget. Output: `results\replication\fixed_shadows\`.

| NeuroBoruta F1 % (same 30 splits) | v13 (new shadows every round) | Shadows made once | Difference | Paired Wilcoxon p | Paper |
|---|---|---|---|---|---|
| EfficientNetB0 | 84.77 | 84.59 | −0.17 | 0.63 | 92.29 |
| DenseNet121 | 84.66 | 84.02 | −0.64 | 0.10 | 92.13 |
| InceptionResNetV2 | 83.74 | 82.98 | −0.76 | 0.30 | 92.13 |
| BiT | 84.31 | 84.15 | −0.15 | 0.48 | 91.90 |
| ViT (7 runs) | 83.43 | 83.04 | −0.39 | 0.58 | 84.44 |

With shadows made once, NeuroBoruta kept 86 to 100 features, against 91 to 120 before.

**What this shows:** following Algorithm 2 exactly changes NeuroBoruta by less than 1 point, never significantly. The 7 to 8 point gap to the paper is not caused by this deviation, and all conclusions in sections 6 and 7 stand.

## 12. Temperature scaling and UC-Boruta on our replication (added 29 November 2026)

Both runs reuse the v13 features, selections and splits.

### Temperature scaling on the tuned Keras network

| Backbone | Method | ECE as the paper | ECE with temperature scaling |
|---|---|---|---|
| EfficientNetB0 | NeuroBoruta | 0.0424 | 0.0208 |
| EfficientNetB0 | All features | 0.0464 | 0.0258 |
| DenseNet121 | NeuroBoruta | 0.0416 | 0.0214 |
| DenseNet121 | All features | 0.0440 | 0.0227 |
| InceptionResNetV2 | NeuroBoruta | 0.0465 | 0.0219 |
| InceptionResNetV2 | All features | 0.0445 | 0.0301 |
| BiT | NeuroBoruta | 0.0446 | 0.0254 |
| BiT | All features | 0.0369 | 0.0212 |
| ViT | NeuroBoruta | 0.0400 | 0.0253 |
| ViT | All features | 0.0446 | 0.0235 |

Scaling does not change F1 at threshold 0.5. A threshold tuned for F1 adds 0.7 to 1.9 points, but sensitivity falls from about 0.65 to about 0.50.

### UC-Boruta and the classifier

| Backbone | Keras: NeuroBoruta | Keras: UC-Boruta | Keras: all features | Our head: all features |
|---|---|---|---|---|
| EfficientNetB0 | 84.77 | 84.37 | 83.83 | 86.92 |
| DenseNet121 | 84.66 | 84.74 | 84.35 | 86.87 |
| InceptionResNetV2 | 83.74 | 83.80 | 83.20 | 86.32 |
| BiT | 84.31 | 85.62 | 85.59 | 87.31 |
| ViT | 83.45 | 84.78 | 85.25 | 86.85 |

- Part of the gap to the paper is the classifier: a calibrated head on the same features scores 1.6 to 3.3 points higher than the tuned network. The best case, 87.6%, is still about 5 points below 92.29%.
- Full tables and tests: section 7 of `run_plans\fracatlas-uc-paper-backbones.md` and `run_plans\fracatlas-temperature-scaling.md`.
