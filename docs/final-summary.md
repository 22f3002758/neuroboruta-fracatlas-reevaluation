# Final Summary: Replicating and Beating NeuroBoruta on FracAtlas

*21 November 2026*

---

## 1. In one paragraph

The NeuroBoruta paper (Gharoun et al., IEEE TETCI 2025) claims a weighted F1 of **92.29%** (ECE 0.0435) on the FracAtlas fracture X-ray dataset. We rebuilt its experiment for all 5 of its backbones. The best we could get was **85.59%**, and NeuroBoruta was never significantly better than plain Boruta. We then built our own pipeline and tested it under the same 30-split protocol. It reaches **93.54% F1 (± 0.68)** with **ECE 0.014**. That is 1.25 points above the paper's claim, and 29 of 30 splits beat it.

---

## 1b. Update (23 November 2026): fully clean result

With UC-Boruta re-run inside each split (nested, 10 splits), the 5-model ensemble scores **93.37% ± 0.74**, against 93.65% with the original selection on the same splits. All 10 splits beat the paper's 92.29% (p = 0.0013). **93.37% is the number to quote as our clean result.** The 93.54% below includes about 0.3 points from the selection overlap. Details: section 5.10 of `better-model-report.md`.

## 1c. Update (25 November 2026): fresh splits and fixed-shadows replication

- **On 10 new, untouched splits** (seeds 2000 to 2009), the clean pipeline (nested UC-Boruta) scores **93.24% ± 0.40**. All 10 splits are above 92.29% (p = 0.00002), and ECE is below the paper's on every split. The result does not depend on the splits we developed on.
- **Inside the ensemble, UC-Boruta adds nothing once nested:** all features score 93.25%. The gain over the paper comes from fine-tuning and ensembling, not from feature selection.
- **Replication:** rerunning NeuroBoruta with shadows made once, as in the paper's Algorithm 2, changed it by less than 1 point on every backbone (EfficientNetB0 84.59% against 84.77%). The replication gap is not caused by that deviation.
- Details: section 5.11 of `better-model-report.md` and section 11 of `replication-report.md`.

## 1d. Update (29 November 2026): calibration, paper backbones and figures

- **Temperature scaling:** on the paper's own setup (EfficientNetB0 + NeuroBoruta) it halves ECE, from 0.0424 to 0.0208, below 0.0435 on all 30 splits. In our pipeline, the 5-model average is already at 0.019 without it; scaling takes it to 0.014.
- **UC-Boruta on the paper's 5 backbones:** it matches NeuroBoruta on 4, beats it on BiT (+1.32 F1 points with the paper's network, p = 0.0001), and does not beat all features anywhere.
- **The classifier matters more than the selector:** on the same frozen features, our calibrated head beats the paper's Keras network by 1.6 to 3.3 points.
- **Sensitivity:** our 5-model average finds 76.4% of fractures, the paper's setup 65.8% (95% intervals 73.4 to 79.6 and 63.1 to 68.8). We still miss about 1 fracture in 4.
- **Figures** for the paper are in `2_reports\figures\`.
- Details: sections 5.12 of `better-model-report.md`, 12 of `replication-report.md`, and the files in `run_plans\`.

## 2. Headline numbers

| | F1 % (weighted) | Fractured-class F1 % | AUROC | ECE |
|---|---|---|---|---|
| **Our best model** | **93.54 ± 0.68** | **81.0** | **0.950** | **0.014** |
| Paper's claimed best (NeuroBoruta + EfficientNetB0) | 92.29 | not reported | not reported | 0.044 |
| Paper's method, as we reproduced it (best of 5 backbones) | 85.59 | n/a | n/a | 0.038 |

**Against the paper's claim:**
- **F1:** +1.25 points. 29 of 30 splits score above 92.29% (range 91.96–94.80%). A one-sample t-test gives p = 7 × 10⁻¹¹.
- **Calibration:** about 3× better (ECE 0.014 vs 0.044).

**Against the paper's method as we reproduced it:** +7.95 points.

---

## 3. What our model is

We did not invent a new network. Like the paper, we use pretrained image backbones. Our contribution is how they are trained, how features are selected and how the outputs are combined.

1. **Five feature extractors:**

   | Backbone | How we used it | Image size |
   |---|---|---|
   | ConvNeXt-Small | fine-tuned | 384 |
   | ConvNeXt-Tiny | fine-tuned | 512 |
   | ConvNeXt-Tiny | fine-tuned | 384 |
   | DINOv2 ViT-Base | frozen | 448 |
   | ConvNeXt-Base (ImageNet-22k) | frozen | 384 |

2. **Cross-fitted fine-tuning:** each image's features come from a model that never saw that image during training (5 folds).
3. **UC-Boruta (our selector):**
   - It is a Boruta-style method that scores features by how much the Brier score, ECE and F1 get worse when each feature is shuffled.
   - It uses the corrected binomial test, where chance is p0 = 1 − percentile/100.
   - Features kept: 346, 86, 213, 257 and 324 in the order of the table above, 1226 in total.
4. **The same calibrated head on every feature set:**
   - 3 small MLPs plus a logistic regression;
   - temperature scaling;
   - an F1-tuned threshold.

   The head is fitted only on a validation slice of each training part.
5. **Ensemble:** a plain **equal average** of the 5 heads' calibrated logits, then re-calibrated. No weights were tuned.

---

## 4. How we got there

| Step | F1 % | What changed |
|---|---|---|
| Paper's method, reproduced | 85.59 | Frozen old backbones and NeuroBoruta |
| Fine-tuned ConvNeXt-Tiny + RFE | 92.29 | Fine-tuning (about +6.7) |
| + fixed UC-Boruta | 92.41 | Better feature selection |
| 3-model UC ensemble (ft-Tiny, DINOv2, ConvNeXt-B) | 92.96 | Ensembling the selected features |
| **5-model UC ensemble (+ ConvNeXt-Small, Tiny-512)** | **93.54** | Stronger fine-tuning plus more models |

---

## 5. Main findings

1. **The paper's headline could not be reproduced.**
   - Our faithful rebuild topped out at 85.59%, more than 6.7 points below the claim.
   - NeuroBoruta was not significantly better than plain Boruta on any backbone.
2. **Fine-tuning is the biggest win.**
   - A fine-tuned ConvNeXt-Tiny beats every frozen backbone by about 3 points.
   - It beats the paper's reproduced backbones by about 6.7 points.
3. **Feature selection helps, if it is done right.**
   - The fixed UC-Boruta has the highest F1 of the selectors on our 3 modern feature sets. On ConvNeXt-Tiny its lead over RFE is not significant, and on the paper's backbones it mostly ties with NeuroBoruta.
   - It significantly beats NeuroBoruta (+1.3 to +4.2 F1) and Boruta (+0.4 to +0.7 F1).
   - In the final ensemble it adds +0.45 F1 over using all features (p < 0.0001).
4. **NeuroBoruta selects too few features.** It kept 19–41 features and lost 1–4 points against simply using all of them.
5. **Calibration is cheap.** Temperature scaling on a validation slice gives an ECE of about 0.02 or better for almost any method, better than every ECE in the paper.
6. **A domain model is not automatically better.** RAD-DINO, trained on chest X-rays, was the weakest extractor for bone fractures.

---

## 6. How trustworthy the result is

**What supports it:**
- Same protocol as the paper: 30 random 70/30 splits. Every method uses the same splits.
- Paired Wilcoxon tests with Bonferroni correction for every comparison.
- Nothing is fitted on the test part, including weights, temperature and threshold.
- **Strict leak-free check:** ConvNeXt-Small was fine-tuned from scratch on each split's training part only, on 5 splits. It scored **92.45% ± 0.69**. A single model, with no cross-fitting shortcuts, already beats 92.29%.
- **No tuned weights:** the best model is a plain equal average.
- **The ranking is stable:** the top 5 of the 14 ensembles we compared are all within 93.3–93.5%.

**Limitations:**
- **Selection overlap:** UC-Boruta selected features on the 70% part of one fixed split (seed 42), which overlaps the evaluation splits. The paper and our replication used the same protocol, and every method shares it, but a fully nested selection would be cleaner.
- **Strict ensemble check (done 21 Nov):** with every model re-trained inside each of 5 splits, the ensemble scores **92.88%**. That matches the cross-fitted all-features ensemble on the same splits (92.85%), so there is no leakage. The extra +0.4 from UC-Boruta on the fine-tuned features is not covered by this check, and needs nested selection.
- **Weighted F1 flatters the majority class:** only 17.6% of images are fractured. Fractured-class F1 is 81.0%, and it should be reported alongside weighted F1.
- **Best of 14:** we report the best of 14 ensembles. All of the top ones beat the paper, so this choice does not drive the conclusion.
- **The comparison may not be like for like:** we could not reproduce how the paper reached 92.29%.

---

## 7. Compute used

| Run | Hardware | Time |
|---|---|---|
| Replication (5 backbones) | Kaggle | see `replication-report.md` |
| Feature extraction + Tiny fine-tuning (v1) | Kaggle GPU | 1 h 38 min |
| Selection + evaluation (v2) | Kaggle CPU | 7 h 28 min |
| UC-Boruta fix | Kaggle CPU | 3.4 h |
| 3-model UC ensemble | Kaggle CPU | 20 min |
| Bigger fine-tuning (Small, Tiny-512, strict check) | Kaggle GPU | 4.3 h |
| UC-Boruta on new sets + 5-model ensemble | Kaggle CPU | 1.3 h |

---

## 8. Suggested next steps

1. **Contact the authors:**
   - Share the replication result (85.59%) and ask for their exact code, splits and preprocessing.
   - Mention that we reach 93.54% with a different pipeline.
2. **Optional extra checks**, to harden the result before publishing:
   - a strict from-scratch check of the full ensemble on a few splits (GPU);
   - fully nested UC-Boruta, re-selecting features inside each split (CPU).
3. **Write up:** turn the replication and better-model reports into a short paper or technical note.

---

## 9. Where everything is

| What | Where |
|---|---|
| Replication report | `F:\Arup_research\2_reports\replication-report.md` |
| Better-model report (full details) | `F:\Arup_research\2_reports\better-model-report.md` |
| Final ensemble results | `F:\Arup_research\results\our_model\step7_final_ensemble_5_models_ens5_v2\ens5\` (`ens5_summary.csv`, `ens5_tests.csv`, `ens5_runs.csv`) |
| Selected features (all 5 sets) | `ens5_v2\ens5\uc_p95_selected_all5.json` |
| Bigger fine-tuning output | `F:\Arup_research\results\our_model\step6_bigger_finetune_ft_big_v1\ft_big\` |
| UC-Boruta fix output | `F:\Arup_research\results\our_model\step4_uc_boruta_fix_uc_fix_v1\` |
| Scripts | `F:\Arup_research\scripts\` (`build_ft_big.py`, `uc_fix.py`, `build_ens5.py`, `ens5_tail.py`) |
| Kaggle notebooks (private) | `fracatlas-better-model`, `fracatlas-uc-fix`, `fracatlas-ensemble-uc`, `fracatlas-ft-big`, `fracatlas-ens5` |
