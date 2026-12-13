# v2: `fracatlas-better-model`, CPU run: motivation and plan

This is the second version of the same notebook as v1, run without a GPU. The plan comes from the notebook's own header and CONFIG cell (`scripts\build_better.py`), written before v1 ran. The success criteria were not written down as such at the time; section 6 reconstructs them from the goals in that header. Output: `results\our_model\step2_selection_and_eval_better_v2\`.

## 1. Where we stood after v1

- v1 ran in 1 h 38 min on a T4 and produced 4 feature sets:
  - `dinov2_b`, frozen, 768 features;
  - `convnext_b`, frozen, 1024 features;
  - `raddino`, frozen, 768 features;
  - `ft_convnext_t`, fine-tuned with 5-fold cross-fitting, 768 features.
- **The strict check passed:** fine-tuning ConvNeXt-Tiny from scratch inside 5 evaluation splits gave **92.12%** F1.
- Nothing had been scored on the 30 evaluation splits yet, and no feature selection had been run.

## 2. Motivation

- **Which feature sets are worth the work?** Each selector takes from minutes to hours per feature set, so we needed a quick way to drop weak sets before the expensive part.
- **Does feature selection still matter once the features are good?** The paper's central claim is that NeuroBoruta's selection drives its results. In the replication, the selector barely mattered. v2 tests the same question on much stronger features.
- **Does a calibration-aware selector help?** This was the first test of UC-Boruta against NeuroBoruta, Boruta, RFE and all features.
- **Can we reach 92.29%?** v2 gives the first real F1 for our features over the 30 splits.

## 3. The rules (the same as v1)

- The same 30 evaluation splits as the replication: 70/30, stratified, `random_state = 1000 + r`.
- Feature selection only on the 70% training part of the seed-42 split, as in the replication and the paper.
- Inside each evaluation split, everything that learns (classifier, temperature, threshold) uses only that split's training part. The test part is used once, for scoring.
- The same classifier for every selection method, so differences come from the selection alone.

## 4. The plan

### Step 1: screen the feature sets

A quick AUROC check on each of the 4 feature sets. Only the top 3 (`MAX_FEATURE_SETS = 3`) go on to selection, to keep the run within its 9.5-hour budget.

### Step 2: run 5 selectors on each of the top 3

| Method | Settings | Why it is in the comparison |
|---|---|---|
| UC-Boruta | 50 rounds, 3 networks per round, α = 0.05, damage weights 0.6 Brier / 0.2 ECE / 0.2 F1, hit if above the 95th percentile of shadows | Our calibration-aware selector |
| NeuroBoruta | 100 rounds, 100 epochs, noise constants C = 3 | The paper's method, re-implemented as in the replication |
| Boruta | 100 rounds, 200 trees of depth 7, α = 0.05 | The classic baseline that NeuroBoruta extends |
| RFE | 100 trees, 5-fold CV, removing 8 features per step | A standard non-Boruta selector. Step 8 instead of 1, because 768 to 1024 features make step 1 too slow |
| All features | none | The "no selection" baseline |

### Step 3: score every selection on the 30 splits

The same classifier for every method:

- an average of 3 small networks (256 hidden units, early stopping, oversampled fractured class) and 1 logistic regression;
- temperature scaling fitted on a 20% validation slice of the training part;
- a decision threshold tuned for weighted F1 on the same slice.

Metrics: weighted F1, fractured-class F1, accuracy, AUROC, ECE (10 bins), overconfidence error and Brier score.

### Step 4: compare

- Paired Wilcoxon tests across the 30 splits, with Bonferroni correction.
- Comparison with the paper's 92.29% / ECE 0.0435 and with our replication's 85.59%.

## 5. How the run was organised

- The same notebook as v1, run with no GPU attached and with v1's output attached as input.
- Every selection and every evaluation split saved its result, so a session that hit the 9.5-hour budget could resume.
- The code was smoke-tested locally with fake features (`BETTER_SMOKE=1`) before v1 was pushed.

## 6. What counted as success

- A best single model at or above 92.29% mean F1 over 30 splits.
- An ECE below the paper's 0.0435.
- For UC-Boruta: beating NeuroBoruta and all features on F1 or Brier.
- For the main question: finding out whether any selector significantly beats all features.

## 7. What actually happened

- The run took 7 h 28 min.
- **Screen:** fine-tuned Tiny 0.935, DINOv2 0.899, ConvNeXt-Base 0.894, RAD-DINO 0.846. RAD-DINO was dropped. The chest X-ray model was the weakest for bone fractures, the opposite of what we expected.
- **Best single model:** fine-tuned Tiny + RFE, **92.29% ± 0.51**, ECE 0.019. That ties the paper on F1, with less than half its ECE.
- **All features** on fine-tuned Tiny scored 92.16%, which matches the strict check's 92.12%. So the cross-fitting was not inflating the scores.
- **Selection mattered little:** every reasonable selector landed within about 1.2 points of all features on fine-tuned Tiny. RFE's edge (+0.13) was within the noise.
- **NeuroBoruta** kept only 19 to 41 features and lost 1 to 4 points against all features.
- **UC-Boruta failed:** it kept only 3 to 20 features. On fine-tuned Tiny it kept 3 and scored 86.45%. It was significantly worse than every other method on fine-tuned Tiny and ConvNeXt-Base. This led to the bug hunt in v3.
- **Main lesson:** fine-tuning gave about +3 points over the frozen models. That was the lever, not selection.
