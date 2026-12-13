# v14: `fracatlas-uc-weights`: motivation and plan

Status: built and tested locally on 7 December 2026, not pushed yet. Built by `scripts\build_uc_weights.py`; the notebook code is also saved as `scripts\uc_weights_code.py`. It reuses the UC-Boruta and head code from `scripts\uc_fix.py`. The upload folder will be `kaggle_push_uc_weights`, and results will go to `results\our_model\check6_uc_weights\`.

## 1. Where we stand

- UC-Boruta scores each column by a weighted sum of the damage to Brier score, ECE and F1 when that column is shuffled. The weights are 0.6 (Brier), 0.2 (ECE) and 0.2 (1 − F1).
- These weights were set by hand and never tuned. But they were set during development, so we cannot rule out that results on the standard 30 splits influenced them.
- With these weights, UC-Boruta beat NeuroBoruta by 1.3 to 4.2 F1 points on fine-tuned ConvNeXt-Tiny, DINOv2 and ConvNeXt-Base (v3), significantly on all three.
- The paper's limitations table says the weights were set by hand. It argues that the main finding (selection adds little) does not depend on them, which is true, since all features score the same.

## 2. Motivation

- A reviewer can ask whether 0.6/0.2/0.2 was picked because it worked. That would leak information from the test splits into the method.
- The main finding is safe either way. A biased choice would favour UC-Boruta, and UC-Boruta still does not beat using all features once nested.
- The claim at risk is contribution 4: "UC-Boruta beats NeuroBoruta and Boruta on every feature set". This run tests whether that claim holds under other weights.
- It is cheap: CPU only, on features we already have, and most of the work can be shared between weight settings (section 5).

## 3. The rules

- Change only the damage weights. Everything else is as in v3 (`fracatlas-uc-fix`): percentile 95, chance level p0 = 0.05, 50 rounds, 3 networks per round, α = 0.05, shadow noise C = 3, seed 42.
- Same selection protocol as v3: selection on the 70% training part of the seed-42 split. This is not nested. The question here is how much the weights matter, not leakage, and keeping v3's protocol lets us compare directly with v2's NeuroBoruta, Boruta and all-features runs.
- Same 30 evaluation splits (`random_state = 1000 + r`), seeds `42 + r` and the same calibrated head, so every comparison is paired split by split.
- The weights grid is fixed in this plan before the run. Nothing is added or dropped after seeing results.

## 4. The plan

### Weight settings (Brier, ECE, 1 − F1)

| Name | Brier | ECE | 1 − F1 | What it tests |
|---|---|---|---|---|
| W1 (current) | 0.6 | 0.2 | 0.2 | the setting used in the paper |
| W2 | 1 | 0 | 0 | Brier only |
| W3 | 0 | 1 | 0 | ECE only |
| W4 | 0 | 0 | 1 | F1 only, closest to classic Boruta |
| W5 | 1/3 | 1/3 | 1/3 | equal weights |
| W6 | 0.2 | 0.6 | 0.2 | ECE heavy |
| W7 | 0.2 | 0.2 | 0.6 | F1 heavy |

### Feature sets

| Part | Feature set | Features | Why |
|---|---|---|---|
| 1 | fine-tuned ConvNeXt-Tiny, DINOv2, ConvNeXt-Base | 768, 768, 1024 | the three sets behind contribution 4 |
| 2 | EfficientNetB0 (the paper's best backbone, frozen, 256 features) | 256 | checks the paper's own setup; cheap |

Part 2 needs the replication's EfficientNetB0 features and the `fracatlas-uc-paper-backbones` runs as inputs. If attaching them is awkward, Part 2 can be dropped without affecting Part 1.

### Outputs

- For each feature set and weight setting: the selected features, number kept, and the 30-split scores (F1, fractured-class F1, AUROC, ECE, OE, Brier, sensitivity, specificity).
- Overlap between selections: Jaccard index of each setting's selection against W1.
- Paired Wilcoxon tests of each UC-Boruta setting against NeuroBoruta and against all features, on F1, ECE and Brier. Bonferroni correction over 7 settings × 2 comparisons = 14 tests per feature set.
- One summary table: the range of F1 and ECE across the 7 settings for each feature set, next to NeuroBoruta and all features.

## 5. How the run is organised

### Sharing work between settings (exact, not an approximation)

The weights enter UC-Boruta only after the damage to each column has been measured. The shadows, the networks and the shuffles in a round depend only on the round's seed and on which features are still active. So settings that have the same active features in a round produce exactly the same damage values in that round.

The run keeps a group of settings that share the same active features, measures the damage once per group per round, and then applies each setting's weights separately. A group splits only when one setting rejects a feature that another keeps. UC-Boruta rejected no features on the paper's backbones, so the groups are expected to stay together for most rounds. The result is identical to running each setting on its own, and the cost is close to one selection per feature set instead of seven.

### Cost estimate

- From the cost table in `uc-boruta-maths.md`: about 55 min per 768-feature selection and 90 min for ConvNeXt-Base, running alone. EfficientNetB0 takes about 6 min.
- With sharing: about 3.5 to 5 h for Part 1 if the groups stay together. If they split early, the worst case is about 20 h, so the run saves after every round and every evaluation and resumes from its own output, as before.
- Evaluation: 7 settings × 4 sets × 30 splits of the head, about 1 to 2 h.
- Expected total: about 5 to 7 h on a Kaggle CPU session, inside the 12 h limit.

### Inputs

- `tarikasubhashhedaoo/fracatlas-better-resume` (fine-tuned Tiny, DINOv2 and ConvNeXt-Base features).
- `tarikasubhashhedaoo/fracatlas-v2-eval-runs` (NeuroBoruta, Boruta, RFE and all-features runs on the same 30 splits).
- `tarikasubhashhedaoo/fracatlas-uc-selected` (v3's UC-p95 selections, for the reproduction check).
- Part 2 only: the replication output and the `fracatlas-uc-paper-backbones` output.

### Checks before and during the run

- Reproduction check: W1 should select exactly the same features as v3's UC-p95 (`uc_p95_selected.json`), and on EfficientNetB0 the same as `fracatlas-uc-paper-backbones`. The run prints the Jaccard index for each set. All 7 settings are computed together, so stopping early would save nothing; if W1 differs, we find out why before trusting the other settings.
- A local smoke test on one feature set with 2 rounds and 2 splits, checking that the shared and separate versions give identical hits. It is small enough for the local PC.
- No internet needed; no third-party installs beyond what Kaggle's image already has.
- The notebook will not be pushed until you have read this plan and said yes.

## 6. What counts as success

There is no outcome we are hoping for. The decision rule is set now:

- Holds: UC-Boruta beats NeuroBoruta significantly (Bonferroni corrected) on all three Part 1 sets under at least 6 of the 7 settings. Contribution 4 stays, and the paper adds one sentence saying the result holds across 7 weight settings, including single-metric ones.
- Partly holds: it wins under some settings but not others. Contribution 4 is rewritten to name the settings where it wins, and the limitations table says the advantage depends on the weights.
- Does not hold: it wins only near 0.6/0.2/0.2, or not at all. Contribution 4 is dropped, and UC-Boruta is described as a corrected Boruta variant, not a better selector.

In every case the paper reports the full table. The main finding (selection adds little once nested) is unlikely to change, because it compares UC-Boruta with all features: if some other setting does better than W1, that comparison gets checked again with the best setting.

## 7. What actually happened

### Local tests (7 December 2026)

- Equivalence test (`UCW_EQUIV=1`): the shared run and 7 separate runs of the original `uc_boruta` gave identical selections for every setting, at p50 (8 features, 12 rounds) and p95 (24 features, 3 rounds). The shared run needed one damage pass per round instead of seven.
- No rejections happened in the test, so the group-splitting code was not exercised. It cannot matter in the real run. At p95 with 50 rounds, a feature with 0 hits still has probability 0.95^50 = 0.077 under chance, never below the corrected α, so UC-Boruta can never reject a feature. All 7 settings keep the same active features in every round, and the run costs about one selection per feature set.
- Smoke test (`UCW_SMOKE=1`, EfficientNetB0 and fine-tuned Tiny, 2 rounds, 2 splits): every part ran end to end in 5 minutes, including the comparison with NeuroBoruta and all features and the decision rule. Scores from 2 rounds mean nothing.

### Kaggle run

- Version 1 (7 December 2026) failed within a minute while loading inputs. On Kaggle the `fracatlas-v2-eval-runs` dataset does not keep its `v2_eval` folder, so the search for `v2_eval/<set>/eval_runs.csv` found nothing. Log kept in `results\our_model\check6_uc_weights\v1_error\`.
- Fix: search for `<set>/eval_runs.csv` and stop with a clear message unless exactly one file matches. The local smoke test passed again.
- Version 2 pushed on 7 December 2026 and finished in 3.49 h (selection 1.72 h, evaluation 1.77 h). Results: `results\our_model\check6_uc_weights\uc_weights\`.

### Results

Reproduction check: W1 matched the original selections exactly on all four sets (Jaccard 1.0; 213, 257, 324 and 171 features).

F1 % on the 30 splits (our calibrated head for every method):

| Setting | ft ConvNeXt-Tiny | DINOv2 | ConvNeXt-Base | EfficientNetB0 |
|---|---|---|---|---|
| W1 (0.6, 0.2, 0.2) current | 92.41 | 89.40 | 89.79 | 86.90 |
| W2 Brier only | 92.44 | 89.42 | 89.73 | 86.73 |
| W3 ECE only | 92.23 | 89.31 | 89.70 | 86.76 |
| W4 F1 only | 92.51 | 88.79 | 89.92 | 86.95 |
| W5 equal | 92.53 | 89.16 | 89.94 | 86.87 |
| W6 ECE heavy | 92.34 | 89.43 | 89.63 | 87.12 |
| W7 F1 heavy | 92.44 | 89.31 | 90.04 | 87.08 |
| NeuroBoruta | 91.11 | 85.19 | 87.66 | 86.73 |
| All features | 92.16 | 89.17 | 89.23 | 86.92 |

- Against NeuroBoruta: +1.12 to +1.42 (Tiny), +3.60 to +4.24 (DINOv2), +1.98 to +2.38 (ConvNeXt-Base), all with Bonferroni-corrected p below 0.001. EfficientNetB0: −0.00 to +0.39, not significant.
- Against all features: not significant on Tiny (except W5, +0.36, p = 0.013), DINOv2 or EfficientNetB0. Significant on ConvNeXt-Base under all 7 settings (+0.40 to +0.81). These are selections made once on a fixed split, so they carry the optimism found by the nested check.
- ECE: 0.016 to 0.022 for every setting; no setting differs significantly from NeuroBoruta.
- Features kept: 85 to 362. F1-only weighting keeps the fewest on the modern sets (85, 110, 177). Jaccard overlap with W1 is 0.28 to 0.81, so the settings pick quite different features with almost the same F1. ECE-only weighting accepts almost nothing through the binomial test (0 to 9 features) and keeps the rest as tentative.

Decision (rule from section 6): UC-Boruta wins on all 3 Part 1 sets under 7 of 7 settings, so contribution 4 holds. W1 is not the best setting on any set, which argues against the weights having been picked because they worked. The results also suggest the advantage over NeuroBoruta comes from keeping enough features rather than from the calibration terms, since F1-only weighting does as well.
