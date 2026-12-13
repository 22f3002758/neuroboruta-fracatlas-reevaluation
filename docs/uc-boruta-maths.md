# UC-Boruta: the maths, step by step

This explains the fixed UC-Boruta selector as it is implemented in `scripts\uc_fix.py` (functions `uc_boruta`, `decide` and `noisy_shadows`). The numbers in section 4 were computed with `scipy.stats.binom`, and the counts in section 5 come from the run log `results\our_model\step4_uc_boruta_fix_uc_fix_v1\uc_fix_results\ft_convnext_t__UC-p95.log`.

## 1. What goes in

- **X**: the training features, n images × d features. For the fine-tuned ConvNeXt-Tiny features, d = 768.
- **y**: the labels, 1 for fractured and 0 for not fractured.
- **Settings:**

| Setting | Value | Name in the code |
|---|---|---|
| Shadow percentile P | 95 (80 and 50 also tested) | `perc` |
| Maximum rounds | 50 | `UC_MAX_ITER` |
| Networks per round | 3 | `UC_ENSEMBLE` |
| Significance level α | 0.05 | `UC_ALPHA` |
| Damage weights (Brier, ECE, F1) | 0.6, 0.2, 0.2 | `UC_WEIGHTS` |
| Shadow noise constant C | 3 | `C_NOISE` |
| ECE bins | 10 | `ECE_BINS` |

Every feature starts with a hit counter h_j = 0 and the status "tentative". During the run a feature can become "accepted" or "rejected".

## 2. One round, step by step

### Step 1: make the shadows

For every feature that has not been rejected, a noisy shuffled copy is made:

  s_j = shuffle( x_j + C · ε ),  where ε ~ N(0, std(x_j)²)

This is NeuroBoruta's recipe. The difference is that UC-Boruta makes **new shadows every round**, while NeuroBoruta makes them once and reuses them.

### Step 2: split and train

The k real features and their k shadows sit side by side, giving 2k columns. The rows are split 80/20, stratified by label, with a new split each round. The scaler is fitted on the 80% part only. The fractured class is oversampled in the 80% part so both classes are the same size.

Three small networks, each with one hidden layer of 64 units, are trained on the 80% part. Their predicted probabilities are averaged:

  p̂ = (p₁ + p₂ + p₃) / 3

Averaging three networks makes the damage scores in the next steps less noisy than a single network would.

### Step 3: baseline scores on the held-out 20%

The scores are measured on the 20% part, which the networks did not train on. NeuroBoruta measures them on its training data.

- **Brier score:** B = mean( (p̂ − y)² )
- **ECE:** E = Σ_m (|B_m| / n) · |acc(B_m) − conf(B_m)|, with predictions grouped into 10 equal-width confidence bins B_m
- **F1:** F = weighted F1 at threshold 0.5

### Step 4: damage each column

For each of the 2k columns in turn, that one column is shuffled in the held-out data and the networks predict again, without retraining. The damage is how much worse each score gets:

  ΔB_j = B(column j shuffled) − B
  ΔE_j = E(column j shuffled) − E
  ΔF_j = F − F(column j shuffled)

Brier and ECE are "lower is better", so their damage is the increase. F1 is "higher is better", so its damage is the drop. A large damage means the networks relied on that column.

### Step 5: combine the three damages into one score

Each damage row is min-max scaled over all 2k columns, so it runs from 0 to 1:

  mm(v)_j = (v_j − min v) / (max v − min v)

The scaled rows are then added with weights:

  score_j = 0.6 · mm(ΔB)_j + 0.2 · mm(ΔE)_j + 0.2 · mm(ΔF)_j

Brier gets the largest weight because it reflects accuracy and calibration together, and on a held-out part of a few hundred images it is much less noisy than ECE or F1. NeuroBoruta instead compares each measure separately and counts a hit if any one of them wins.

### Step 6: hit or no hit

  hit_j = 1 if score_j > the P-th percentile of the k shadow scores, otherwise 0

With P = 95, a real feature must beat 95% of the shadows, not all of them as in classic Boruta. The hit counter is updated: h_j ← h_j + hit_j.

## 3. The statistical test

### The chance level

After n rounds, feature j has h_j hits. If the feature carried no information, it would behave like one more shadow. Its chance of landing above the P-th percentile of the shadows in any one round would then be:

  **p₀ = 1 − P / 100**

So p₀ = 0.05 for P = 95, 0.20 for P = 80 and 0.50 for P = 50. Under the assumption "this feature is useless", the hit count follows a binomial distribution:

  h_j ~ Binomial(n, p₀)

### Two one-sided p-values

  p_accept = P( Bin(n, p₀) ≥ h_j )
  p_reject = P( Bin(n, p₀) ≤ h_j )

p_accept says how surprising this many hits would be for a useless feature. p_reject says how surprising this few hits would be.

### The decision after each round

Both p-values are compared with a Bonferroni-corrected level:

  level = α / (number of tentative features)

At the start this is 0.05 / 768 ≈ 0.000065.

- p_accept < level → the feature is **accepted**.
- p_reject < level → the feature is **rejected** and dropped from all later rounds.
- Otherwise it stays **tentative**.

The test runs again after every round on the growing hit counts. As in classic Boruta, this repeated testing is not corrected for.

### The final rule after the last round

  keep = accepted features + tentative features with h_j / n > p₀

## 4. The bug in the first version, and the fix

The first version used **p₀ = 0.5** whatever the percentile, as classic Boruta does. In classic Boruta that makes sense, because a feature is compared with the **maximum** shadow and a useless feature wins about half of those head-to-head comparisons. With a 95th-percentile threshold, a useless feature hits only about 5% of the time, so 0.5 is far too high a chance level.

Example: a useful feature that hits 15 times in 50 rounds, at P = 95.

| | Chance level | p-value | Outcome |
|---|---|---|---|
| Old test | 0.5 | p_reject = P(Bin(50, 0.5) ≤ 15) = 0.0033 | 15 out of 50 looks worse than chance; with the old final rule (hit rate above 50%) the feature is dropped |
| Fixed test | 0.05 | p_accept = P(Bin(50, 0.05) ≥ 15) = 1.3 × 10⁻⁸ | Accepted with great confidence |

The old version kept only 3 features on ConvNeXt-Tiny and scored 86.45% F1. After the fix it kept 213 and scored 92.41%.

## 5. What the thresholds work out to

Over 50 rounds, at the starting level of 0.000065:

| Percentile P | p₀ | Accepted if hits ≥ | Rejected if hits ≤ | Final rule keeps if hits ≥ |
|---|---|---|---|---|
| 95 | 0.05 | 11 | never | 3 |
| 80 | 0.20 | 23 | 0 | 10 |
| 50 | 0.50 | 39 | 11 | 26 |

## 6. A weakness: the final rule is lenient

At P = 95, **rejection is impossible in 50 rounds.** Even zero hits has probability 0.95⁵⁰ ≈ 0.077 for a useless feature, far above 0.000065. The run log confirms it: "rejected 0" in every round. Everything that is not accepted therefore reaches the end as tentative, and the final rule decides it: 3 or more hits out of 50.

The chance that a pure-noise feature gets 3 or more hits is:

  P( Bin(50, 0.05) ≥ 3 ) ≈ **0.46**

So about 46% of useless features would be kept. The same calculation gives about 56% at P = 80 and about 44% at P = 50.

On the fine-tuned ConvNeXt-Tiny features, UC-Boruta kept 213 of 768 features:

- **36** were accepted by the statistical test;
- **177** were kept by the lenient final rule.

The binomial test itself is sound. Most of the selection, though, is done by the final rule, and that rule still lets through about half of useless features. This explains why UC-Boruta performs almost the same as using all features (+0.17 F1 under nested evaluation, not significant). The method section of the paper should describe the final rule as lenient.

Two ways to make it filter properly, not yet tested:

1. Keep only the accepted features. On ConvNeXt-Tiny that would be 36.
2. Run more rounds, so that rejection becomes possible. At P = 95, zero hits become significant at the starting level only after about 190 rounds, since 0.95^190 ≈ 0.00006.

## 7. Side by side with NeuroBoruta

| | NeuroBoruta | UC-Boruta |
|---|---|---|
| Shadows | Made once and reused | New every round |
| Importance model | 1 network (64-8), 100 epochs | 3 networks (64), averaged, with early stopping |
| Where damage is measured | Training data | Held-out 20% part, new split each round |
| Measures | F1, Brier, ECE, compared separately; any one wins | One weighted score: 0.6 Brier, 0.2 ECE, 0.2 F1 |
| Hit threshold | Best shadow (the maximum) | 95th percentile of the shadows |
| Decision | At least 1 hit in 100 rounds | Binomial test with p₀ = 1 − P/100, then a final rule of hit rate above p₀ |
| Rounds | 100 | 50 |
| Chance a useless feature is kept | About 69% (upper estimate, see the paper explanation, section 5.3) | About 46% at P = 95 |

## 8. Which parts are new

| Part | Origin |
|---|---|
| Shadows and the hit-count idea | Classic Boruta (Kursa and Rudnicki, 2010) |
| Percentile threshold instead of the maximum | BorutaPy's `perc` parameter |
| Neural network importance, calibration damage, noisy shadows | NeuroBoruta (Gharoun et al., 2025) |
| Binomial test over rounds | Classic Boruta |
| Chance level p₀ = 1 − P/100 | Our fix; not found described elsewhere in a quick search, which should be confirmed with a proper literature check |
| Held-out damage, 3-network ensemble, one weighted score | Our design choices |

## 9. Cost compared with NeuroBoruta

Both selectors damage every column (real and shadow) once per round, so their cost grows with the number of features.

### What each one does per selection

| | NeuroBoruta | UC-Boruta |
|---|---|---|
| Rounds | 100, always | 50 at most; fewer if every feature is decided |
| Network fits | 100 × 1 = 100 (64-8, 100 epochs) | 50 × 3 = 150 (64, early stopping) |
| Predictions per column | 100 rounds × 1 network, on the whole training part | 50 rounds × 3 networks, on the held-out 20% only |
| Prediction work, relative | 100 | 50 × 3 × 0.2 = 30 |
| Rejected features dropped during the run | No | Yes (in practice almost none were rejected) |

UC-Boruta does more fits but less prediction work. Prediction work is the part that grows with the number of features, so for large feature sets UC-Boruta should be the cheaper of the two.

### Measured times (Kaggle CPU, from the run logs)

| Run | Features | Columns per round | Time per round | Time per column per round | Rounds | Total per selection |
|---|---|---|---|---|---|---|
| NeuroBoruta, replication v12 and v13, 5 paper backbones | 256 | 512 | 20 to 31 s | 0.04 to 0.06 s | 100 | about 33 to 52 min |
| UC-Boruta, nested check, DINOv2, ConvNeXt-Small, ConvNeXt-Tiny | 768 | 1536 | about 65 s | about 0.04 s | 50 | about 55 min |
| UC-Boruta, nested check, ConvNeXt-B | 1024 | 2048 | about 110 s | about 0.05 s | 50 | about 90 min |
| UC-Boruta, paper backbones (`fracatlas-uc-paper-backbones`), 4 running in parallel on 4 CPUs | 256 | 512 | about 30 s | about 0.06 s | 50 | about 29 min |
| UC-Boruta, paper backbones, ViT running alone | 256 | 512 | about 7 s | about 0.014 s | 50 | 5.8 min |

Sources: `results\replication\earlier_attempts\v12\fracatlas-neuroboruta-replication.log` and the `v13_final` and `fixed_shadows` logs (lines "NeuroBoruta iter ... s/iter"), and `results\our_model\check2_nested_uc_boruta\splits_0_to_4\nested_uc\sel_r0_*.log` (lines "round ... (Ns)").

### What this means

- **Per column, the two cost about the same,** about 0.04 to 0.06 s per round on a Kaggle CPU.
- **UC-Boruta took longer in our project for two reasons:**
  1. Our feature sets have 3 to 4 times as many features as the paper's 256.
  2. In the nested and fresh-split checks we ran it inside every split: 10 splits × 5 feature sets = 50 selections. The paper runs NeuroBoruta once per backbone.
- **On the same 256 features (last two rows),** UC-Boruta took 29 min per backbone while sharing the CPU with 3 other selections, and 5.8 min when running alone, against 33 to 52 min for NeuroBoruta running alone. So on the same features UC-Boruta is faster, mainly because it runs half the rounds and predicts on the 20% held-out part only. The comparison is still not exact: NeuroBoruta is written in Keras and UC-Boruta in scikit-learn.

**Sentence for the paper:** UC-Boruta's cost is of the same order as NeuroBoruta's, about 0.04 to 0.06 s per column per round on a Kaggle CPU.
