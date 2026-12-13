# The NeuroBoruta paper explained

Paper: Gharoun et al., "Leveraging Neural Networks and Calibration Measures for Confident Feature Selection", IEEE Transactions on Emerging Topics in Computational Intelligence, vol. 9, no. 3, June 2025. Page numbers below refer to the PDF in this folder, `Leveraging_Neural_Networks_and_Calibration_Measures_for_Confident_Feature_Selection.pdf`.

This document collects our discussion of the paper on 23 November 2026.

## 1. What the paper is trying to do

Feature selection methods such as Boruta and RFE keep a feature when it helps the model predict correctly. None of them checks whether the model's confidence can be trusted. In medical diagnosis that matters: a model that says "95% sure this is a fracture" should be right about 95% of the time, and a model that is often overconfident is risky even when its accuracy looks good.

The authors want a selector that keeps features which make the model accurate and well calibrated. Their method, NeuroBoruta, keeps Boruta's idea of comparing each real feature with random "shadow" copies. It swaps the random forest for a small neural network, and it judges a feature by how much damaging it hurts F1, the Brier score or the expected calibration error (ECE).

## 2. What the paper claims

The main test is fracture detection on the FracAtlas X-ray dataset. Each image is turned into 256 numbers by one of five frozen pretrained networks: BiT, ViT, DenseNet121, EfficientNetB0 and InceptionResNetV2. NeuroBoruta is compared with Boruta, RFE and using all 256 features.

The claims are:

- NeuroBoruta has the highest F1 on all five backbones. The headline result is 92.29% F1 with EfficientNetB0.
- It has the lowest ECE and overconfidence error (OE) on four of the five backbones. EfficientNetB0 is the exception. For the headline model, ECE is 0.0435.
- Its wins over Boruta and RFE are statistically significant, using paired Wilcoxon tests with Bonferroni correction over 30 runs.
- It keeps more features than the other selectors (108 to 163 of 256, against 46 to 82 for Boruta and 9 to 19 for RFE). The authors read this as keeping features that help calibration, which classic methods throw away.
- It also works on three tabular datasets from the UCI repository, though less well on a small one.

The paper's own tables are less one-sided than this list. On DenseNet121, NeuroBoruta scores 92.13 against 92.07 for all features, a difference that is not significant (adjusted p = 1.0). On EfficientNetB0, it scores 92.29 against 91.82. Selection barely helps on the strongest backbones, so the clearest claim is "better than Boruta and RFE". The claim "better than no selection at all" is weak in their own results. Section 7 goes through this in detail.

## 3. Background: classic Boruta

Boruta asks whether a feature is more useful than a random one. It works like this:

1. For every real feature, make a shadow: a copy with its values shuffled between rows. The shadow has the same numbers as the real feature but no link to the label.
2. Train a random forest on the real features and the shadows together.
3. Compare each real feature's importance with the importance of the best shadow. If the real feature beats it, the feature gets a hit.
4. Repeat many times. Features that keep getting hits are kept, and features that rarely do are dropped.

Boruta's importance only measures how much a feature helps prediction. It says nothing about whether the model's confidence stays honest. NeuroBoruta changes how the shadows are made, which model is used, and how importance is measured.

## 4. The NeuroBoruta method

### 4.1 Algorithm 1: noisy shadows (page 5)

For each real feature f, the shadow is

```
shadow = shuffle( f + C · N(0, std(f)) )
```

Gaussian noise is added, scaled to the feature's own standard deviation and multiplied by a constant C (the paper uses C = 3), and the result is shuffled across samples.

The paper gives two reasons for the noise (pages 4 and 5). A plain shuffled copy can still be correlated with the original when a feature has only a few distinct values that repeat, which can make a shadow look more useful than it should. The noise also fits the calibration goal: noise is a source of uncertainty, so features have to show they stay useful when the data is noisy.

The result is a table with 2 × d columns: d real features and d shadows. On FracAtlas, d = 256, so there are 512 columns.

Algorithm 2 takes the shadow set as an input and reuses it in every round, so in the paper the shadows are made once.

### 4.2 Algorithm 2: one round of the main loop (page 6)

**Step 1: train a small network.** The model is a shallow neural network with two hidden layers of 64 and 8 ReLU units and a sigmoid output (page 8). It is trained for 100 epochs on the real features and the shadows together, after normalising them. Class weights are set from the inverse class frequencies to handle the imbalance. The authors say the network only needs an accuracy above 50%, because it is used to measure importance and not to make the final predictions.

A neural network is used because the final classifier in the paper is also a neural network (an MLP), and the authors argue that importance should be judged by the kind of model that will use the features.

**Step 2: record the baseline.** With every column intact, the paper computes F1, the Brier score and ECE. Algorithm 2 says these are the training scores, computed on the same data the network was just trained on.

**Step 3: damage one column at a time.** For every column j, real or shadow:

1. Replace it with a damaged copy: add noise of C × its standard deviation and shuffle it.
2. Predict again with the same trained network, without retraining.
3. Measure the harm:
   - ΔF1 = baseline F1 − new F1
   - ΔBrier = new Brier − baseline Brier
   - ΔECE = new ECE − baseline ECE
   Negative values are set to 0.
4. Put column j back.

This is permutation importance with noise added. Retraining the network once per column would mean 512 trainings every round, which would be far too slow.

**Step 4: rescale.** ΔF1, ΔBrier and ΔECE have very different sizes, so each is min-max scaled to the range 0 to 1 across all 512 columns.

**Step 5: compare with the best shadow.** For each of the three measures, the paper finds the largest damage caused by any shadow. A real feature gets a hit in this round if its damage beats that best shadow on at least one of the three measures.

"At least one of three" is where calibration comes in. A feature whose removal barely changes F1 but makes the model badly overconfident (a large ΔECE) still counts as important. Classic Boruta would drop it.

**Step 6: repeat.** The loop runs for up to 100 rounds, and each feature's hits are counted.

### 4.3 The final decision

After all rounds, the paper keeps every feature that collected at least one hit. Page 8 calls this the "one-hit threshold", and Algorithm 2 returns "the set of features with at least one hit". The paper applies the same rule to its Boruta baseline. Classic Boruta uses a binomial test instead, which asks whether a feature's hit count is clearly higher than chance would give.

### 4.4 The metrics

| Metric | How it is computed | What it measures |
|---|---|---|
| F1 | the balance of precision and recall | prediction quality |
| Brier score | the mean of (p − y)² over all samples | accuracy and calibration together |
| ECE | group predictions into M confidence bins, take the gap between accuracy and average confidence in each bin, and average the gaps weighted by bin size | how honest the confidence is |
| OE | like ECE, but only bins where confidence is above accuracy count, weighted by confidence | overconfidence only |

The paper chose F1 over accuracy because FracAtlas is imbalanced. OE is not used inside NeuroBoruta. It is reported at the end to show that the selected features give less overconfident models.

## 5. How a hit is decided, worked through

### 5.1 An example with numbers

Take three real features (A, B, C) and three shadows (S1, S2, S3). The network is trained once, and its baseline scores are F1 = 0.90, Brier = 0.080 and ECE = 0.040.

Each column is damaged in turn and the model predicts again:

| Column | F1 after | Brier after | ECE after |
|---|---|---|---|
| A | 0.82 | 0.095 | 0.042 |
| B | 0.89 | 0.083 | 0.058 |
| C | 0.88 | 0.084 | 0.044 |
| S1 | 0.89 | 0.082 | 0.043 |
| S2 | 0.91 | 0.081 | 0.046 |
| S3 | 0.88 | 0.084 | 0.041 |

Damage means how much worse each score got. F1 should go down, so ΔF1 is baseline minus after. Brier and ECE should go up, so their damage is after minus baseline. A negative damage means the model happened to improve, and it is set to 0.

| Column | ΔF1 | ΔBrier | ΔECE |
|---|---|---|---|
| A | 0.08 | 0.015 | 0.002 |
| B | 0.01 | 0.003 | 0.018 |
| C | 0.02 | 0.004 | 0.004 |
| S1 | 0.01 | 0.002 | 0.003 |
| S2 | −0.01, set to 0 | 0.001 | 0.006 |
| S3 | 0.02 | 0.004 | 0.001 |

Each measure is then min-max scaled over the six columns, using (value − min) / (max − min):

| Column | ΔF1 | ΔBrier | ΔECE |
|---|---|---|---|
| A | 1.00 | 1.00 | 0.06 |
| B | 0.13 | 0.14 | 1.00 |
| C | 0.25 | 0.21 | 0.18 |
| S1 | 0.13 | 0.07 | 0.12 |
| S2 | 0.00 | 0.00 | 0.29 |
| S3 | 0.25 | 0.21 | 0.00 |

The bar for each measure is the best shadow: 0.25 for ΔF1 (S3), 0.21 for ΔBrier (S3) and 0.29 for ΔECE (S2). A real feature must be strictly greater than the bar, so a tie does not count.

| Feature | F1: beats 0.25? | Brier: beats 0.21? | ECE: beats 0.29? | Hit? |
|---|---|---|---|---|
| A | 1.00, yes | 1.00, yes | 0.06, no | yes |
| B | 0.13, no | 0.14, no | 1.00, yes | yes, on calibration only |
| C | 0.25, no (tie) | 0.21, no (tie) | 0.18, no | no |

A matters for accuracy. B barely affects accuracy, but removing it makes the model badly miscalibrated. Classic Boruta would drop B and NeuroBoruta keeps it, which is the reason the method exists. C is no more useful than random noise.

After this round, A and B each have one more hit and C has none. The process repeats for up to 100 rounds with a newly trained network each time, and the hits add up.

### 5.2 Min-max scaling does not change the decision

Scaling within one measure keeps the columns in the same order, so a feature that beat the best shadow before scaling still beats it afterwards. Each measure is compared separately and the results are combined with "any one wins", so the hits come out the same with or without scaling. Scaling would matter only if the three damages were added into one score, which NeuroBoruta does not do.

### 5.3 How often a useless feature gets a hit by luck

A truly useless feature behaves like one more shadow. With 256 shadows, its chance of beating the best of them on one measure in one round is about 1 in 257. With three measures and "any one wins", the chance is at most about 3 in 257, or roughly 1.2% per round.

Over 100 rounds, the chance of at least one hit is about 1 − (1 − 0.012)^100, which is roughly 69%. Under the one-hit rule, most useless features could survive. This is a rough upper estimate: the three measures tend to move together, which lowers it. It helps explain why NeuroBoruta keeps so many features.

## 6. The experimental setup

The experiment runs in five stages:

```
1. Data:       FracAtlas X-rays labelled fractured or not fractured
2. Features:   5 frozen backbones, 256 numbers per image
3. Selection:  NeuroBoruta, Boruta, RFE or all features, on a 70% training part
4. Phase 1:    Hyperband finds the best MLP shape for each backbone and method
5. Phase 2:    that MLP shape is retrained and scored on 30 random 70/30 splits
```

### 6.1 The data: FracAtlas (page 7)

FracAtlas contains musculoskeletal X-rays of the hand, leg, hip and shoulder, labelled fractured or not. The paper reports 4,083 images, with 713 fractured and 3,366 not fractured. Patients range from 8 months to 78 years old, and 62% are male.

The classes are imbalanced. About 17.5% of the images show a fracture, so a model that always says "not fractured" is already about 82.5% accurate. That is why accuracy alone is misleading here, and why the choice of F1 type matters.

Images are converted to RGB and resized to the size each backbone expects: 299 × 299 for InceptionResNetV2 and 224 × 224 for the others.

### 6.2 The five backbones (pages 7 and 8)

The paper does not train an image model. It uses five networks pretrained on ImageNet as fixed feature extractors.

| Backbone | Type | Pretraining | Parameters (Table I) |
|---|---|---|---|
| InceptionResNetV2 | CNN combining Inception modules with residual shortcut connections | ImageNet | 54,730,208 |
| DenseNet121 | CNN in which each layer connects to every later layer | ImageNet | 7,299,904 |
| EfficientNetB0 | small, efficiency-focused CNN | ImageNet | 4,377,507 |
| BiT (ResNet-50) | "Big Transfer" ResNet | ImageNet-21k | 24,024,896 |
| ViT | Vision Transformer, which splits the image into patches | ImageNet | 86,389,248 |

Where each column comes from:

- The names and parameter counts are copied from Table I on page 8. Table I has four columns: architecture, input size, output size (256 for all five) and number of parameters.
- The "Type" column summarises the paper's own descriptions of each network on page 7.
- For pretraining, the paper names ImageNet-21k for BiT and "ImageNet" for the rest. Keras's standard weights for the three Keras models are ImageNet-1k, but the paper does not say this, so the table above uses the paper's wording.

The paper used five different backbones so that NeuroBoruta's advantage would not depend on one network. The set covers older and newer CNNs, small and large models, and a transformer.

"Frozen" means the backbone's weights are never updated on X-rays. Each image passes through once and the output is saved. This is cheap, but the features were learned from everyday photos, not bone X-rays, which limits how good they can be.

### 6.3 What "GAP output" means

A CNN does not end with one list of numbers. Its last layer produces a stack of small maps, called a feature map. For DenseNet121 and a 224 × 224 X-ray, the last layer gives a 7 × 7 × 1024 block:

- There are 1,024 channels. Each one is a pattern detector the network learned, for things like a sharp edge, a bright line or a break in texture.
- Each channel is a 7 × 7 grid showing where in the image that detector fired. The 224 × 224 image has been reduced to 7 × 7 regions.

That is 50,176 numbers, which is too many, and they are still tied to positions in the image.

Global average pooling (GAP) averages each channel's 7 × 7 grid into one number. The result is 1,024 numbers, one per detector, each saying how strongly that detector fired anywhere in the image. That vector is the GAP output.

A small example: if one channel's grid is

```
0 0 0
0 9 0
0 0 0
```

then GAP averages the nine values to 9 / 9 = 1.0. It keeps how strongly the detector fired and drops where.

The GAP size equals the number of channels in the network's last layer, which each architecture's designers chose:

| Backbone | Last layer | GAP output |
|---|---|---|
| DenseNet121 | 7 × 7 × 1024 | 1,024 |
| EfficientNetB0 | 7 × 7 × 1280 | 1,280 |
| InceptionResNetV2 (299 px) | 8 × 8 × 1536 | 1,536 |
| BiT ResNet-50 | 7 × 7 × 2048 | 2,048 |
| ViT-Base | 768-number vectors, no grid | 768 |

These sizes come from the standard architectures, not from the paper. ViT is a transformer, not a CNN, so it has no 2-D grid. It produces one 768-number vector per patch plus a summary token, and its pooled output (the summary token or the average of the patch vectors) does the job GAP does in a CNN.

### 6.4 How the output becomes 256 numbers

The paper says only that the output was "fixed to a 256-dimensional vector" (page 8). It does not say how.

The most likely way is a dense (fully connected) layer with 256 outputs on top of GAP. For DenseNet121, that layer has 1,024 × 256 weights plus 256 biases, or 262,400 parameters. Adding it to the backbone's own parameter count reproduces Table I exactly for three of the five networks:

| Backbone | Backbone alone | Dense(256) layer | Total | Table I |
|---|---|---|---|---|
| DenseNet121 | 7,037,504 | 262,400 | 7,299,904 | 7,299,904 |
| EfficientNetB0 | 4,049,571 | 327,936 | 4,377,507 | 4,377,507 |
| InceptionResNetV2 | 54,336,736 | 393,472 | 54,730,208 | 54,730,208 |

This check is worked out here from Table I and is not in the paper. The full path for one X-ray with DenseNet121 is:

```
X-ray (224 × 224 × 3) → frozen DenseNet121 → 7 × 7 × 1024 map → GAP → 1,024 numbers → Dense(256) → 256 features
```

The paper does not say whether that dense layer was trained. If it was not, it is a fixed random projection from, say, 1,024 numbers down to 256. That keeps much of the information but none of it is tuned to fractures. If it was trained on the labels, the features would be much better, but the paper never describes such training, and doing it would leak label information into feature extraction.

Fixing the size at 256 means every selector starts from the same number of candidates, which keeps the comparison fair. It also keeps NeuroBoruta affordable, since each round damages 512 columns one at a time.

### 6.5 Feature selection settings (pages 8 and 9)

The data is split once into 70% and 30%, stratified so both parts keep about 17.5% fractured images. Every selector runs on the 70% part only.

| Method | Settings in the paper |
|---|---|
| NeuroBoruta | 64-8 ReLU network, 100 epochs, class weights, C = 3 for shadows and for perturbation, up to 100 rounds, one-hit threshold |
| Boruta | random forest with 200 trees, up to 100 rounds, one-hit threshold |
| RFE | random forest with 100 trees, 5-fold cross-validation scored by F1 |
| All features | all 256 features, no selection |

The experiments ran on an Intel Xeon CPU at 2.20 GHz with 2 virtual CPUs and 12 GB of memory (page 8).

### 6.6 Phase 1: tuning the MLP with Hyperband (page 9)

The final classifier is an MLP, a plain fully connected neural network. Its shape is searched for automatically, separately for each backbone and method, which makes 5 × 4 = 20 searches.

Hyperband is described on page 9, in the paragraph just after the OE formula, equation (7). That paragraph gives all of the tuning settings:

| Setting | Value |
|---|---|
| Tool | Keras Tuner, Hyperband algorithm |
| Hidden layers | 1 to 4 |
| Units per layer | 16 to 1,024, in steps of 32 |
| Objective | highest validation accuracy, with 20% of the training data held back |
| Class imbalance | class weights |
| Maximum epochs | 100 |
| Reduction factor | 3 |
| Early stopping | patience of 30 epochs on validation loss |

Hyperband works like a tournament. It starts many random network shapes and trains each for only a few epochs. The best third (because the factor is 3) survive and get three times as many epochs, and this repeats until a few finalists have trained for the full 100 epochs. It runs several such tournaments with different starting sizes, so shapes that learn slowly also get a chance. As an illustration of the general method (the paper gives no such numbers), one tournament might start with 81 shapes at about 1 epoch each, then keep 27 at about 4 epochs, 9 at about 11, 3 at about 33 and finally 1 at 100.

Hyperband lets the authors try many shapes cheaply by stopping poor ones early. Tuning each backbone and method separately gives every method its own best classifier: 15 features from RFE and 160 from NeuroBoruta may need different network sizes.

Tuning on validation accuracy is a small concern with imbalanced data, because accuracy can favour networks that lean towards "not fractured". The class weights reduce this.

Table II (page 9) reports the shape chosen in each case. For example, NeuroBoruta with EfficientNetB0 got three hidden layers of 592, 656 and 944 units.

### 6.7 Phase 2: the 30-split evaluation (pages 8 and 9)

Once each backbone and method has its MLP shape, the authors make 30 new random 70/30 splits. On each split, the MLP is trained from scratch on the 70% part and scored on the 30% part. Only the shape is carried over from phase 1, not the trained weights. The paper gives an epoch size of 1,000 for this phase. Results are reported as mean ± standard deviation over the 30 runs.

One split can be lucky or unlucky, so 30 splits show both the average and the spread, and give enough samples for a statistical test. All methods use the same 30 splits, which makes the comparison paired: two methods are always tested on exactly the same images, so a difference between them cannot come from one getting easier test images.

The metrics are F1, ECE and OE, with accuracy, precision and recall in the supplementary material. Predictions use a fixed threshold of 0.5.

### 6.8 Statistical tests (page 10)

For each backbone, every pair of methods is compared, which gives six pairs (for example NeuroBoruta against Boruta, and NeuroBoruta against RFE).

#### Why a test is needed at all

Each method's score changes from split to split. NeuroBoruta with EfficientNetB0 has a standard deviation of 0.46, so one split might give 91.8 and another 92.9. Its average of 92.29 against 91.82 for all features is a gap of 0.47 points, about the same size as that split-to-split noise. The gap could mean NeuroBoruta is better, or that the two methods are equal and NeuroBoruta happened to get luckier splits. The averages alone cannot tell these apart.

#### What the p-value means

The test starts by assuming the two methods are equally good. It then asks how often a gap this large, or larger, would appear by chance alone if that were true. That probability is the p-value.

A p-value of 0.01 means a gap like this would turn up only once in 100 tries if the methods were equal, so luck is a poor explanation and the difference is called significant. A p-value of 0.4 means a gap like this is common by chance, so no difference can be claimed. The cutoff of 0.05 (one in 20) is a convention, and the paper uses it.

#### Why Wilcoxon, and why paired

Both methods are scored on the same 30 splits. Some splits are hard for every method because their test part happens to hold tricky images. Comparing the two lists of 30 scores as separate groups would let that split difficulty hide real differences.

A paired test looks at the 30 differences instead: NeuroBoruta minus all features on split 1, then on split 2, and so on. A hard split pulls both scores down, but its difference still shows which method did better on it.

The Wilcoxon signed-rank test ranks those 30 differences by size, ignoring the sign. It then adds up the ranks of the splits where NeuroBoruta won and, separately, the splits where it lost. If it won most splits, especially the big ones, the two sums are very unequal and the p-value is small. Because it works with ranks, the test does not assume the scores follow a normal distribution, and one wild split (like the DenseNet121 Boruta results, with a spread of ±12.51) cannot dominate it.

#### Why Bonferroni

Each test has a 5% chance of a false alarm even when there is no real difference. With six comparisons per backbone and metric, the chance of at least one false alarm is 1 − 0.95⁶, about 26%. Bonferroni fixes this by multiplying every p-value by 6 and capping the result at 1. A result counts as significant only if the adjusted p-value is below 0.05.

The cap explains why so many entries in Table IV are exactly 1.0: any raw p-value of 0.167 or more becomes 1.0 after multiplying by 6. Two EfficientNetB0 examples against all features:

- F1 has an adjusted p of 0.026, so the raw p was about 0.004. This is significant.
- ECE has an adjusted p of 0.84, so the raw p was about 0.14. Chance explains it easily, so the calibration gain is not supported.

#### What a p-value does not tell you

A p-value says nothing about how big or useful a difference is. Thirty paired runs with little noise can detect very small gaps, so the +0.11 F1 gain on RHAPT counts as significant while being too small to matter in practice. The gap itself should be reported next to the p-value.

"Not significant" does not prove the methods are equal. It means this data could not show a difference.

The test also assumes the 30 runs are independent, and they are not: every test part is drawn from the same 4,083 images, so the test parts overlap. That makes the p-values somewhat too small, so results look more certain than they are. This is a known problem with repeated random splits, and the paper does not correct for it.
## 7. The results (section V, pages 9 to 13)

Part A of section V (pages 9 to 11) covers FracAtlas in Tables II, III and IV and Fig. 2. Part B (pages 12 and 13) repeats the comparison on three tabular datasets in Tables V, VI and VII.

### 7.1 Table II: features kept (page 9)

| Backbone | NeuroBoruta | Boruta | RFE | All features |
|---|---|---|---|---|
| BiT | 136 | 54 | 12 | 256 |
| ViT | 108 | 82 | 9 | 256 |
| DenseNet121 | 142 | 50 | 17 | 256 |
| EfficientNetB0 | 163 | 63 | 16 | 256 |
| InceptionResNetV2 | 146 | 46 | 19 | 256 |

NeuroBoruta keeps the most features on every backbone. The authors explain this by its attention to calibration: some features improve the model's confidence without raising its F1. They call Boruta conservative, and RFE the most extreme, since it keeps fewer than 20 features every time. The one-hit rule offers a second explanation (section 5.3).

### 7.2 Table III: performance over 30 runs (page 10)

Mean weighted F1 (%) ± standard deviation. The best value for each backbone is in bold.

| Backbone | NeuroBoruta | Boruta | All features | RFE |
|---|---|---|---|---|
| BiT | **91.90 ± 0.39** | 89.89 ± 0.85 | 88.82 ± 0.99 | 85.65 ± 1.24 |
| ViT | **84.44 ± 1.48** | 82.15 ± 1.65 | 73.28 ± 2.29 | 81.16 ± 1.94 |
| DenseNet121 | **92.13 ± 0.82** | 87.53 ± 12.51 | 92.07 ± 0.58 | 90.46 ± 0.79 |
| EfficientNetB0 | **92.29 ± 0.46** | 91.72 ± 0.79 | 91.82 ± 0.64 | 88.83 ± 0.94 |
| InceptionResNetV2 | **92.13 ± 0.72** | 90.18 ± 0.83 | 91.40 ± 0.60 | 88.72 ± 0.92 |

Mean ECE (lower is better):

| Backbone | NeuroBoruta | Boruta | All features | RFE |
|---|---|---|---|---|
| BiT | **0.0438** | 0.0549 | 0.0582 | 0.0731 |
| ViT | **0.0516** | 0.0573 | 0.0883 | 0.0666 |
| DenseNet121 | **0.0417** | 0.0653 | 0.0440 | 0.0489 |
| EfficientNetB0 | 0.0435 | **0.0430** | 0.0447 | 0.0557 |
| InceptionResNetV2 | **0.0409** | 0.0497 | 0.0452 | 0.0573 |

OE follows the same pattern as ECE.

NeuroBoruta has the highest F1 on all five backbones and the lowest ECE and OE on four of them. On EfficientNetB0, Boruta's ECE is slightly lower. The headline result comes from this table: NeuroBoruta with EfficientNetB0 at 92.29% F1 and an ECE of 0.0435.

The authors read the rest of the table this way: RFE scores lowest because its small feature set hurts generalisation and calibration, and using all features "can introduce noise", with ViT as their main example.

### 7.3 Fig. 2: box plots (page 10)

Fig. 2 shows F1, ECE and OE over the 30 runs, one box per backbone and method. ViT is clearly the weakest backbone, and its all-features box sits near 73%, far below everything else. The other four backbones cluster between about 88% and 92%.

### 7.4 Table IV: statistical tests (page 10)

The paper highlights results that are not significant (adjusted p above 0.05). For NeuroBoruta's comparisons:

| Backbone | NeuroBoruta vs Boruta | NeuroBoruta vs RFE | NeuroBoruta vs all features |
|---|---|---|---|
| BiT | significant on F1, ECE and OE | significant on all three | significant on all three |
| ViT | F1 and OE significant; ECE not (p = 0.068) | significant on all three | significant on all three |
| DenseNet121 | significant on all three | significant on all three | none significant: F1 p = 1.0, ECE p = 0.36, OE p = 0.24 |
| EfficientNetB0 | F1 significant (p = 0.012); ECE and OE not (p = 1.0) | significant on all three | F1 significant (p = 0.026); ECE (p = 0.84) and OE (p = 1.0) not |
| InceptionResNetV2 | significant on all three | significant on all three | significant on all three |

The authors discuss each exception on page 11. On ViT, the ECE gain over Boruta disappears after correction, though OE stays significant. On DenseNet121, NeuroBoruta does no better than all features on calibration, which they describe as matching that performance with fewer features. On EfficientNetB0, F1 improves significantly but calibration does not, and they suggest the model's efficiency-focused design limits what selection can do for calibration.

The authors did not compare backbones with each other. They treat each backbone's features as a separate dataset.

### 7.5 Computational cost (pages 11 and 12)

NeuroBoruta costs O(d × N × L × M² × E), driven by training the network and perturbing every feature. Boruta costs O(T × N × log N × d), driven by the random forest. Here d is the number of features, N the number of samples, L the number of layers, M the neurons per layer, E the epochs and T the number of trees. The authors argue NeuroBoruta stays affordable because its network is shallow and is not fine-tuned.

### 7.6 The three UCI datasets (pages 12 and 13)

To show the method works outside images, the authors ran it on three tabular datasets, comparing it with Boruta and with all features. RFE is not included here.

| Dataset | Task | Size |
|---|---|---|
| ESR | epileptic seizure detection from EEG, made binary | 11,500 samples, 179 features |
| PD | Parkinson's disease from voice measurements | 756 samples, 755 features |
| RHAPT | human activity from smartphone sensors | 10,299 samples, 561 features |

Table VI, mean F1 (%):

| Dataset | NeuroBoruta | Boruta | All features |
|---|---|---|---|
| ESR | 97.53 | 94.60 | 94.60 |
| PD | 91.61 | 91.44 | 90.57 |
| RHAPT | 98.95 | 98.84 | 98.91 |

Table V, features kept:

| Dataset | NeuroBoruta | Boruta |
|---|---|---|
| ESR | 118 | 178 |
| PD | 123 | 78 |
| RHAPT | 492 | 478 |

On ESR, Boruta's 178 features are the full feature set, so its results there match using all features.

Table VII gives a mixed picture. On ESR, NeuroBoruta beats Boruta on F1, ECE and OE. On PD, none of the differences against Boruta is significant (adjusted p for F1 is 1.0), though NeuroBoruta beats all features on every measure. On RHAPT, the F1 gain over Boruta is significant (adjusted p = 0.017) but only 0.11 points, ECE and OE are not significant, and the F1 difference against all features is not significant (adjusted p = 1.0).

The authors attribute the weak PD result to its size: with 756 samples, a neural network has too little data, so NeuroBoruta's advantage shrinks.

### 7.7 The conclusion (page 13)

The paper concludes that NeuroBoruta improves both accuracy and prediction uncertainty, most clearly on FracAtlas, and helps less on small datasets. It presents the method as new because earlier feature selection work ignored uncertainty. For future work, it proposes studying different noise levels for the shadows, testing robustness across pretrained models, and combining NeuroBoruta with filter methods based on information gain.

## 8. Points worth noticing in the paper's own numbers

Boruta with DenseNet121 scores 87.53 ± 12.51. Every other standard deviation in Table III is below 2.3, so some of those 30 runs must have failed badly, most likely with the MLP predicting nearly everything as one class. One unstable baseline like this makes NeuroBoruta's advantage over Boruta on DenseNet121 look larger than it is.

ViT with all features scores 73.28%, 11 points below ViT with NeuroBoruta. The paper reads this as noise from too many features. A model doing that much worse with more information more often points to a training problem in the tuned MLP.

On the two strongest backbones, selection adds little over using all 256 features. On DenseNet121 the gap is 92.13 against 92.07 and not significant. On EfficientNetB0 it is 92.29 against 91.82, significant for F1 but not for calibration. The headline 92.29% is 0.47 points above the no-selection baseline.

Calibration is the paper's main argument for NeuroBoruta, and it is where the evidence is thinnest. On the headline backbone, EfficientNetB0, NeuroBoruta's ECE is not significantly better than Boruta's or than using all features. On DenseNet121 it is not better than all features either.

Several significant gains are small in absolute terms, such as +0.11 F1 on RHAPT. Thirty paired runs with low variance can detect very small differences, and a statistically significant difference can still be too small to matter in practice.

NeuroBoruta measures damage on the same data its network was trained on (Algorithm 2, line 10). A network that has partly memorised its training data can make features look more important than they would on new data.

The one-hit rule is very lenient, as section 5.3 shows.

Feature selection used the 70% training part of one split, and that data overlaps the test parts of the 30 evaluation splits. Every method shares this, so it does not favour NeuroBoruta, but it can make every score slightly optimistic.

## 9. Details the paper leaves out, and small inconsistencies

| Point | Why it matters |
|---|---|
| Whether the Dense(256) layer was trained | a trained layer would give much better features |
| Which F1 is reported (weighted, macro or fractured class only) | weighted F1 is several points higher than fractured-class F1 on this data |
| Optimiser, learning rate and batch size | they affect the MLP results |
| How "normalise" was done | it affects both the MLP and NeuroBoruta |
| Whether phase 2 used early stopping or all 1,000 epochs | without early stopping the MLP would likely overfit |
| Dataset version | the current figshare version differs slightly from the one in the paper |
| 713 + 3,366 = 4,079, not the 4,083 images reported (page 7) | four images are unaccounted for |
| The text on page 8 says the other models use 244 × 244 images, while Table I says 224 × 224 | 244 is almost certainly a typo |
| Line 22 of Algorithm 2 writes the same threshold name (IMaxshadow) for all three measures | the text makes clear that each measure has its own best-shadow threshold |

Earlier in our discussion we described two of these points differently and have since corrected them. First, the final accept rule is not unclear: the paper states the one-hit threshold on page 8 and in Algorithm 2. Second, whether damage is measured on training data is also stated, in line 10 of Algorithm 2.
