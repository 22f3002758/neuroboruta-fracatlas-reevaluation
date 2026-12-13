# NeuroBoruta paper: the results section explained

Paper: Gharoun et al., "Leveraging Neural Networks and Calibration Measures for Confident Feature Selection", IEEE TETCI 9(3), June 2025. Page numbers refer to the PDF in this folder.

Section V of the paper has two parts. Part A (pages 9 to 11) covers the main FracAtlas experiment in Tables II, III and IV and Fig. 2. Part B (pages 12 and 13) repeats the comparison on three tabular datasets from the UCI repository in Tables V, VI and VII.

## Table II: features kept and the tuned MLP (page 9)

| Backbone | NeuroBoruta | Boruta | RFE | All features |
|---|---|---|---|---|
| BiT | 136 | 54 | 12 | 256 |
| ViT | 108 | 82 | 9 | 256 |
| DenseNet121 | 142 | 50 | 17 | 256 |
| EfficientNetB0 | 163 | 63 | 16 | 256 |
| InceptionResNetV2 | 146 | 46 | 19 | 256 |

The table also gives the hidden layer sizes Hyperband chose in each case. NeuroBoruta with EfficientNetB0, for example, got three hidden layers of 592, 656 and 944 units.

NeuroBoruta keeps the most features on every backbone. The authors explain this as a result of selecting for calibration as well as accuracy: some features improve the model's confidence without raising its F1. They call Boruta conservative and RFE the most extreme, since RFE keeps fewer than 20 features every time.

The paper's own one-hit rule (page 8) offers a second explanation. A feature is kept if it beats the best shadow at least once in 100 rounds, on any of three measures, and that gives even an uninformative feature many chances to be kept.

## Table III: performance over 30 runs (page 10)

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

NeuroBoruta has the highest F1 on all five backbones and the lowest ECE and OE on four of them. On EfficientNetB0, Boruta's ECE is slightly lower. The paper's headline result comes from this table: NeuroBoruta with EfficientNetB0 at 92.29% F1 and an ECE of 0.0435.

The authors read the rest of the table as follows. RFE scores lowest because its small feature set hurts generalisation and calibration. Using all features "can introduce noise", and ViT is their main example.

## Fig. 2: box plots (page 10)

Fig. 2 shows F1, ECE and OE over the 30 runs as box plots, one box per backbone and method. ViT is clearly the weakest backbone, and its all-features box sits near 73%, far below everything else. The other four backbones cluster between about 88% and 92%.

## Table IV: statistical tests (page 10)

Each pair of methods was compared with a paired Wilcoxon signed-rank test over the 30 runs, and the p-values were Bonferroni-corrected. The paper highlights results that are not significant (adjusted p above 0.05). The table below gives NeuroBoruta's comparisons.

| Backbone | NeuroBoruta vs Boruta | NeuroBoruta vs RFE | NeuroBoruta vs all features |
|---|---|---|---|
| BiT | significant on F1, ECE, OE | significant on all three | significant on all three |
| ViT | F1 and OE significant; ECE not (p = 0.068) | significant on all three | significant on all three |
| DenseNet121 | significant on all three | significant on all three | none significant: F1 p = 1.0, ECE p = 0.36, OE p = 0.24 |
| EfficientNetB0 | F1 significant (p = 0.012); ECE and OE not (p = 1.0) | significant on all three | F1 significant (p = 0.026); ECE (p = 0.84) and OE (p = 1.0) not |
| InceptionResNetV2 | significant on all three | significant on all three | significant on all three |

On page 11 the authors discuss each exception:

- On ViT, the ECE gain over Boruta disappears after correction, though OE stays significant.
- On DenseNet121, NeuroBoruta does no better than all features on calibration. They describe this as matching that performance with fewer features.
- On EfficientNetB0, F1 improves significantly but calibration does not. They suggest the model's efficiency-focused design limits what feature selection can do for calibration.

The authors also say they did not compare backbones with each other. They treat each backbone's features as a separate dataset.

## Computational cost (pages 11 and 12)

The paper compares the two methods in big-O terms. NeuroBoruta costs O(d × N × L × M² × E), driven by training the network and perturbing every feature. Boruta costs O(T × N × log N × d), driven by the random forest. Here d is the number of features, N the number of samples, L the number of layers, M the neurons per layer, E the epochs and T the number of trees. The authors argue that NeuroBoruta stays affordable because its inner network is shallow and is not fine-tuned.

## Extended study on three UCI datasets (pages 12 and 13)

To show the method works outside images, the authors ran it on three tabular datasets. They compared it with Boruta and with all features only, without RFE.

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

Table V gives the features kept:

| Dataset | NeuroBoruta | Boruta |
|---|---|---|
| ESR | 118 | 178 |
| PD | 123 | 78 |
| RHAPT | 492 | 478 |

On ESR, Boruta's 178 features are the full feature set, so its results there are the same as using all features.

Table VII shows a mixed picture for significance:

- On ESR, NeuroBoruta beats Boruta on F1, ECE and OE.
- On PD, none of the differences against Boruta is significant (adjusted p for F1 is 1.0). NeuroBoruta does beat all features on every measure.
- On RHAPT, the F1 gain over Boruta is significant (adjusted p = 0.017) but only 0.11 points, and ECE and OE are not. Against all features, the F1 difference is not significant (adjusted p = 1.0).

The authors attribute the weak PD result to its size. With 756 samples, a neural network has too little data, so NeuroBoruta's advantage shrinks.

## Conclusion (page 13)

The paper concludes that NeuroBoruta improves both accuracy and prediction uncertainty, most clearly on FracAtlas, and helps less on small datasets. It presents the method as new because earlier feature selection work did not consider uncertainty. For future work, it proposes studying different noise levels for the shadows, testing robustness across pretrained models, and combining NeuroBoruta with filter methods based on information gain.

## Points worth noticing in the paper's own numbers

Boruta with DenseNet121 scores 87.53 ± 12.51. Every other standard deviation in Table III is below 2.3, so some of those 30 runs must have failed badly, most likely with the MLP predicting nearly everything as one class. One unstable baseline like this makes NeuroBoruta's advantage over Boruta on DenseNet121 look larger than it is.

ViT with all features scores 73.28%, 11 points below ViT with NeuroBoruta. The paper reads this as noise from too many features. A model doing that much worse with more information more often points to a training problem in the tuned MLP.

On the two strongest backbones, selection adds little over using all 256 features. On DenseNet121 the gap is 92.13 against 92.07 and not significant. On EfficientNetB0 it is 92.29 against 91.82, significant for F1 but not for calibration. The headline 92.29% is 0.47 points above the no-selection baseline.

Calibration is the paper's main argument for NeuroBoruta, yet it is where the evidence is thinnest. On the headline backbone, EfficientNetB0, NeuroBoruta's ECE is not significantly better than Boruta's or than using all features. On DenseNet121 it is not better than all features either.

Several significant gains are small in absolute terms, such as +0.11 F1 on RHAPT. Thirty paired runs with low variance can detect very small differences, and a statistically significant difference may still be too small to matter in practice.

Feature selection used the 70% training part of one split (page 8), and that data overlaps the test parts of the 30 evaluation splits. Every method shares this, so it does not favour NeuroBoruta, but it can make all of the scores slightly optimistic.
