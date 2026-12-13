# Is Calibration-Aware Feature Selection Needed? A Re-evaluation of NeuroBoruta on FracAtlas

Tarika Subhash Hedaoo

NeuroBoruta [1] chooses features by looking at both accuracy and calibration. On the FracAtlas fracture X-rays [2], its authors report 92.29% weighted F1 and an ECE of 0.0435. This project asks whether the feature selection is what produces those numbers.

On FracAtlas, it is not:

1. One fine-tuned ConvNeXt model with no feature selection already matches the reported F1, at about half the reported ECE.
2. Temperature scaling, a calibration step with one parameter, lowers ECE more than calibration-aware selection does.
3. When selection is fitted inside each split, our own selector, UC-Boruta, scores the same as using all the features.

We also rebuilt the reference method from its description and reached 85.59%. So all comparisons are with the reported numbers, and we make no claim to beat the method on the same splits.

## Main results

| Model | Splits | Weighted F1 % | ECE |
|---|---|---|---|
| 5-model ensemble, UC-Boruta fitted inside each split | 10 fresh | 93.24 ± 0.40 | 0.0152 |
| 5-model ensemble, all features | same 10 fresh | 93.25 ± 0.58 | 0.0147 |
| 5-model ensemble, UC-Boruta fitted inside each split | 10 | 93.37 ± 0.74 | 0.0145 |
| 5-model ensemble, every model re-trained inside the split | 5 | 92.88 ± 0.68 | 0.0140 |
| Single fine-tuned ConvNeXt models, all features | 30 | 92.13 to 92.42 | about half of 0.0435 |
| Our rebuild of the reference method, best backbone | 30 | 85.59 | 0.038 |
| NeuroBoruta + EfficientNetB0, as reported in [1] | 30 | 92.29 | 0.0435 |

The fresh splits are 10 new 70/30 splits (seeds 2000 to 2009). We ran them once, after the whole pipeline was fixed. The ensemble finds about 76% of fractures at 97% specificity. The report has the full tables, statistical tests and limitations.

## Where to start

| To see | Open |
|---|---|
| The full report | [`report/NeuroBoruta_FracAtlas_report.pdf`](report/NeuroBoruta_FracAtlas_report.pdf) |
| The slides | [`presentation/NeuroBoruta_FracAtlas_mentor_presentation.pptx`](presentation/NeuroBoruta_FracAtlas_mentor_presentation.pptx) |
| How to run the notebooks | [`notebooks/HOW_TO_RUN.md`](notebooks/HOW_TO_RUN.md) |
| A plain explanation of the NeuroBoruta paper | [`docs/paper/neuroboruta-paper-explained.md`](docs/paper/neuroboruta-paper-explained.md) |

## Repository layout

```
report/          the report (PDF and Markdown source), its figures, references and make_pdf.py
presentation/    slides, the script that builds them and a speaking script
notebooks/       the 18 steps of the work with their cell outputs, numbered in run order, and HOW_TO_RUN.md
results/         what each notebook saved (CSV, JSON, logs), in folders with the same numbers
scripts/         figure scripts, and in notebook_builders/ the scripts that generated the notebooks
docs/            notes written during the work: method details, one plan per run, the replication
```

## The pipeline

Each X-ray goes through five backbones:

| Backbone | Input size | How it is used |
|---|---|---|
| ConvNeXt-Small | 384 | fine-tuned, cross-fitted over 5 folds |
| ConvNeXt-Tiny | 512 | fine-tuned, cross-fitted over 5 folds |
| ConvNeXt-Tiny | 384 | fine-tuned, cross-fitted over 5 folds |
| DINOv2 ViT-B | 448 | frozen |
| ConvNeXt-Base (ImageNet-22k) | 384 | frozen |

Each backbone turns an X-ray into one feature vector. With cross-fitting, a fine-tuned model only makes features for images it did not train on. The features pass through optional feature selection and a small head (three MLPs and a logistic regression, averaged), and then temperature scaling. The five calibrated outputs are averaged with equal weight, scaled once more, and thresholded.

## Notebooks

Kaggle sessions have a time limit, so the work ran as a chain of notebooks. Each one saved its outputs for the next to load. Step 4 is a Python script that ran on a PC.

The notebooks keep their cell outputs from the Kaggle runs, so you can read the printed results, tables and plots on GitHub without running anything. The files each run saved are in `results/`, in the folder with the same number.

| No. | Notebook | What it does |
|---|---|---|
| 01 | `fracatlas-neuroboruta-replication` | Rebuilds the reference method on its five backbones |
| 02 | `fracatlas-nb-fixed-shadows` | NeuroBoruta with shadows made once, as in the paper's Algorithm 2 |
| 03 | `fracatlas-better-model` | Frozen features, ConvNeXt-Tiny 384 fine-tuning, selector comparison |
| 04 | `fracatlas-first-ensemble-local.py` | First ensemble, run on a PC |
| 05 | `fracatlas-uc-fix` | UC-Boruta with the corrected chance level, and the shadow percentile check |
| 06 | `fracatlas-ensemble-uc` | 3-model ensembles |
| 07 | `fracatlas-ft-big` | Fine-tunes ConvNeXt-Small and ConvNeXt-Tiny 512, with a strict single-model check |
| 08 | `fracatlas-ens5` | The 5-model ensemble over 30 splits |
| 09 | `fracatlas-strict-ens` | Re-trains every model inside 5 splits, to check for leakage |
| 10, 11 | `fracatlas-nested-uc-a`, `-b` | UC-Boruta fitted inside each of 10 splits |
| 12, 13 | `fracatlas-fresh-a`, `-b` | The fixed pipeline on 10 fresh splits |
| 14 | `fracatlas-temperature-scaling` | ECE with and without temperature scaling, on our models and the reference setup |
| 15 | `fracatlas-uc-paper-backbones` | UC-Boruta on the reference study's backbones |
| 16 | `fracatlas-figure-data` | Per-image predictions for the figures |
| 17 | `fracatlas-uc-weights` | UC-Boruta under seven damage weightings |
| 18 | `fracatlas-our-pipeline` | Recomputes the results tables in one run |

## How to reproduce

1. Download FracAtlas [2] from Figshare (article 22363012) or Kaggle. It is public, de-identified and released under CC BY 4.0. The images are not in this repository.
2. Run the notebooks on Kaggle in order, as described in `notebooks/HOW_TO_RUN.md`. Feature extraction and fine-tuning need a GPU (we used a free T4). Selection and evaluation run on CPU. The 30 evaluation splits use `random_state = 1000 + r`, the fresh splits `2000 + r`, and the 5 cross-fitting folds `random_state = 7`.
3. To check the tables without re-training, run notebook 18. On Kaggle, all 1,290 recomputed split results matched the original runs.
4. To redraw the figures, run `python scripts/make_figures.py` and `python scripts/make_figures_overview.py` from the repository folder. They read `results/` and write `report/figures/`.
5. To rebuild the PDF, run `python -X utf8 report/make_pdf.py`. It needs Google Chrome.

The feature files (`.npz`, about 12 MB each) are left out because of their size. They are saved as Kaggle notebook outputs and Kaggle datasets under the same account.

Main Python packages: PyTorch, timm, scikit-learn, SciPy, NumPy, pandas and matplotlib, plus TensorFlow/Keras with Keras Tuner for the rebuild of the reference method.

## References

1. H. Gharoun, N. Yazdanjue, M. S. Khorshidi, F. Chen and A. H. Gandomi, "Leveraging neural networks and calibration measures for confident feature selection," IEEE Trans. Emerg. Topics Comput. Intell., vol. 9, no. 3, pp. 2179–2193, 2025, doi: 10.1109/TETCI.2025.3535659.
2. I. Abedeen et al., "FracAtlas: A dataset for fracture classification, localization and segmentation of musculoskeletal radiographs," Scientific Data, vol. 10, 2023, doi: 10.1038/s41597-023-02432-4.

The full reference list is in the report and in `report/papers.bib`.

## License

The code and our own files in this repository are released under the MIT License; see `LICENSE`. FracAtlas is not included and keeps its own licence (CC BY 4.0). The NeuroBoruta paper is cited, not included.
