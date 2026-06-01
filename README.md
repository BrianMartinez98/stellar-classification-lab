# Stellar Classification Lab

Personal applied machine learning project focused on **stellar classification** using reproducible Python workflows.

The goal of this repository is not to claim production-level astronomy expertise. It is a portfolio project designed to show that I can build a clean machine learning workflow: dataset preparation, reusable code modules, classical ML models, cross-validation, metrics, reports, figures, tests, and documentation.

## Project idea

The project uses a synthetic but astronomy-inspired stellar catalog. Each row represents a star with tabular features such as temperature, luminosity, radius, color index, mass, metallicity, and absolute magnitude.

The main tasks are:

1. **Classification**: predict the star's spectral class: `O`, `B`, `A`, `F`, `G`, `K`, or `M`.
2. **Regression**: estimate absolute magnitude from the remaining features.
3. **Clustering**: use PCA and K-Means to explore whether stars group naturally by physical features.

The dataset is generated locally so the project can be run without external downloads or data-access issues.

## Why this project

I wanted a machine learning project that was more substantial than isolated exercises but still realistic for a foundations-level ML portfolio. The theme is astronomy because it is visually and conceptually more interesting than standard toy datasets, while the methods remain classical and explainable.

## Methods used

- Train/test split
- Cross-validation
- Scikit-learn pipelines
- Feature scaling
- Logistic Regression
- K-Nearest Neighbors
- Random Forests
- Linear Regression
- K-Means clustering
- PCA visualization
- Classification metrics: accuracy and macro F1
- Regression metrics: MAE, RMSE, and R²
- Clustering metrics: silhouette score and adjusted Rand index

## Repository structure

```text
stellar-classification-lab/
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/stellar_ml/
│   ├── data.py
│   ├── models.py
│   ├── evaluation.py
│   ├── plotting.py
│   ├── reporting.py
│   └── cli.py
├── experiments/
│   ├── run_classification.py
│   ├── run_regression.py
│   ├── run_clustering.py
│   └── run_all.py
├── reports/
│   ├── model_report.md
│   ├── figures/
│   └── model_cards/
├── docs/
├── tests/
├── data/
└── notebooks/
```

## Quick start

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Run the full experiment pipeline:

```bash
python experiments/run_all.py
```

Run tests:

```bash
pytest
```

## Generated outputs

After running `python experiments/run_all.py`, the project generates:

```text
reports/classification_results.csv
reports/regression_results.csv
reports/clustering_metrics.json
reports/model_report.md
reports/model_cards/stellar_model_card.md
reports/figures/hr_diagram.png
reports/figures/confusion_matrix.png
reports/figures/clustering_pca.png
```

## Example interpretation

The classification task asks whether classical ML models can recover the spectral class from stellar features. Since the catalog is generated from documented relationships, the results should be interpreted as a workflow demonstration rather than a real astronomy benchmark.

The clustering task is useful because it shows whether an unsupervised method can recover structure similar to the known spectral labels.

## Limitations

This repository uses a synthetic catalog. That makes the project reproducible and portfolio-friendly, but it also means the results should not be interpreted as scientific claims about real stellar surveys. A natural future extension would be to adapt the pipeline to a public astronomical catalog.

## Status

Portfolio-ready practice project.
