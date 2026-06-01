"""Markdown report generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def dataframe_to_markdown(df: pd.DataFrame, float_format: str = ".4f") -> str:
    """Convert a dataframe to GitHub-flavored Markdown."""

    formatted = df.copy()
    for col in formatted.select_dtypes(include="number").columns:
        formatted[col] = formatted[col].map(lambda x: f"{x:{float_format}}")
    return formatted.to_markdown(index=False)


def write_model_report(
    output_path: Path,
    classification_results: pd.DataFrame,
    regression_results: pd.DataFrame,
    clustering_metrics: dict,
) -> None:
    """Write the main experiment report."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = f"""# Stellar Classification Lab - Model Report

This report is generated from the experiment scripts in `experiments/`.

## Classification task

Predict the star's spectral class from tabular stellar features.

{dataframe_to_markdown(classification_results)}

## Regression task

Predict absolute magnitude from the same feature set.

{dataframe_to_markdown(regression_results)}

## Clustering task

Cluster stars in a reduced PCA space and compare the unsupervised grouping with the known synthetic spectral labels.

| metric | value |
|---|---:|
| silhouette_score | {clustering_metrics['silhouette_score']:.4f} |
| adjusted_rand_score | {clustering_metrics.get('adjusted_rand_score', float('nan')):.4f} |
| n_clusters | {clustering_metrics['n_clusters']} |

## Figures

- `reports/figures/hr_diagram.png`
- `reports/figures/confusion_matrix.png`
- `reports/figures/clustering_pca.png`

## Interpretation

The project is designed as a portfolio-oriented ML workflow rather than a scientific astronomy result. The dataset is synthetic and documented, which makes the repository reproducible without external downloads. The main technical value is the complete workflow: data generation, feature selection, reusable model factories, model comparison, cross-validation, test-set evaluation, clustering, reporting, figures, and tests.
"""
    output_path.write_text(content, encoding="utf-8")


def write_model_card(output_path: Path, best_classifier_name: str, best_regressor_name: str) -> None:
    """Write a concise model card for portfolio review."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        f"""# Model Card: Stellar Classification Lab

## Intended use

Personal applied machine learning practice project. The models are intended to demonstrate ML fundamentals, reproducible pipelines, metrics, and project organization.

## Not intended for

Scientific inference, real telescope catalog classification, production astronomy pipelines, or high-stakes decision-making.

## Data

The included catalog is synthetic but astronomy-inspired. It contains tabular features such as temperature, luminosity, radius, absolute magnitude, color index, mass, and metallicity.

## Best models from the current run

- Classification: `{best_classifier_name}`
- Regression: `{best_regressor_name}`

## Evaluation

Classification is evaluated with accuracy and macro F1. Regression is evaluated with MAE, RMSE, and R². Clustering is evaluated with silhouette score and adjusted Rand index against known synthetic labels.

## Limitations

Because the dataset is generated, model performance should not be interpreted as performance on real astronomical survey data. The purpose of the repository is workflow quality and classical ML understanding.
""",
        encoding="utf-8",
    )
