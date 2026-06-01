"""Plotting utilities for generated reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_hr_diagram(df: pd.DataFrame, output_path: Path) -> None:
    """Save a Hertzsprung-Russell-style scatter plot."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, group in df.groupby("spectral_class"):
        ax.scatter(group["temperature_k"], group["absolute_magnitude"], s=18, alpha=0.65, label=label)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Absolute magnitude")
    ax.set_title("Synthetic Stellar Catalog: H-R Style Diagram")
    ax.legend(title="Spectral class", ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_confusion_matrix(labels: list[str], matrix: np.ndarray, output_path: Path) -> None:
    """Save a confusion matrix plot."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Best Classifier Confusion Matrix")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_clustering_plot(embedding, clusters, y_true, output_path: Path) -> None:
    """Save a PCA clustering visualization."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=clusters, s=18, alpha=0.7)
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("K-Means Clusters in PCA Space")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
