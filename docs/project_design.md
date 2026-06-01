# Project Design

## Objective

Build a professional-looking machine learning repository around a space-themed classification problem.

The project is intentionally classical: the goal is not deep learning or astrophysics research, but a clean applied ML workflow.

## Problem framing

The repository contains three related tasks:

1. Predict stellar spectral class from tabular features.
2. Predict absolute magnitude from the remaining stellar features.
3. Cluster stars with PCA + K-Means and compare the clusters with known labels.

## Why synthetic data?

The project uses a generated dataset so that anyone can run it immediately without Kaggle credentials, API keys, external downloads, or licensing uncertainty. The generator is documented and deterministic.

## Design choices

- `src/stellar_ml/` contains reusable modules.
- `experiments/` contains executable scripts.
- `reports/` contains generated results and figures.
- `tests/` checks data generation, model construction, and evaluation outputs.

This layout is meant to look like a real small ML codebase rather than a single notebook.
