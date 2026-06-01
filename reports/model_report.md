# Stellar Classification Lab - Model Report

This report is generated from the experiment scripts in `experiments/`.

## Classification task

Predict the star's spectral class from tabular stellar features.

| model                    |   cv_accuracy_mean |   cv_f1_macro_mean |   test_accuracy |   test_f1_macro |
|:-------------------------|-------------------:|-------------------:|----------------:|----------------:|
| random_forest_classifier |             1      |             1      |          1      |          1      |
| logistic_regression      |             0.9676 |             0.9676 |          0.9771 |          0.9772 |
| knn_classifier           |             0.9705 |             0.9706 |          0.9771 |          0.9772 |

## Regression task

Predict absolute magnitude from the same feature set.

| model                   |   test_mae |   test_rmse |   test_r2 |
|:------------------------|-----------:|------------:|----------:|
| random_forest_regressor |     0.1034 |      0.1313 |    0.9995 |
| knn_regressor           |     0.5837 |      0.8679 |    0.9784 |
| linear_regression       |     0.7724 |      1.0455 |    0.9687 |

## Clustering task

Cluster stars in a reduced PCA space and compare the unsupervised grouping with the known synthetic spectral labels.

| metric | value |
|---|---:|
| silhouette_score | 0.3569 |
| adjusted_rand_score | 0.3575 |
| n_clusters | 7 |

## Figures

- `reports/figures/hr_diagram.png`
- `reports/figures/confusion_matrix.png`
- `reports/figures/clustering_pca.png`

## Interpretation

The project is designed as a portfolio-oriented ML workflow rather than a scientific astronomy result. The dataset is synthetic and documented, which makes the repository reproducible without external downloads. The main technical value is the complete workflow: data generation, feature selection, reusable model factories, model comparison, cross-validation, test-set evaluation, clustering, reporting, figures, and tests.
