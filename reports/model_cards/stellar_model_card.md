# Model Card: Stellar Classification Lab

## Intended use

Personal applied machine learning practice project. The models are intended to demonstrate ML fundamentals, reproducible pipelines, metrics, and project organization.

## Not intended for

Scientific inference, real telescope catalog classification, production astronomy pipelines, or high-stakes decision-making.

## Data

The included catalog is synthetic but astronomy-inspired. It contains tabular features such as temperature, luminosity, radius, absolute magnitude, color index, mass, and metallicity.

## Best models from the current run

- Classification: `random_forest_classifier`
- Regression: `random_forest_regressor`

## Evaluation

Classification is evaluated with accuracy and macro F1. Regression is evaluated with MAE, RMSE, and R². Clustering is evaluated with silhouette score and adjusted Rand index against known synthetic labels.

## Limitations

Because the dataset is generated, model performance should not be interpreted as performance on real astronomical survey data. The purpose of the repository is workflow quality and classical ML understanding.
