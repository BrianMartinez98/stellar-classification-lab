from __future__ import annotations

from stellar_ml.data import FEATURE_COLUMNS, REGRESSION_TARGET, generate_stellar_catalog, split_features_targets
from stellar_ml.evaluation import evaluate_classifiers, evaluate_clustering, evaluate_regressors
from stellar_ml.models import build_classification_models, build_clustering_pipeline, build_regression_models


def test_classifier_evaluation_returns_metrics():
    df = generate_stellar_catalog(n_samples=210, random_state=5)
    X, y_class, _ = split_features_targets(df)
    results, _, details = evaluate_classifiers(build_classification_models(), X, y_class)
    assert "test_f1_macro" in results.columns
    assert len(results) == 3
    assert details["confusion_matrix"].shape == (7, 7)


def test_regression_evaluation_returns_metrics():
    df = generate_stellar_catalog(n_samples=210, random_state=5)
    X, _, y_reg = split_features_targets(df)
    X_reg = X[[col for col in FEATURE_COLUMNS if col != REGRESSION_TARGET]]
    results, _ = evaluate_regressors(build_regression_models(), X_reg, y_reg)
    assert "test_rmse" in results.columns
    assert len(results) == 3


def test_clustering_evaluation_returns_metrics():
    df = generate_stellar_catalog(n_samples=210, random_state=5)
    X, y_class, _ = split_features_targets(df)
    metrics, labels, embedding = evaluate_clustering(build_clustering_pipeline(), X, y_class)
    assert "silhouette_score" in metrics
    assert len(labels) == len(X)
    assert embedding.shape[1] == 2
