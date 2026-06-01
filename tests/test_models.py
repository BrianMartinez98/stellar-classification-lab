from __future__ import annotations

from stellar_ml.models import build_classification_models, build_clustering_pipeline, build_regression_models


def test_classification_model_factory_returns_three_models():
    models = build_classification_models()
    assert set(models) == {"logistic_regression", "knn_classifier", "random_forest_classifier"}


def test_regression_model_factory_returns_three_models():
    models = build_regression_models()
    assert set(models) == {"linear_regression", "knn_regressor", "random_forest_regressor"}


def test_clustering_pipeline_has_expected_steps():
    pipeline = build_clustering_pipeline()
    assert list(pipeline.named_steps) == ["scaler", "pca", "model"]
