"""Evaluation helpers for supervised and unsupervised experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split


def evaluate_classifiers(models: dict, X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """Fit and evaluate classification models."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    rows = []
    fitted = {}
    predictions = {}
    for name, model in models.items():
        cv_result = cross_validate(
            model,
            X_train,
            y_train,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            cv=cv,
            n_jobs=None,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        fitted[name] = model
        predictions[name] = y_pred
        rows.append(
            {
                "model": name,
                "cv_accuracy_mean": float(cv_result["test_accuracy"].mean()),
                "cv_f1_macro_mean": float(cv_result["test_f1_macro"].mean()),
                "test_accuracy": float(accuracy_score(y_test, y_pred)),
                "test_f1_macro": float(f1_score(y_test, y_pred, average="macro")),
            }
        )

    results = pd.DataFrame(rows).sort_values("test_f1_macro", ascending=False).reset_index(drop=True)
    best_name = str(results.loc[0, "model"])
    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, predictions[best_name], labels=labels)
    return results, fitted, {"best_model": best_name, "labels": labels, "confusion_matrix": cm}


def evaluate_regressors(models: dict, X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """Fit and evaluate regression models."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
    )

    rows = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        fitted[name] = model
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        rows.append(
            {
                "model": name,
                "test_mae": float(mean_absolute_error(y_test, y_pred)),
                "test_rmse": rmse,
                "test_r2": float(r2_score(y_test, y_pred)),
            }
        )

    results = pd.DataFrame(rows).sort_values("test_rmse", ascending=True).reset_index(drop=True)
    return results, fitted


def evaluate_clustering(pipeline, X: pd.DataFrame, y_true: pd.Series | None = None):
    """Fit a clustering pipeline and report unsupervised metrics."""

    cluster_labels = pipeline.fit_predict(X)
    X_embedded = pipeline.named_steps["pca"].transform(pipeline.named_steps["scaler"].transform(X))
    metrics = {
        "silhouette_score": float(silhouette_score(X_embedded, cluster_labels)),
        "n_clusters": int(len(set(cluster_labels))),
    }
    if y_true is not None:
        metrics["adjusted_rand_score"] = float(adjusted_rand_score(y_true, cluster_labels))
    return metrics, cluster_labels, X_embedded
