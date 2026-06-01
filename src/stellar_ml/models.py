"""Model factories for classification, regression, and clustering."""

from __future__ import annotations

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_classification_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Return classical classification pipelines."""

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=random_state)),
            ]
        ),
        "knn_classifier": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=7)),
            ]
        ),
        "random_forest_classifier": Pipeline(
            steps=[
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=8,
                        random_state=random_state,
                        class_weight="balanced",
                    ),
                )
            ]
        ),
    }


def build_regression_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Return classical regression pipelines."""

    return {
        "linear_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "knn_regressor": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(n_neighbors=7)),
            ]
        ),
        "random_forest_regressor": Pipeline(
            steps=[
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        max_depth=10,
                        random_state=random_state,
                    ),
                )
            ]
        ),
    }


def build_clustering_pipeline(n_clusters: int = 7, random_state: int = 42) -> Pipeline:
    """Return a scaling + PCA + K-Means clustering pipeline."""

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=2, random_state=random_state)),
            ("model", KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)),
        ]
    )
