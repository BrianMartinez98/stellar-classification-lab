from __future__ import annotations

from stellar_ml.data import FEATURE_COLUMNS, SPECTRAL_CLASSES, generate_stellar_catalog, split_features_targets


def test_generate_catalog_has_expected_shape_and_columns():
    df = generate_stellar_catalog(n_samples=140, random_state=7)
    assert len(df) == 140
    for column in FEATURE_COLUMNS + ["spectral_class", "star_id"]:
        assert column in df.columns


def test_generate_catalog_contains_all_spectral_classes():
    df = generate_stellar_catalog(n_samples=140, random_state=7)
    assert set(df["spectral_class"].unique()) == set(SPECTRAL_CLASSES)


def test_split_features_targets():
    df = generate_stellar_catalog(n_samples=140, random_state=7)
    X, y_class, y_reg = split_features_targets(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(y_class) == len(y_reg)
