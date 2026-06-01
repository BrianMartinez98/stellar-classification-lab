from __future__ import annotations

from pathlib import Path

from stellar_ml.data import FEATURE_COLUMNS, REGRESSION_TARGET, load_catalog, split_features_targets
from stellar_ml.evaluation import evaluate_regressors
from stellar_ml.models import build_regression_models

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    df = load_catalog(ROOT / "data" / "stellar_catalog.csv")
    X, _, y_reg = split_features_targets(df)

    # To avoid target leakage when predicting absolute magnitude, remove that
    # column from the feature matrix for the regression task.
    X_reg = X[[col for col in FEATURE_COLUMNS if col != REGRESSION_TARGET]]
    results, _ = evaluate_regressors(build_regression_models(), X_reg, y_reg)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "regression_results.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
