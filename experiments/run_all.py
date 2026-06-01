from __future__ import annotations

import json
from pathlib import Path

from stellar_ml.data import FEATURE_COLUMNS, REGRESSION_TARGET, load_catalog, save_default_catalog, split_features_targets
from stellar_ml.evaluation import evaluate_classifiers, evaluate_clustering, evaluate_regressors
from stellar_ml.models import build_classification_models, build_clustering_pipeline, build_regression_models
from stellar_ml.plotting import save_clustering_plot, save_confusion_matrix, save_hr_diagram
from stellar_ml.reporting import write_model_card, write_model_report

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA_PATH = ROOT / "data" / "stellar_catalog.csv"


def main() -> None:
    save_default_catalog(DATA_PATH)
    df = load_catalog(DATA_PATH)
    X, y_class, y_reg = split_features_targets(df)

    class_results, _, class_details = evaluate_classifiers(build_classification_models(), X, y_class)
    X_reg = X[[col for col in FEATURE_COLUMNS if col != REGRESSION_TARGET]]
    reg_results, _ = evaluate_regressors(build_regression_models(), X_reg, y_reg)
    cluster_metrics, clusters, embedding = evaluate_clustering(build_clustering_pipeline(), X, y_class)

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    (REPORTS / "model_cards").mkdir(exist_ok=True)

    class_results.to_csv(REPORTS / "classification_results.csv", index=False)
    reg_results.to_csv(REPORTS / "regression_results.csv", index=False)
    (REPORTS / "clustering_metrics.json").write_text(json.dumps(cluster_metrics, indent=2), encoding="utf-8")

    save_hr_diagram(df, REPORTS / "figures" / "hr_diagram.png")
    save_confusion_matrix(
        labels=class_details["labels"],
        matrix=class_details["confusion_matrix"],
        output_path=REPORTS / "figures" / "confusion_matrix.png",
    )
    save_clustering_plot(embedding, clusters, y_class, REPORTS / "figures" / "clustering_pca.png")

    write_model_report(REPORTS / "model_report.md", class_results, reg_results, cluster_metrics)
    write_model_card(
        REPORTS / "model_cards" / "stellar_model_card.md",
        best_classifier_name=str(class_results.loc[0, "model"]),
        best_regressor_name=str(reg_results.loc[0, "model"]),
    )

    print("Generated data, metrics, figures, report, and model card.")
    print(f"Best classifier: {class_results.loc[0, 'model']}")
    print(f"Best regressor: {reg_results.loc[0, 'model']}")


if __name__ == "__main__":
    main()
