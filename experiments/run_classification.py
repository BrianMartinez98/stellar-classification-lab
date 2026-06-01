from __future__ import annotations

from pathlib import Path

from stellar_ml.data import load_catalog, split_features_targets
from stellar_ml.evaluation import evaluate_classifiers
from stellar_ml.models import build_classification_models
from stellar_ml.plotting import save_confusion_matrix, save_hr_diagram

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    df = load_catalog(ROOT / "data" / "stellar_catalog.csv")
    X, y_class, _ = split_features_targets(df)

    results, _, details = evaluate_classifiers(build_classification_models(), X, y_class)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "classification_results.csv", index=False)
    save_hr_diagram(df, REPORTS / "figures" / "hr_diagram.png")
    save_confusion_matrix(
        labels=details["labels"],
        matrix=details["confusion_matrix"],
        output_path=REPORTS / "figures" / "confusion_matrix.png",
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
