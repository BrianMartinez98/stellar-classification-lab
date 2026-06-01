from __future__ import annotations

import json
from pathlib import Path

from stellar_ml.data import load_catalog, split_features_targets
from stellar_ml.evaluation import evaluate_clustering
from stellar_ml.models import build_clustering_pipeline
from stellar_ml.plotting import save_clustering_plot

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    df = load_catalog(ROOT / "data" / "stellar_catalog.csv")
    X, y_class, _ = split_features_targets(df)

    metrics, clusters, embedding = evaluate_clustering(build_clustering_pipeline(), X, y_class)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "clustering_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_clustering_plot(embedding, clusters, y_class, REPORTS / "figures" / "clustering_pca.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
