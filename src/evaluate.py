from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score


FEATURES_DIR = Path("data/features")
MODEL_PATH = Path("models/model.pkl")
REPORT_PATH = Path("metrics/report.json")


def load_params() -> dict:
    with Path("params.yaml").open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["evaluate"]


def main() -> None:
    try:
        params = load_params()
        test_df = pd.read_csv(FEATURES_DIR / "test_feat.csv")

        with MODEL_PATH.open("rb") as stream:
            payload = pickle.load(stream)
        model = payload["model"]
        feature_columns = payload["features"]

        X_test = test_df[feature_columns]
        y_test = test_df["high_pollution"]
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        matrix = confusion_matrix(y_test, y_pred)
        report_text = classification_report(y_test, y_pred)
        report = {
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
            "test_f1": round(float(f1_score(y_test, y_pred)), 6),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 6),
            "threshold_ok": bool(accuracy_score(y_test, y_pred) >= params["threshold"]),
            "n_test": int(len(test_df)),
            "confusion_matrix": matrix.tolist(),
            "classification_report": classification_report(y_test, y_pred, output_dict=True),
        }

        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with REPORT_PATH.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)

        print(f"Report test: {report}")
        print(
            "Seuil de validation atteint."
            if report["threshold_ok"]
            else "Seuil de validation non atteint."
        )
        print("Matrice de confusion:")
        print(matrix)
        print("Classification report:")
        print(report_text)
    except Exception as exc:
        print(f"Echec du stage evaluate: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
