from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


FEATURES_DIR = Path("data/features")
MODEL_PATH = Path("models/model.pkl")
SCORES_PATH = Path("metrics/scores.json")
EXCLUDED_COLUMNS = {"CO(GT)", "high_pollution", "Date", "Time"}


def load_params() -> dict:
    with Path("params.yaml").open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["train"]


def select_features(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in EXCLUDED_COLUMNS]


def build_model(params: dict, n_jobs: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        random_state=params["random_state"],
        class_weight="balanced",
        n_jobs=n_jobs,
    )


def main() -> None:
    try:
        params = load_params()
        train_df = pd.read_csv(FEATURES_DIR / "train_feat.csv")
        val_df = pd.read_csv(FEATURES_DIR / "val_feat.csv")

        feature_columns = select_features(train_df)
        X_train = train_df[feature_columns]
        y_train = train_df["high_pollution"]
        X_val = val_df[feature_columns]
        y_val = val_df["high_pollution"]

        requested_n_jobs = -1
        used_n_jobs = requested_n_jobs
        model = build_model(params, requested_n_jobs)
        try:
            model.fit(X_train, y_train)
        except PermissionError:
            used_n_jobs = 1
            print(
                "Parallelisme n_jobs=-1 indisponible sur cet environnement Windows; nouvel essai avec n_jobs=1."
            )
            model = build_model(params, used_n_jobs)
            model.fit(X_train, y_train)

        val_pred = model.predict(X_val)
        val_proba = model.predict_proba(X_val)[:, 1]
        scores = {
            "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 6),
            "val_f1": round(float(f1_score(y_val, val_pred)), 6),
            "val_roc_auc": round(float(roc_auc_score(y_val, val_proba)), 6),
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "requested_n_jobs": requested_n_jobs,
            "used_n_jobs": used_n_jobs,
        }

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with MODEL_PATH.open("wb") as stream:
            pickle.dump(
                {
                    "model": model,
                    "features": feature_columns,
                },
                stream,
            )

        SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SCORES_PATH.open("w", encoding="utf-8") as stream:
            json.dump(scores, stream, indent=2)

        importances = (
            pd.Series(model.feature_importances_, index=feature_columns)
            .sort_values(ascending=False)
            .head(5)
        )
        print(f"Scores validation: {scores}")
        print("Top 5 feature importances:")
        for feature, value in importances.items():
            print(f"  - {feature}: {value:.4f}")
    except Exception as exc:
        print(f"Echec du stage train: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
