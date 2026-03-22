from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


RAW_PATH = Path("data/raw/AirQualityUCI.csv")
PROCESSED_DIR = Path("data/processed")


def load_params() -> dict:
    with Path("params.yaml").open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["prepare"]


def print_missing_counts(df: pd.DataFrame) -> None:
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("Aucune valeur manquante apres nettoyage initial.")
        return
    print("Valeurs manquantes par colonne:")
    for column, count in missing.items():
        print(f"  - {column}: {int(count)}")


def main() -> None:
    try:
        params = load_params()
        target_col = params["target_col"]
        missing_value = params["missing_value"]
        threshold = params["co_high_threshold"]

        print(f"Lecture du dataset brut: {RAW_PATH.resolve()}")
        df = pd.read_csv(RAW_PATH, sep=";", decimal=",", encoding="latin-1")
        raw_shape = df.shape

        df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        df = df.replace(missing_value, pd.NA)
        df = df.dropna(subset=[target_col]).copy()

        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        df = df.dropna(subset=[target_col]).copy()
        df["high_pollution"] = (df[target_col] >= threshold).astype(int)

        cleaned_shape = df.shape
        print(f"Shape brute: {raw_shape}")
        print(f"Shape apres nettoyage: {cleaned_shape}")
        print_missing_counts(df)

        class_counts = df["high_pollution"].value_counts().sort_index()
        print("Distribution de high_pollution:")
        for label, count in class_counts.items():
            ratio = count / len(df)
            print(f"  - Classe {label}: {count} ({ratio:.2%})")

        test_size = params["test_size"]
        val_size = params["val_size"]
        random_state = params["random_state"]
        val_relative = val_size / (1 - test_size)

        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=df["high_pollution"],
        )
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_relative,
            random_state=random_state,
            stratify=train_val_df["high_pollution"],
        )

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
        val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
        test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

        print(
            "Tailles des splits: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )
    except Exception as exc:
        print(f"Echec du stage prepare: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
