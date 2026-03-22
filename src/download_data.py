from __future__ import annotations

import sys
from pathlib import Path
from pprint import pprint

import pandas as pd
from ucimlrepo import fetch_ucirepo


RAW_PATH = Path("data/raw/AirQualityUCI.csv")


def count_sentinel_values(df: pd.DataFrame, sentinel: int = -200) -> int:
    comparable = df.copy()
    object_cols = comparable.select_dtypes(include=["object"]).columns
    if len(object_cols) > 0:
        comparable.loc[:, object_cols] = comparable.loc[:, object_cols].apply(
            lambda col: col.astype(str).str.strip()
        )
    return int((comparable == sentinel).sum().sum() + (comparable == str(sentinel)).sum().sum())


def build_raw_dataframe(dataset) -> pd.DataFrame:
    original = getattr(dataset.data, "original", None)
    if isinstance(original, pd.DataFrame) and not original.empty:
        return original.copy()

    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy() if dataset.data.targets is not None else pd.DataFrame()
    if not targets.empty:
        overlapping = [col for col in targets.columns if col in features.columns]
        targets = targets.drop(columns=overlapping)
    return pd.concat([features, targets], axis=1)


def main() -> None:
    try:
        print("Telechargement du dataset UCI Air Quality (id=360)...")
        air_quality = fetch_ucirepo(id=360)

        print("\nMetadata:")
        pprint(air_quality.metadata)

        print("\nVariables:")
        print(air_quality.variables)

        raw_df = build_raw_dataframe(air_quality)
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(RAW_PATH, sep=";", decimal=",", encoding="latin-1", index=False)

        verified_df = pd.read_csv(RAW_PATH, sep=";", decimal=",", encoding="latin-1")
        sentinel_count = count_sentinel_values(verified_df, sentinel=-200)

        print("\nVerification du fichier sauvegarde:")
        print(f"Shape: {verified_df.shape}")
        print(f"Colonnes: {list(verified_df.columns)}")
        print(f"Nombre de valeurs -200: {sentinel_count}")
        print(f"CSV sauvegarde: {RAW_PATH.resolve()}")
        print(f"Nombre de lignes: {verified_df.shape[0]}")
        print(f"Nombre de colonnes: {verified_df.shape[1]}")
    except Exception as exc:
        print(f"Echec du telechargement ou de la sauvegarde des donnees: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
