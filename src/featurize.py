from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml


PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")
SPLITS = ("train", "val", "test")
EXCLUDED_COLUMNS = {"CO(GT)", "high_pollution", "Date", "Time"}
RUSHHOUR_HOURS = {7, 8, 9, 17, 18, 19}


def load_params() -> dict:
    with Path("params.yaml").open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["featurize"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()
    datetime_series = pd.to_datetime(
        engineered["Date"].astype(str).str.strip() + " " + engineered["Time"].astype(str).str.strip(),
        format="%d/%m/%Y %H.%M.%S",
        errors="coerce",
    )
    engineered["hour"] = datetime_series.dt.hour.astype("float64")
    engineered["dayofweek"] = datetime_series.dt.dayofweek.astype("float64")
    engineered["month"] = datetime_series.dt.month.astype("float64")
    engineered["is_weekend"] = datetime_series.dt.dayofweek.isin([5, 6]).astype("float64")
    engineered["is_rushhour"] = datetime_series.dt.hour.isin(RUSHHOUR_HOURS).astype("float64")
    return engineered


def prepare_numeric_columns(
    train_df: pd.DataFrame, other_splits: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], list[str]]:
    numeric_candidates = [col for col in train_df.columns if col not in EXCLUDED_COLUMNS]

    for frame in [train_df, *other_splits.values()]:
        for column in numeric_candidates:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    feature_columns = [
        col for col in numeric_candidates if pd.api.types.is_numeric_dtype(train_df[col])
    ]
    return train_df, other_splits, feature_columns


def drop_incomplete_rows(
    df: pd.DataFrame, feature_columns: list[str], min_non_missing_ratio: float = 0.5
) -> pd.DataFrame:
    required_count = max(1, int(len(feature_columns) * min_non_missing_ratio))
    return df.dropna(subset=feature_columns, thresh=required_count).copy()


def minmax_scale(
    split_df: pd.DataFrame,
    feature_columns: list[str],
    minimums: pd.Series,
    maximums: pd.Series,
) -> pd.DataFrame:
    scaled = split_df.copy()
    denominators = (maximums - minimums).replace(0, 1)
    scaled.loc[:, feature_columns] = (
        scaled.loc[:, feature_columns].astype("float64") - minimums
    ) / denominators
    return scaled


def main() -> None:
    try:
        params = load_params()
        split_frames = {
            split: pd.read_csv(PROCESSED_DIR / f"{split}.csv") for split in SPLITS
        }

        if params.get("add_time_features", True):
            split_frames = {
                split: add_time_features(df) for split, df in split_frames.items()
            }

        train_df = split_frames["train"]
        other_splits = {key: value for key, value in split_frames.items() if key != "train"}
        train_df, other_splits, feature_columns = prepare_numeric_columns(train_df, other_splits)
        split_frames = {"train": train_df, **other_splits}

        if params.get("drop_na_rows", True):
            split_frames = {
                split: drop_incomplete_rows(df, feature_columns)
                for split, df in split_frames.items()
            }

        medians = split_frames["train"][feature_columns].median()
        for split, df in split_frames.items():
            split_frames[split].loc[:, feature_columns] = (
                df.loc[:, feature_columns].astype("float64").fillna(medians)
            )

        if params.get("normalize", True):
            minimums = split_frames["train"][feature_columns].min()
            maximums = split_frames["train"][feature_columns].max()
            split_frames = {
                split: minmax_scale(df, feature_columns, minimums, maximums)
                for split, df in split_frames.items()
            }

        FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        saved_columns = feature_columns + ["high_pollution"]
        for split, df in split_frames.items():
            output_df = df.loc[:, saved_columns].copy()
            output_df.to_csv(FEATURES_DIR / f"{split}_feat.csv", index=False)
            print(f"{split}: {len(output_df)} lignes")

        print(f"Nombre de features: {len(feature_columns)}")
        print(f"Liste des features: {feature_columns}")
    except Exception as exc:
        print(f"Echec du stage featurize: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
