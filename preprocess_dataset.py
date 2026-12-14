
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

RAW_DATA_PATH = (
    ROOT
    / "data"
    / "raw"
    / "programs_detailed_boostcamp_kaggle.csv"
)

PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DATA_PATH = (
    PROCESSED_DIR / "programs_cleaned.parquet"
)

REPORT_PATH = (
    PROCESSED_DIR / "preprocessing_report.json"
)

METADATA_PATH = (
    PROCESSED_DIR / "preprocessing_metadata.json"
)


def preprocess_dataset() -> pd.DataFrame:

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading raw dataset...")

    df = pd.read_csv(
        RAW_DATA_PATH,
        low_memory=False,
    )

    original_rows = len(df)

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    required_columns = [
        "exercise_name",
        "sets",
        "reps",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Removing exact duplicate rows...")

    duplicate_rows = int(
        df.duplicated().sum()
    )

    df = df.drop_duplicates().copy()

    rows_after_deduplication = len(df)

    print("Cleaning exercise names...")

    df["exercise_name"] = (
        df["exercise_name"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    empty_exercise_names = int(
        df["exercise_name"].eq("").sum()
    )

    df = df[
        df["exercise_name"].ne("")
    ].copy()

    print("Converting numeric columns...")

    numeric_columns = [
        "sets",
        "reps",
        "intensity",
        "week",
        "day",
    ]

    for column in numeric_columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    print("Creating derived prescription columns...")

    # Negative repetitions in the source dataset
    # represent duration in seconds.

    df["duration_seconds"] = np.where(
        df["reps"] < 0,
        df["reps"].abs(),
        np.nan,
    )

    # Positive repetitions are treated as rep counts.

    df["rep_count"] = df["reps"].where(
        df["reps"] > 0,
        np.nan,
    )

    print("Saving prepared dataset...")

    df.to_parquet(
        PROCESSED_DATA_PATH,
        index=False,
        engine="pyarrow",
    )

    report = {
        "raw_rows": int(original_rows),
        "duplicate_rows_removed": duplicate_rows,
        "rows_after_deduplication": int(
            rows_after_deduplication
        ),
        "empty_exercise_names_removed": (
            empty_exercise_names
        ),
        "final_rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": {
            column: int(value)
            for column, value in (
                df.isna().sum().to_dict().items()
            )
        },
        "unique_exercises": int(
            df["exercise_name"].nunique()
        ),
        "negative_reps_count_in_raw_after_cleaning": (
            int((df["reps"] < 0).sum())
        ),
        "duration_records": int(
            df["duration_seconds"].notna().sum()
        ),
        "rep_records": int(
            df["rep_count"].notna().sum()
        ),
    }

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    metadata = {
        "source_file": RAW_DATA_PATH.name,
        "processed_file": PROCESSED_DATA_PATH.name,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "preprocessing_version": 1,
        "rows": int(len(df)),
        "columns": list(df.columns),
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\nPreprocessing completed.")

    print(
        f"Original rows: {original_rows:,}"
    )

    print(
        f"Duplicates removed: {duplicate_rows:,}"
    )

    print(
        f"Final rows: {len(df):,}"
    )

    print(
        f"Unique exercises: "
        f"{df['exercise_name'].nunique():,}"
    )

    print(
        f"Processed dataset saved to: "
        f"{PROCESSED_DATA_PATH}"
    )

    print(
        f"Report saved to: {REPORT_PATH}"
    )

    return df


if __name__ == "__main__":
    preprocess_dataset()
