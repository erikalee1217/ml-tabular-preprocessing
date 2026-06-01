from pathlib import Path

import pandas as pd


RAW_DATA_PATH = Path("data/raw_passengers.csv")
OUTPUT_DATA_PATH = Path("data/processed_passengers.csv")


def load_data(path: Path) -> pd.DataFrame:
    """Load the raw tabular dataset from CSV into a Pandas DataFrame."""
    return pd.read_csv(path)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply reusable preprocessing steps to a tabular DataFrame."""
    processed = df.copy()

    # Step 1: Drop identifier columns
    if "PassengerId" in processed.columns:
        processed = processed.drop(columns=["PassengerId"])

    # Separate the target from features so preprocessing does not alter labels
    target_column = "Survived"
    target = processed[target_column] if target_column in processed.columns else None
    features = processed.drop(columns=[target_column]) if target_column in processed.columns else processed

    # Step 2: Handle missing values
    numeric_columns = features.select_dtypes(include=["number"]).columns
    categorical_columns = features.select_dtypes(include=["object", "category"]).columns

    for column in numeric_columns:
        features[column] = features[column].fillna(features[column].median())

    for column in categorical_columns:
        features[column] = features[column].fillna(features[column].mode()[0])

    # Step 3: Standardize numeric features
    for column in numeric_columns:
        std = features[column].std()
        if std != 0:
            features[column] = (features[column] - features[column].mean()) / std
        else:
            features[column] = 0

    # Step 4: One-hot encode categorical features
    features = pd.get_dummies(features, columns=categorical_columns, drop_first=False)

    # Reattach the target column at the end, unchanged
    if target is not None:
        features[target_column] = target

    return features


def save_data(df: pd.DataFrame, path: Path) -> None:
    """Save the transformed DataFrame to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main() -> None:
    """Run the full preprocessing workflow."""
    raw_df = load_data(RAW_DATA_PATH)
    processed_df = preprocess_data(raw_df)
    save_data(processed_df, OUTPUT_DATA_PATH)
    print(f"Processed data saved to {OUTPUT_DATA_PATH}")


if __name__ == "__main__":
    main()
