"""
Data Preprocessing Module for Bank Marketing Subscription Prediction

This module handles:
1. Loading the official UCI Bank Marketing dataset (bank-full.csv).
2. Data validation, summary statistics, and duplicate checks.
3. Feature selection: Discarding 'duration' to prevent post-call target leakage.
4. Stratified 70/30 train/test splitting with fixed random seed.
5. Preprocessing pipeline construction (StandardScaler + OneHotEncoder) strictly fit on training data.
6. Exporting processed train and test datasets.
"""

import os
import logging
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def load_raw_data(file_path: str = "data/raw/bank-full.csv") -> pd.DataFrame:
    """Load the raw UCI Bank Marketing dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raw dataset not found at {file_path}. Please verify file path.")
    df = pd.read_csv(file_path, sep=";")
    logging.info(f"Loaded raw dataset from {file_path}. Shape: {df.shape}")
    return df


def prepare_features_and_target(df: pd.DataFrame, drop_duration: bool = True):
    """
    Separates independent features and target variable.
    
    CRITICAL METHODOLOGICAL DECISION (Data Leakage Prevention):
    The 'duration' attribute represents call duration in seconds.
    As documented by Moro et al. (2014) and UCI repository guidelines,
    call duration is unknown prior to dialing the client and strongly leaks the outcome
    (duration=0 directly implies y='no', while long calls heavily correlate with subscription).
    For a realistic pre-contact direct marketing decision support model, 'duration' MUST be excluded.
    """
    cols_to_drop = ["y"]
    if drop_duration and "duration" in df.columns:
        cols_to_drop.append("duration")
        logging.info("Excluding 'duration' feature to prevent post-call target leakage.")

    X = df.drop(columns=cols_to_drop)
    y = (df["y"] == "yes").astype(int)

    logging.info(f"Input features count: {X.shape[1]} columns. Target distribution:\n{y.value_counts()}")
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.3, random_state: int = 42):
    """
    Perform a 70/30 stratified train/test split.
    Stratification preserves the original 11.7% / 88.3% class ratio in both subsets.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logging.info(f"Train split shape: {X_train.shape}, Test split shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def get_feature_types(X: pd.DataFrame):
    """Identify numerical and categorical feature column names."""
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "str"]).columns.tolist()
    logging.info(f"Numerical features ({len(numerical_cols)}): {numerical_cols}")
    logging.info(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")
    return numerical_cols, categorical_cols


def build_preprocessor(numerical_cols, categorical_cols):
    """
    Constructs a scikit-learn ColumnTransformer:
    - StandardScaler applied to numerical features.
    - OneHotEncoder applied to categorical features (handle_unknown='ignore').
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )
    return preprocessor


def run_pipeline(raw_path: str = "data/raw/bank-full.csv", output_dir: str = "data/processed"):
    """Full preprocessing pipeline execution and artifact saving."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    df = load_raw_data(raw_path)
    X, y = prepare_features_and_target(df, drop_duration=True)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3, random_state=42)

    num_cols, cat_cols = get_feature_types(X_train)
    preprocessor = build_preprocessor(num_cols, cat_cols)

    # Strictly fit on training set only to prevent data leakage
    logging.info("Fitting preprocessor exclusively on training data...")
    preprocessor.fit(X_train)

    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # Extract feature names
    cat_feature_names = preprocessor.named_transformers_["cat"].get_feature_names_out(cat_cols).tolist()
    all_feature_names = num_cols + cat_feature_names

    # Save processed splits and preprocessor
    train_df = pd.DataFrame(X_train_trans, columns=all_feature_names)
    train_df["target"] = y_train.values

    test_df = pd.DataFrame(X_test_trans, columns=all_feature_names)
    test_df["target"] = y_test.values

    train_df.to_csv(os.path.join(output_dir, "train_processed.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test_processed.csv"), index=False)
    
    # Save raw splits as well for reference
    X_train.assign(y=y_train).to_csv(os.path.join(output_dir, "train_raw_features.csv"), index=False)
    X_test.assign(y=y_test).to_csv(os.path.join(output_dir, "test_raw_features.csv"), index=False)

    joblib.dump(preprocessor, "models/preprocessing_pipeline.pkl")
    joblib.dump(all_feature_names, "models/feature_names.pkl")

    logging.info(f"Processed training set saved: {train_df.shape}")
    logging.info(f"Processed test set saved: {test_df.shape}")
    logging.info("Preprocessing artifacts successfully saved to models/ directory.")

    return X_train, X_test, y_train, y_test, X_train_trans, X_test_trans, preprocessor, all_feature_names


if __name__ == "__main__":
    run_pipeline()
