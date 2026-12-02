"""
Model Training and Hyperparameter Tuning Module

This module implements:
1. Baseline Model: DummyClassifier (most frequent class)
2. Six Machine Learning Classification Algorithms:
   - Logistic Regression
   - Decision Tree Classifier
   - Random Forest Classifier
   - K-Nearest Neighbors (KNN)
   - Support Vector Machine (Linear SVM with CalibratedClassifierCV)
   - XGBoost Classifier
3. Hyperparameter tuning via GridSearchCV (3-fold Stratified CV on training set).
4. Model serialization to models/ directory.
"""

import os
import logging
import joblib
import pandas as pd
import numpy as np
import time

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def load_processed_data(data_dir: str = "data/processed"):
    """Load preprocessed training and testing arrays."""
    train_path = os.path.join(data_dir, "train_processed.csv")
    test_path = os.path.join(data_dir, "test_processed.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Processed datasets not found. Run data_preprocessing.py first.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=["target"]).values
    y_train = train_df["target"].values
    X_test = test_df.drop(columns=["target"]).values
    y_test = test_df["target"].values

    feature_names = [c for c in train_df.columns if c != "target"]

    logging.info(f"Loaded train data: {X_train.shape}, test data: {X_test.shape}")
    return X_train, y_train, X_test, y_test, feature_names


def get_models_and_param_grids(pos_weight: float = 1.0):
    """
    Define the baseline and 6 machine learning models along with their hyperparameter grids.
    
    Model Selection Rationale:
    1. DummyClassifier: Predicts most frequent class (0 / 'no'), establishing the minimal baseline.
    2. Logistic Regression: Standard linear probabilistic baseline; interpretable coefficients.
    3. Decision Tree: Intuitive non-linear tree rules; fast and interpretable.
    4. Random Forest: Bagging ensemble; reduces tree variance and overfitting.
    5. K-Nearest Neighbors: Instance-based non-parametric classifier.
    6. Support Vector Machine: Max-margin classifier with calibrated probability output.
    7. XGBoost: State-of-the-art gradient boosted trees optimized for tabular data.
    """
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    model_configs = {
        "Baseline (Dummy)": {
            "estimator": DummyClassifier(strategy="most_frequent"),
            "params": {},
            "cv": None,
        },
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            "params": {"C": [0.01, 0.1, 1.0, 10.0]},
            "cv": cv,
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(class_weight="balanced", random_state=42),
            "params": {"max_depth": [5, 8, 12], "min_samples_leaf": [20, 50, 100]},
            "cv": cv,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
            "params": {"n_estimators": [100, 150], "max_depth": [8, 12], "min_samples_leaf": [20, 50]},
            "cv": cv,
        },
        "K-Nearest Neighbors": {
            "estimator": KNeighborsClassifier(n_jobs=-1),
            "params": {"n_neighbors": [5, 9, 15], "weights": ["uniform", "distance"]},
            "cv": cv,
        },
        "Support Vector Machine": {
            "estimator": CalibratedClassifierCV(
                LinearSVC(class_weight="balanced", random_state=42, max_iter=2000, dual=False)
            ),
            "params": {"estimator__C": [0.01, 0.1, 1.0]},
            "cv": cv,
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
            "params": {"n_estimators": [100, 150], "max_depth": [4, 6], "learning_rate": [0.05, 0.1]},
            "cv": cv,
        },
    }
    return model_configs


def train_and_tune_models(X_train, y_train, output_dir: str = "models"):
    """
    Trains and tunes all models on training set using cross-validation.
    Saves trained models to disk.
    """
    os.makedirs(output_dir, exist_ok=True)
    pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    logging.info(f"Positive class weight ratio: {pos_weight:.2f}")

    configs = get_models_and_param_grids(pos_weight=pos_weight)
    trained_models = {}
    tuning_summary = []

    for name, cfg in configs.items():
        logging.info(f"Training and tuning {name}...")
        t0 = time.time()
        estimator = cfg["estimator"]
        params = cfg["params"]
        cv = cfg["cv"]

        if params and cv is not None:
            grid = GridSearchCV(
                estimator,
                param_grid=params,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
                refit=True,
            )
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_
            best_params = grid.best_params_
            best_cv_score = grid.best_score_
        else:
            estimator.fit(X_train, y_train)
            best_model = estimator
            best_params = "None (Default / Baseline)"
            best_cv_score = 0.5 if "Dummy" in name else np.nan

        elapsed = time.time() - t0
        logging.info(f"Finished {name} in {elapsed:.2f}s | Best Params: {best_params} | Best CV ROC-AUC: {best_cv_score}")

        trained_models[name] = best_model
        tuning_summary.append({
            "Model": name,
            "Best Parameters": str(best_params),
            "CV ROC-AUC": best_cv_score,
            "Training Time (s)": round(elapsed, 2),
        })

        # Save individual model
        clean_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(best_model, os.path.join(output_dir, f"{clean_name}.pkl"))

    # Save summary dataframe
    summary_df = pd.DataFrame(tuning_summary)
    summary_df.to_csv(os.path.join(output_dir, "tuning_summary.csv"), index=False)
    logging.info("All models trained and saved successfully.")

    return trained_models, summary_df


if __name__ == "__main__":
    X_train, y_train, X_test, y_test, feature_names = load_processed_data()
    train_and_tune_models(X_train, y_train)
