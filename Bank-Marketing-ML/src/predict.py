"""
Inference and Prediction Module for Bank Marketing Subscription Prediction

This script:
1. Loads the fitted preprocessing pipeline (StandardScaler + OneHotEncoder).
2. Loads the serialized best-performing machine learning model.
3. Accepts raw customer data (dict, json, or DataFrame) with the 15 pre-contact features.
4. Outputs the predicted subscription decision ('yes' / 'no') and the subscription probability.
"""

import os
import joblib
import pandas as pd
import numpy as np


class BankSubscriptionPredictor:
    def __init__(self, model_path: str = "models/best_model.pkl",
                 pipeline_path: str = "models/preprocessing_pipeline.pkl"):
        """Initialize the predictor by loading the trained pipeline and model."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}. Train models first.")
        if not os.path.exists(pipeline_path):
            raise FileNotFoundError(f"Pipeline file not found at {pipeline_path}. Run preprocessing first.")

        self.model = joblib.load(model_path)
        self.pipeline = joblib.load(pipeline_path)
        
        # Load best model name if available
        name_path = "models/best_model_name.txt"
        if os.path.exists(name_path):
            with open(name_path, "r") as f:
                self.model_name = f.read().strip()
        else:
            self.model_name = type(self.model).__name__

    def predict_customer(self, customer_data: dict) -> dict:
        """
        Accepts a dictionary of customer features and returns subscription prediction.
        
        Parameters:
            customer_data (dict): Dictionary with customer attributes (excluding 'duration').
            
        Returns:
            dict: {
                'prediction': 'yes' | 'no',
                'probability_yes': float,
                'probability_no': float,
                'subscription_likelihood': str,
                'model_used': str
            }
        """
        df = pd.DataFrame([customer_data])
        
        # Guard against duration leakage
        if "duration" in df.columns:
            df = df.drop(columns=["duration"])
            
        # Transform features using training pipeline
        X_trans = self.pipeline.transform(df)

        # Predict class and probabilities
        pred_int = int(self.model.predict(X_trans)[0])
        pred_label = "yes" if pred_int == 1 else "no"

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X_trans)[0]
            prob_yes = float(proba[1])
            prob_no = float(proba[0])
        else:
            prob_yes = float(pred_int)
            prob_no = float(1 - pred_int)

        if prob_yes >= 0.70:
            likelihood = "High"
        elif prob_yes >= 0.40:
            likelihood = "Moderate"
        else:
            likelihood = "Low"

        return {
            "prediction": pred_label,
            "probability_yes": round(prob_yes, 4),
            "probability_no": round(prob_no, 4),
            "subscription_percentage": f"{prob_yes * 100:.2f}%",
            "subscription_likelihood": likelihood,
            "model_used": self.model_name,
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict subscription for a batch of customers."""
        df_clean = df.copy()
        if "duration" in df_clean.columns:
            df_clean = df_clean.drop(columns=["duration"])
        if "y" in df_clean.columns:
            df_clean = df_clean.drop(columns=["y"])

        X_trans = self.pipeline.transform(df_clean)
        preds = self.model.predict(X_trans)
        
        out_df = df.copy()
        out_df["predicted_subscription"] = ["yes" if p == 1 else "no" for p in preds]

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_trans)[:, 1]
            out_df["subscription_probability"] = np.round(probs, 4)

        return out_df


def main():
    """Demonstration of single and batch customer predictions."""
    print("=" * 70)
    print(" BANK MARKETING SUBSCRIPTION PREDICTOR - INFERENCE DEMO")
    print("=" * 70)

    try:
        predictor = BankSubscriptionPredictor()
    except FileNotFoundError as e:
        print(f"Error initializing predictor: {e}")
        return

    print(f"Active Model: {predictor.model_name}")
    print("-" * 70)

    # Sample Customer 1: High potential client (previous success, retired/student, good balance)
    customer_1 = {
        "age": 68,
        "job": "retired",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 4500,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "oct",
        "campaign": 1,
        "pdays": 180,
        "previous": 2,
        "poutcome": "success"
    }

    # Sample Customer 2: Typical lower-likelihood client (housing + personal loan, unknown prior campaign)
    customer_2 = {
        "age": 34,
        "job": "blue-collar",
        "marital": "married",
        "education": "secondary",
        "default": "no",
        "balance": 120,
        "housing": "yes",
        "loan": "yes",
        "contact": "unknown",
        "day": 20,
        "month": "may",
        "campaign": 4,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown"
    }

    print("\n[Predicting Customer 1 - Retired, Prior Campaign Success]:")
    res1 = predictor.predict_customer(customer_1)
    for k, v in res1.items():
        print(f"  {k}: {v}")

    print("\n[Predicting Customer 2 - Blue-collar, High Loan Commitments]:")
    res2 = predictor.predict_customer(customer_2)
    for k, v in res2.items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 70)
    print("Inference completed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()
