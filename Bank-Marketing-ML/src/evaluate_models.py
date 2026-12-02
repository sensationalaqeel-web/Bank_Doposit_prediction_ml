"""
Model Evaluation and Visualization Module

This module calculates:
- Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, ROC-AUC, PR-AUC.
- Confusion Matrices for all models.
- Generates publication-ready figures in results/figures/.
- Exports model_comparison.csv.
- Saves the best-performing model to models/best_model.pkl.
"""

import os
import logging
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Set visualization aesthetics
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10


def calculate_specificity(y_true, y_pred):
    """Calculates Specificity (True Negative Rate = TN / (TN + FP))."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def evaluate_single_model(name, model, X_test, y_test):
    """Evaluates a single model on the test dataset across all required metrics."""
    y_pred = model.predict(X_test)

    # Probabilities for positive class
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        # Convert decision function to [0, 1] range via sigmoid if needed
        scores = model.decision_function(X_test)
        y_proba = 1 / (1 + np.exp(-scores))
    else:
        y_proba = y_pred.astype(float)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    spec = calculate_specificity(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc_auc = 0.5

    try:
        pr_auc = average_precision_score(y_test, y_proba)
    except Exception:
        pr_auc = np.mean(y_test)

    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "F1-Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Confusion_Matrix": cm,
        "y_proba": y_proba,
        "y_pred": y_pred,
    }
    return metrics


def plot_model_comparison_bar(comparison_df: pd.DataFrame, output_path: str = "results/figures/model_comparison_bar.png"):
    """Creates a multi-metric bar chart comparing all models."""
    metrics_to_plot = ["Accuracy", "Recall", "F1-Score", "ROC-AUC"]
    plot_df = comparison_df.set_index("Model")[metrics_to_plot]

    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df.plot(kind="bar", ax=ax, colormap="viridis", width=0.8, edgecolor="black", linewidth=0.5)
    ax.set_title("Machine Learning Models Performance Comparison", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(title="Metric", frameon=True, facecolor="white", loc="lower right")
    plt.xticks(rotation=25, ha="right", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logging.info(f"Saved model comparison chart: {output_path}")


def plot_roc_curves(eval_results: list, y_test, output_path: str = "results/figures/roc_curves.png"):
    """Plots ROC curves for all models on the same figure."""
    plt.figure(figsize=(10, 7))
    for res in eval_results:
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        plt.plot(fpr, tpr, label=f"{res['Model']} (AUC = {res['ROC-AUC']:.3f})", linewidth=2)

    plt.plot([0, 1], [0, 1], "k--", label="Random Chance (AUC = 0.500)", linewidth=1.5)
    plt.title("Receiver Operating Characteristic (ROC) Curves", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=12)
    plt.legend(loc="lower right", fontsize=10, frameon=True, facecolor="white")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logging.info(f"Saved ROC curves: {output_path}")


def plot_pr_curves(eval_results: list, y_test, output_path: str = "results/figures/pr_curves.png"):
    """Plots Precision-Recall curves for all models."""
    plt.figure(figsize=(10, 7))
    baseline_ap = np.mean(y_test)
    for res in eval_results:
        prec, rec, _ = precision_recall_curve(y_test, res["y_proba"])
        plt.plot(rec, prec, label=f"{res['Model']} (PR-AUC = {res['PR-AUC']:.3f})", linewidth=2)

    plt.axhline(baseline_ap, color="k", linestyle="--", label=f"No Skill (Prevalence = {baseline_ap:.3f})", linewidth=1.5)
    plt.title("Precision-Recall (PR) Curves (Imbalanced Target)", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.legend(loc="upper right", fontsize=10, frameon=True, facecolor="white")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logging.info(f"Saved Precision-Recall curves: {output_path}")


def plot_confusion_matrices(eval_results: list, output_path: str = "results/figures/confusion_matrices.png"):
    """Plots a grid of confusion matrices for each evaluated model."""
    n_models = len(eval_results)
    cols = 3
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()

    for idx, res in enumerate(eval_results):
        cm = res["Confusion_Matrix"]
        ax = axes[idx]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], annot_kws={"size": 12})
        ax.set_title(f"{res['Model']}\nF1: {res['F1-Score']:.3f} | Rec: {res['Recall']:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

    # Hide any unused axes
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle("Confusion Matrices on Test Set (N = 13,564)", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved confusion matrices: {output_path}")


def plot_feature_importance(model, feature_names: list, model_name: str, output_path: str = "results/figures/feature_importance.png"):
    """Extracts and plots top 15 most important features."""
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])

    if importances is None:
        logging.warning(f"Model {model_name} does not have feature_importances_ or coef_ attribute.")
        return

    feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    feat_df = feat_df.sort_values(by="Importance", ascending=False).head(15)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=feat_df, x="Importance", y="Feature", palette="Blues_r", edgecolor="black")
    plt.title(f"Top 15 Feature Importances ({model_name})", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Importance Score", fontsize=12)
    plt.ylabel("Predictor Variable", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logging.info(f"Saved feature importance chart: {output_path}")


def run_evaluation(models_dict: dict, X_test, y_test, feature_names: list, results_dir: str = "results"):
    """Executes full evaluation pipeline."""
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "figures"), exist_ok=True)

    eval_results = []
    for name, model in models_dict.items():
        logging.info(f"Evaluating {name} on untouched test set...")
        res = evaluate_single_model(name, model, X_test, y_test)
        eval_results.append(res)

    # Build comparison dataframe
    table_rows = []
    for res in eval_results:
        table_rows.append({
            "Model": res["Model"],
            "Accuracy": round(res["Accuracy"], 4),
            "Precision": round(res["Precision"], 4),
            "Recall": round(res["Recall"], 4),
            "Specificity": round(res["Specificity"], 4),
            "F1-Score": round(res["F1-Score"], 4),
            "ROC-AUC": round(res["ROC-AUC"], 4),
            "PR-AUC": round(res["PR-AUC"], 4),
        })

    comparison_df = pd.DataFrame(table_rows)
    comparison_csv_path = os.path.join(results_dir, "model_comparison.csv")
    comparison_df.to_csv(comparison_csv_path, index=False)
    logging.info(f"Model comparison table saved to {comparison_csv_path}:\n{comparison_df}")

    # Generate Figures
    plot_model_comparison_bar(comparison_df)
    plot_roc_curves(eval_results, y_test)
    plot_pr_curves(eval_results, y_test)
    plot_confusion_matrices(eval_results)

    # Identify Best Model by ROC-AUC and F1-Score
    # We rank models prioritizing ROC-AUC as primary ranking metric for imbalanced classification
    best_res = sorted(eval_results, key=lambda x: (x["ROC-AUC"], x["F1-Score"]), reverse=True)[0]
    best_model_name = best_res["Model"]
    best_model = models_dict[best_model_name]
    logging.info(f"Best model selected: {best_model_name} (ROC-AUC: {best_res['ROC-AUC']:.4f}, F1: {best_res['F1-Score']:.4f})")

    # Save Best Model
    joblib.dump(best_model, "models/best_model.pkl")
    with open("models/best_model_name.txt", "w") as f:
        f.write(best_model_name)

    # Feature Importance for Best Model (or Random Forest / XGBoost if Best is SVM)
    feat_model = best_model
    feat_name = best_model_name
    if not hasattr(feat_model, "feature_importances_") and "XGBoost" in models_dict:
        feat_model = models_dict["XGBoost"]
        feat_name = "XGBoost"
    elif not hasattr(feat_model, "feature_importances_") and "Random Forest" in models_dict:
        feat_model = models_dict["Random Forest"]
        feat_name = "Random Forest"

    plot_feature_importance(feat_model, feature_names, feat_name)

    return comparison_df, eval_results, best_model_name


if __name__ == "__main__":
    from train_models import load_processed_data
    from glob import glob

    X_train, y_train, X_test, y_test, feature_names = load_processed_data()

    # Load all saved models
    model_files = {
        "Baseline (Dummy)": "models/baseline_dummy.pkl",
        "Logistic Regression": "models/logistic_regression.pkl",
        "Decision Tree": "models/decision_tree.pkl",
        "Random Forest": "models/random_forest.pkl",
        "K-Nearest Neighbors": "models/k-nearest_neighbors.pkl",
        "Support Vector Machine": "models/support_vector_machine.pkl",
        "XGBoost": "models/xgboost.pkl",
    }

    loaded_models = {}
    for name, path in model_files.items():
        if os.path.exists(path):
            loaded_models[name] = joblib.load(path)

    run_evaluation(loaded_models, X_test, y_test, feature_names)
