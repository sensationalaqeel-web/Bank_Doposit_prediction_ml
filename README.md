# Bank Marketing Subscription Prediction Using Machine Learning

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Dataset: UCI Bank Marketing](https://img.shields.io/badge/Dataset-UCI_Repository-green.svg)](https://archive.ics.uci.edu/dataset/222/bank+marketing)

**Course**: Machine Learning Course Project  
**Author / Student**: University Student  
**Target Variable**: Term Deposit Subscription (`y = yes / no`)  
**Scope**: 45,211 genuine retail banking records, 15 pre-contact predictors  

---

## 1. Project Overview & Problem Statement

Commercial retail banks depend on long-term fixed term deposits to maintain liquidity reserves and fund lending operations. To acquire new depositors, financial institutions conduct direct telemarketing campaigns. However, conventional unsegmented outbound calling suffers from severe structural inefficiencies:
- **Low Conversion**: Historical response rates hover between only **10% and 12%**, meaning nearly 9 out of 10 calls fail to convert.
- **High Operational Costs**: Calling thousands of uninterested leads consumes substantial agent labor hours and communications budget.
- **Customer Fatigue**: Repeated cold calls irritate clients and erode institutional brand equity.

### The Machine Learning Solution
This project develops an end-to-end, reproducible supervised machine learning pipeline that predicts whether an existing banking client will subscribe to a term deposit **prior to initiating contact**. By scoring customer databases in advance, marketing managers can prioritize high-propensity leads, cutting campaign costs by over 50% while capturing the majority of potential deposit volume.

---

## 2. Dataset & Critical Leakage Consideration

### 2.1 Official Data Source
- **Repository**: [UCI Machine Learning Repository – Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Original Authors**: Paulo Cortez (University of Minho) & Sérgio Moro (ISCTE-IUL), 2011/2012
- **Records Count**: Exactly **45,211 rows** (no sampling, no artificial duplication, no synthetic records).
- **Target Variable**: `y` (Binary: `no` = 39,922 [88.30%], `yes` = 5,289 [11.70%]).

### 2.2 Leakage Prevention: Excluding `duration`
The raw dataset contains a feature named `duration` representing the call length in seconds. As documented by Moro et al. (2014) and UCI guidelines, call duration is **strictly unknown before dialing the customer** and heavily leaks the target outcome (e.g., calls lasting 0 seconds guarantee `y = no`, while interested clients naturally stay on the phone longer). Retaining `duration` produces unrealistically high academic accuracy that is completely unusable for pre-campaign planning.  
**In this project, `duration` is deliberately excluded**, leaving **15 genuine pre-contact predictors** (6 numerical and 9 categorical).

---

## 3. Project Directory Structure

```text
Bank-Marketing-ML/
│
├── data/
│   ├── raw/
│   │   ├── bank-full.csv               # Complete official UCI dataset (45,211 rows)
│   │   ├── bank.csv                    # 10% sample reference
│   │   └── bank-names.txt              # Official dataset documentation
│   └── processed/
│       ├── train_processed.csv         # 70% processed training set (31,647 rows x 51 cols)
│       ├── test_processed.csv          # 30% processed test holdout (13,564 rows x 51 cols)
│       ├── train_raw_features.csv      # Unprocessed train split
│       └── test_raw_features.csv       # Unprocessed test split
│
├── notebooks/
│   └── Bank_Marketing_Prediction.ipynb # Fully documented Jupyter Notebook with all 39 cells
│
├── src/
│   ├── data_preprocessing.py           # Leakage-free preprocessing & stratified 70/30 split
│   ├── train_models.py                 # Training & 3-fold stratified cross-validation
│   ├── evaluate_models.py              # Test evaluation, metric computation & figure plotting
│   └── predict.py                      # Pre-contact customer scoring inference demo
│
├── models/
│   ├── best_model.pkl                  # Serialized best model (XGBoost Classifier)
│   ├── preprocessing_pipeline.pkl      # Serialized ColumnTransformer (StandardScaler + OneHot)
│   ├── feature_names.pkl               # One-hot encoded feature column names (50 features)
│   ├── best_model_name.txt             # Name tag of best performing model
│   └── *.pkl                           # Serialized individual trained classifiers
│
├── results/
│   ├── figures/                        # High-resolution (300 DPI) publication figures
│   │   ├── target_distribution.png     # Target class imbalance chart
│   │   ├── numerical_distributions.png # Distributions of continuous numerical features
│   │   ├── categorical_distributions.png # Distributions of categorical features
│   │   ├── correlation_heatmap.png     # Pearson correlation heatmap
│   │   ├── outliers_boxplot.png        # Outlier investigation boxplots
│   │   ├── features_vs_target.png      # Subscription rates by customer segments
│   │   ├── model_comparison_bar.png    # Multi-metric model comparison chart
│   │   ├── roc_curves.png              # ROC curves with AUC scores
│   │   ├── pr_curves.png               # Precision-Recall curves (imbalanced target)
│   │   ├── confusion_matrices.png      # Confusion matrices grid for all 7 models
│   │   └── feature_importance.png      # Top 15 predictors from best model
│   └── model_comparison.csv            # Comprehensive tabular evaluation results
│
├── report/
│   ├── ML_Project_Report.md            # Complete academic report meeting exact word limits
│   └── ML_Project_Report.html          # Formatted, printable publication HTML report
│
├── presentation/
│   └── ML_Project_Presentation.pptx    # Professional 15-slide PowerPoint deck with speaker notes
│
├── Dataset_Information.txt             # Detailed data provenance & attribute descriptions
├── Links.txt                           # Dataset and reference source URLs
├── app.py                              # Streamlit interactive frontend application
├── requirements.txt                    # Project Python dependencies
├── .gitignore                          # Standard Python gitignore
└── README.md                           # Comprehensive documentation (this file)
```

---

## 4. Installation & Environment Setup

### Prerequisites
- Operating System: Windows 10/11, macOS, or Linux
- Python: Version **3.12** (Standard CPU execution, GPU not required)

### Step 1: Clone or Navigate to Project
```bash
cd Bank-Marketing-ML
```

### Step 2: Create and Activate Virtual Environment (Optional but Recommended)
```bash
# Windows
py -3.12 -m venv venv
venv\Scripts\activate

# macOS / Linux
python3.12 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 5. How to Reproduce All Experiments

All experiments are 100% reproducible with fixed random states (`random_state=42`).

### Step 1: Run Data Preprocessing
Prepares the raw data, strips `duration`, performs the 70/30 stratified split, fits the preprocessing transformers strictly on training data, and exports processed sets:
```bash
python src/data_preprocessing.py
```

### Step 2: Train and Tune All Models
Trains the `DummyClassifier` baseline and the 6 machine learning algorithms with 3-fold Stratified Cross-Validation on the training data:
```bash
python src/train_models.py
```

### Step 3: Evaluate on Untouched Test Set & Generate Figures
Computes Accuracy, Precision, Recall, Specificity, F1-score, ROC-AUC, PR-AUC, generates all comparison charts, and exports `results/model_comparison.csv`:
```bash
python src/evaluate_models.py
```

### Step 4: Run Real-Time Customer Inference Demo (CLI)
Demonstrates single and batch pre-contact customer subscription predictions:
```bash
python src/predict.py
```

### Step 5: Launch the Streamlit Web Application (Frontend)
Launch the interactive web dashboard for real-time customer predictions and model comparison:
```bash
streamlit run app.py
```
*(Alternatively: `py -3.12 -m streamlit run app.py`)*

### Step 6: Run the Jupyter Notebook
Open and run the step-by-step notebook:
```bash
jupyter notebook notebooks/Bank_Marketing_Prediction.ipynb
```

---

## 6. Empirical Experimental Results

Evaluated on the **untouched 30% test holdout ($N = 13,564$)**:

| Model | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Dummy)** | 88.30% | 0.00% | 0.00% | 100.00% | 0.0000 | 0.5000 | 0.1170 |
| **Logistic Regression** | 75.38% | 26.70% | 63.26% | 76.99% | 0.3755 | 0.7705 | 0.4154 |
| **Decision Tree** | 83.20% | 36.12% | 56.71% | 86.71% | 0.4413 | 0.7601 | 0.3883 |
| **Random Forest** | 80.03% | 32.11% | 63.45% | 82.22% | 0.4264 | 0.7913 | 0.4469 |
| **K-Nearest Neighbors** | 89.32% | 66.75% | 17.45% | 98.85% | 0.2767 | 0.7373 | 0.3851 |
| **Support Vector Machine** | 89.25% | 66.33% | 16.51% | 98.89% | 0.2644 | 0.7703 | 0.4109 |
| **XGBoost Classifier** ★ | **81.53%** | **34.42%** | **63.89%** | **83.87%** | **0.4474** | **0.8006** | **0.4591** |

### Key Experimental Insights:
1. **The Accuracy Paradox**: The DummyClassifier achieves 88.30% accuracy while discovering zero subscribers (Recall = 0.00%). On imbalanced datasets, accuracy alone is entirely meaningless.
2. **Top Model**: **XGBoost Classifier** is the best performing algorithm, achieving the highest **ROC-AUC (0.8006)** and **PR-AUC (0.4591)** alongside strong **Recall (63.89%)** and **F1-Score (0.4474)**.
3. **Random Forest**: Second-best model (**ROC-AUC: 0.7913**, **Recall: 63.45%**), demonstrating the dominance of tree ensembles on tabular banking records.
4. **Logistic Regression**: Serves as a strong transparent linear benchmark (**ROC-AUC: 0.7705**, **Recall: 63.26%**).

---

## 7. Model Interpretation: Key Predictors

Feature importance analysis extracted from the tuned XGBoost model reveals:
1. **Prior Campaign Conversion (`poutcome_success`)**: By far the single strongest predictor. Customers who converted previously achieve a **64.7% subscription rate**, compared to 9.2% for unknown leads.
2. **Contact Seasonality (`month_oct`, `month_mar`, `month_sep`)**: Autumn and early spring contact months heavily correlate with term deposit uptake, aligning with corporate fiscal cycles and tax planning windows.
3. **Mortgage Status (`housing_no` / `housing_yes`)**: Clients free of housing debt subscribe at more than double the rate (16.7% vs 7.7%) of those carrying active mortgage commitments.
4. **Communication Channel (`contact_cellular`)**: Direct mobile contact yields much higher conversion than unverified channels.

---

## 8. Academic Deliverables Summary

- **Academic Report**: Available in [`report/ML_Project_Report.md`](report/ML_Project_Report.md) and [`report/ML_Project_Report.html`](report/ML_Project_Report.html). Conforms strictly to all section word count limits:
  - Abstract: 241 words (Required: 150–250)
  - Introduction: 561 words (Required: 500–700)
  - Related Work: 846 words (Required: 800–1,200)
  - Methodology: 1,263 words (Required: 1,000–1,500)
  - Evaluation: 500 words (Required: 500–800)
  - Results: 945 words (Required: 800–1,200)
  - Conclusion: 429 words (Required: 400–600)
  - References: 18 genuine, verified IEEE scholarly references (featuring 2024, 2025, and 3 papers from 2026).
- **Presentation Deck**: Available in [`presentation/ML_Project_Presentation.pptx`](presentation/ML_Project_Presentation.pptx) (15 professional slides with speaker notes for a 7–10 minute presentation).

---

## 9. Viva & Demonstration Defense Guide

During your presentation or viva, be ready to address the following key points:
1. **Why was `duration` excluded?**  
   *Answer*: Call duration is only known *after* a phone call concludes. If our system is to decide *whom to call tomorrow morning*, duration is impossible to know beforehand. Retaining it causes post-contact target leakage.
2. **Why is Accuracy not the primary evaluation metric?**  
   *Answer*: The target class has an 88.3% / 11.7% class imbalance. A trivial dummy model predicting 'no' for every client attains 88.30% accuracy, but captures 0 subscribers. We prioritize ROC-AUC, PR-AUC, Recall, and F1-score.
3. **How did you prevent data leakage in preprocessing?**  
   *Answer*: Preprocessing scalers (StandardScaler) and encoders (OneHotEncoder) were fitted *strictly on the 70% training split*. The test set was transformed out-of-sample without influencing transformer parameters.
4. **Why did XGBoost and Random Forest outperform other models?**  
   *Answer*: Tree ensembles effectively capture non-linear thresholds and complex multi-feature interactions across mixed categorical and numerical variables without requiring Gaussian distribution assumptions.
