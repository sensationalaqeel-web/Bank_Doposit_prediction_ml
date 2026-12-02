"""
Streamlit Web Application: Bank Marketing Subscription Prediction
Interactive ML Dashboard for Pre-Contact Customer Propensity Scoring
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

# Configure page settings
st.set_page_config(
    page_title="Bank Marketing Subscription Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Determine project base directory
BASE_DIR = Path(__file__).resolve().parent
if not (BASE_DIR / "src").exists() and (BASE_DIR / "Bank-Marketing-ML").exists():
    BASE_DIR = BASE_DIR / "Bank-Marketing-ML"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Import existing prediction module
from src.predict import BankSubscriptionPredictor

# Paths to serialized artifacts
MODEL_PATH = str(BASE_DIR / "models" / "best_model.pkl")
PIPELINE_PATH = str(BASE_DIR / "models" / "preprocessing_pipeline.pkl")
COMPARISON_CSV = str(BASE_DIR / "results" / "model_comparison.csv")
FIGURES_DIR = BASE_DIR / "results" / "figures"


@st.cache_resource
def load_predictor():
    """Load the trained model and preprocessing pipeline once without retraining."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PIPELINE_PATH):
        st.error(f"Model or pipeline artifact missing at {MODEL_PATH}. Ensure models are trained.")
        st.stop()
    return BankSubscriptionPredictor(model_path=MODEL_PATH, pipeline_path=PIPELINE_PATH)


@st.cache_data
def load_model_comparison():
    """Load existing model comparison evaluation metrics."""
    if os.path.exists(COMPARISON_CSV):
        return pd.read_csv(COMPARISON_CSV)
    return None


# Custom styling for a clean banking theme
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1A365D;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4A5568;
        margin-bottom: 1.5rem;
    }
    .card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-badge {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .badge-success {
        background-color: #DEF7EC;
        color: #03543F;
        border: 1px solid #84E1BC;
    }
    .badge-danger {
        background-color: #FDE8E8;
        color: #9B1C1C;
        border: 1px solid #F8B4B4;
    }
    .badge-info {
        background-color: #E1EFFE;
        color: #1E429F;
        border: 1px solid #A4CAFE;
    }
    .stButton>button {
        background-color: #1A365D;
        color: white;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.5rem 1.5rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #2A4365;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# Initialize predictor
try:
    predictor = load_predictor()
except Exception as e:
    st.error(f"Error initializing predictor: {e}")
    st.stop()


# Sidebar Navigation
st.sidebar.markdown("## 🏦 Retail Banking ML")
st.sidebar.markdown(f"**Active Model:** `{predictor.model_name}`")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🎯 Customer Prediction", "📊 Model Comparison"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Project Details:**
- **Dataset:** UCI Bank Marketing
- **Scope:** 45,211 Records
- **Split:** 70% Train / 30% Test (Stratified)
- **Features:** 15 Pre-Contact Features
- **Leakage Safeguard:** `duration` Excluded
""")


# ==============================================================================
# 1. HOME PAGE
# ==============================================================================
if menu == "🏠 Home":
    st.markdown('<div class="main-title">Bank Marketing Subscription Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Pre-Contact Customer Propensity Scoring & Campaign Optimization Dashboard</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Client Records", "45,211", "Official UCI Benchmark")
    with col2:
        st.metric("Pre-Contact Features", "15", "Call duration excluded")
    with col3:
        st.metric("Target Imbalance", "11.7% Subscribers", "88.3% Non-subscribers")
    with col4:
        st.metric("Top Model (XGBoost)", "0.8006 ROC-AUC", "0.4591 PR-AUC")

    st.markdown("---")

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### 📌 Real-World Problem & Motivation")
        st.markdown("""
        Retail commercial banks rely heavily on **fixed term deposits** to stabilize liquidity reserves, meet regulatory capital standards, and fund commercial lending operations. 

        Direct phone marketing remains a vital customer acquisition channel. However, traditional unsegmented outbound campaigns face severe operational bottlenecks:
        - **Low Conversion Rates:** Historical conversion rates hover between only **10% and 12%**, meaning nearly 9 out of 10 calls fail to convert.
        - **High Labor & Overhead Costs:** Dialing uninterested leads consumes thousands of valuable call-center agent hours.
        - **Customer Calling Fatigue:** Unprompted calls irritate existing banking customers and damage institutional brand loyalty.

        ### 🎯 The Machine Learning Solution
        This web application leverages our pre-trained machine learning model (**XGBoost**) to score banking prospects **prior to initiating contact**. By evaluating demographic attributes, existing credit commitments, and historical interaction patterns, the system accurately predicts:
        1. Whether a client is **Likely to Subscribe (`yes`)** or **Unlikely to Subscribe (`no`)**.
        2. The calibrated **Subscription Probability percentage**.
        """)

        st.info("""
        **🛡️ Data Leakage Prevention Notice:**  
        In standard telemarketing datasets, the `duration` (call length in seconds) feature heavily correlates with subscription. However, call duration is **strictly unknown before the agent dials the client**. In accordance with rigorous machine learning methodology, our models deliberately exclude `duration`, ensuring a realistic pre-contact decision support system.
        """)

    with col_right:
        st.markdown("### 🔍 Dataset Summary")
        st.markdown("""
        - **Data Provenance:** UCI Machine Learning Repository (Moro et al., 2011/2014)
        - **Target Attribute:** `y` (Term deposit subscription: `yes` / `no`)
        - **Feature Categories:**
          - **Demographic:** `age`, `job`, `marital`, `education`
          - **Financial:** `default`, `balance`, `housing`, `loan`
          - **Campaign Interaction:** `contact`, `day`, `month`, `campaign`, `pdays`, `previous`, `poutcome`
        """)

        target_fig = FIGURES_DIR / "target_distribution.png"
        if target_fig.exists():
            st.image(str(target_fig), caption="Target Variable Class Imbalance (88.3% No vs 11.7% Yes)", use_container_width=True)


# ==============================================================================
# 2. CUSTOMER PREDICTION PAGE
# ==============================================================================
elif menu == "🎯 Customer Prediction":
    st.markdown('<div class="main-title">Pre-Contact Customer Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Enter customer demographic, financial, and campaign features to evaluate subscription likelihood.</div>', unsafe_allow_html=True)

    # Preset Profile Buttons for Instant Viva / Testing Demonstration
    st.markdown("##### ⚡ Quick-Fill Sample Profiles (1-Click Test)")
    preset_cols = st.columns([1, 1, 1, 2])
    
    # Session state for form presets
    if "form_data" not in st.session_state:
        st.session_state.form_data = {
            "age": 42, "job": "management", "marital": "married", "education": "tertiary",
            "default": "no", "balance": 2500, "housing": "no", "loan": "no",
            "contact": "cellular", "day": 15, "month": "oct", "campaign": 1,
            "pdays": 180, "previous": 2, "poutcome": "success"
        }

    with preset_cols[0]:
        if st.button("🟢 High Propensity Profile"):
            st.session_state.form_data = {
                "age": 68, "job": "retired", "marital": "married", "education": "tertiary",
                "default": "no", "balance": 5400, "housing": "no", "loan": "no",
                "contact": "cellular", "day": 15, "month": "oct", "campaign": 1,
                "pdays": 180, "previous": 2, "poutcome": "success"
            }
            st.rerun()

    with preset_cols[1]:
        if st.button("🔴 Low Propensity Profile"):
            st.session_state.form_data = {
                "age": 32, "job": "blue-collar", "marital": "married", "education": "secondary",
                "default": "no", "balance": 150, "housing": "yes", "loan": "yes",
                "contact": "unknown", "day": 20, "month": "may", "campaign": 4,
                "pdays": -1, "previous": 0, "poutcome": "unknown"
            }
            st.rerun()

    with preset_cols[2]:
        if st.button("🔄 Reset Defaults"):
            st.session_state.form_data = {
                "age": 38, "job": "technician", "marital": "single", "education": "secondary",
                "default": "no", "balance": 1200, "housing": "yes", "loan": "no",
                "contact": "cellular", "day": 15, "month": "jun", "campaign": 2,
                "pdays": -1, "previous": 0, "poutcome": "unknown"
            }
            st.rerun()

    fd = st.session_state.form_data

    st.markdown("---")

    # Form with 3 organized columns
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        # ---------------- Column 1: Demographic ----------------
        with col1:
            st.markdown("#### 1. Demographic Profile")
            age = st.number_input("Age (Years)", min_value=18, max_value=100, value=int(fd["age"]), step=1,
                                  help="Customer age in years (18-100).")
            
            jobs = ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired',
                    'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown']
            job_idx = jobs.index(fd["job"]) if fd["job"] in jobs else 0
            job = st.selectbox("Occupation (Job)", jobs, index=job_idx)

            maritals = ['married', 'single', 'divorced']
            marital_idx = maritals.index(fd["marital"]) if fd["marital"] in maritals else 0
            marital = st.selectbox("Marital Status", maritals, index=marital_idx,
                                   help="'divorced' includes widowed.")

            educations = ['primary', 'secondary', 'tertiary', 'unknown']
            edu_idx = educations.index(fd["education"]) if fd["education"] in educations else 1
            education = st.selectbox("Education Level", educations, index=edu_idx)

        # ---------------- Column 2: Financial ----------------
        with col2:
            st.markdown("#### 2. Financial & Credit")
            defaults = ['no', 'yes']
            def_idx = defaults.index(fd["default"]) if fd["default"] in defaults else 0
            default = st.selectbox("Credit in Default?", defaults, index=def_idx,
                                   help="Has credit in default?")

            balance = st.number_input("Average Yearly Balance (€)", min_value=-15000, max_value=150000,
                                      value=int(fd["balance"]), step=100,
                                      help="Average yearly bank balance in euros.")

            housings = ['no', 'yes']
            house_idx = housings.index(fd["housing"]) if fd["housing"] in housings else 0
            housing = st.selectbox("Housing Loan?", housings, index=house_idx,
                                   help="Has active housing/mortgage loan?")

            loans = ['no', 'yes']
            loan_idx = loans.index(fd["loan"]) if fd["loan"] in loans else 0
            loan = st.selectbox("Personal Loan?", loans, index=loan_idx,
                                help="Has active personal consumer credit?")

        # ---------------- Column 3: Campaign History ----------------
        with col3:
            st.markdown("#### 3. Campaign & Contact")
            contacts = ['cellular', 'telephone', 'unknown']
            cont_idx = contacts.index(fd["contact"]) if fd["contact"] in contacts else 0
            contact = st.selectbox("Contact Communication Type", contacts, index=cont_idx)

            months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
            mo_idx = months.index(fd["month"]) if fd["month"] in months else 4
            month = st.selectbox("Last Contact Month", months, index=mo_idx)

            day = st.number_input("Last Contact Day of Month", min_value=1, max_value=31,
                                  value=int(fd["day"]), step=1)

            campaign = st.number_input("Contacts in Current Campaign", min_value=1, max_value=60,
                                       value=int(fd["campaign"]), step=1,
                                       help="Number of contacts performed during current campaign.")

            pdays = st.number_input("Days Since Prior Campaign (pdays)", min_value=-1, max_value=999,
                                    value=int(fd["pdays"]), step=1,
                                    help="-1 indicates customer was never contacted previously.")

            previous = st.number_input("Contacts Before this Campaign", min_value=0, max_value=100,
                                       value=int(fd["previous"]), step=1)

            poutcomes = ['unknown', 'failure', 'other', 'success']
            pout_idx = poutcomes.index(fd["poutcome"]) if fd["poutcome"] in poutcomes else 0
            poutcome = st.selectbox("Previous Campaign Outcome", poutcomes, index=pout_idx,
                                    help="Outcome of previous marketing campaign.")

        st.caption("🔒 **Methodological Leakage Check:** Call duration (`duration`) is excluded by design.")
        submit_btn = st.form_submit_button("🔍 Predict Subscription")

    # Processing prediction
    if submit_btn:
        customer_payload = {
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": day,
            "month": month,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome,
        }

        try:
            with st.spinner("Executing model inference using saved pipeline..."):
                result = predictor.predict_customer(customer_payload)

            is_subscribed = result["prediction"] == "yes"
            prob_yes = result["probability_yes"]
            pct_str = result["subscription_percentage"]
            likelihood = result["subscription_likelihood"]
            model_name = result["model_used"]

            st.markdown("### 📋 Prediction Result")
            res_col1, res_col2 = st.columns([3, 2])

            with res_col1:
                if is_subscribed:
                    st.success(f"### 🎉 Likely to Subscribe (Yes)")
                    st.markdown(f"""
                    - **Subscription Propensity:** `{pct_str}`
                    - **Likelihood Tier:** **{likelihood}**
                    - **Active Classifier:** `{model_name}`
                    - **Operational Recommendation:** **Target for Outbound Call**. High expected conversion return on telemarketing investment.
                    """)
                else:
                    st.error(f"### ❌ Unlikely to Subscribe (No)")
                    st.markdown(f"""
                    - **Subscription Propensity:** `{pct_str}`
                    - **Likelihood Tier:** **{likelihood}**
                    - **Active Classifier:** `{model_name}`
                    - **Operational Recommendation:** **Do Not Call / Deprioritize**. High probability of rejection; reserve agent hours for high-yield prospects.
                    """)

            with res_col2:
                st.markdown("#### Propensity Distribution")
                st.progress(prob_yes)
                st.caption(f"Estimated Probability: **{pct_str}** Subscribe vs **{100 - prob_yes*100:.2f}%** Do Not Subscribe")

        except Exception as err:
            st.error(f"Prediction Error: {err}")


# ==============================================================================
# 3. MODEL COMPARISON PAGE
# ==============================================================================
elif menu == "📊 Model Comparison":
    st.markdown('<div class="main-title">Machine Learning Model Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Empirical evaluation of 6 classifiers against the Dummy baseline on untouched test data (N = 13,564).</div>', unsafe_allow_html=True)

    df_comp = load_model_comparison()

    if df_comp is not None:
        st.markdown("### 🏆 Comprehensive Evaluation Metrics Table")
        
        # Display formatted comparison dataframe
        display_df = df_comp.copy()
        
        # Format numeric columns as percentages or decimals
        for col in ["Accuracy", "Precision", "Recall", "Specificity"]:
            if col in display_df.columns:
                display_df[col] = display_df[col].apply(lambda x: f"{x * 100:.2f}%")
        for col in ["F1-Score", "ROC-AUC", "PR-AUC"]:
            if col in display_df.columns:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")

        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.info("""
        **★ Best-Performing Algorithm: XGBoost Classifier**  
        - **ROC-AUC: 0.8006** (Highest discrimination across all classification thresholds)
        - **PR-AUC: 0.4591** (Nearly 4x superior to the 11.7% random baseline on imbalanced data)
        - **F1-Score: 0.4474** | **Recall: 63.89%** (Captures nearly two-thirds of all genuine depositors while preserving 83.87% specificity)
        """)

        st.markdown("### 💡 Why Raw Accuracy Is Deceptive")
        st.warning("""
        Notice that the **Baseline (Dummy Classifier)** achieves **88.30% raw accuracy** simply by predicting 'no' for all instances.
        However, its Recall is **0.00%** and F1-score is **0.0000**, meaning it detects **zero** depositors! In imbalanced financial domains, 
        evaluating models via **Recall, F1-Score, ROC-AUC, and PR-AUC** is essential for genuine operational validity.
        """)

        st.markdown("---")
        st.markdown("### 📈 Visual Performance Comparison")
        
        tab1, tab2, tab3 = st.tabs(["📊 Multi-Metric Comparison", "📈 ROC & PR Curves", "🔑 Feature Importance"])

        with tab1:
            comp_bar = FIGURES_DIR / "model_comparison_bar.png"
            if comp_bar.exists():
                st.image(str(comp_bar), caption="Multi-Metric Performance Comparison Across All Models", use_container_width=True)

        with tab2:
            c1, c2 = st.columns(2)
            roc_fig = FIGURES_DIR / "roc_curves.png"
            pr_fig = FIGURES_DIR / "pr_curves.png"
            with c1:
                if roc_fig.exists():
                    st.image(str(roc_fig), caption="Receiver Operating Characteristic (ROC) Curves", use_container_width=True)
            with c2:
                if pr_fig.exists():
                    st.image(str(pr_fig), caption="Precision-Recall (PR) Curves (Imbalanced Prevalence = 11.7%)", use_container_width=True)

        with tab3:
            c_feat1, c_feat2 = st.columns([3, 2])
            feat_fig = FIGURES_DIR / "feature_importance.png"
            with c_feat1:
                if feat_fig.exists():
                    st.image(str(feat_fig), caption="Top 15 Feature Importances (XGBoost Model)", use_container_width=True)
            with c_feat2:
                st.markdown("#### Primary Predictor Insights")
                st.markdown("""
                1. **`poutcome_success`:** By far the single strongest driver. Past campaign conversion elevates subscription likelihood to **64.7%**.
                2. **Campaign Seasonality (`month_oct`, `month_mar`):** Early autumn and spring contacts coincide with fiscal and tax planning cycles.
                3. **Housing Loan (`housing_no`):** Clients without mortgage commitments possess higher liquid disposable savings.
                4. **Contact Channel (`contact_cellular`):** Direct mobile calls yield higher responsiveness than unverified landlines.
                """)
    else:
        st.warning("Model comparison CSV not found in results directory.")

st.markdown("---")
st.caption("Bank Marketing Subscription Prediction • University Machine Learning Coursework Project • Powered by Streamlit & Scikit-Learn")
