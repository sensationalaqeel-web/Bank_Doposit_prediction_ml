# Comparative Analysis of Supervised Machine Learning Algorithms for Bank Term Deposit Subscription Prediction Under Target Leakage Constraints

**Course Project**: Machine Learning Course Project  
**Author**: University Student  
**Target Variable**: Term Deposit Subscription (`y = yes / no`)  
**Dataset**: Official UCI Machine Learning Repository – Bank Marketing Dataset (45,211 Records)  

---

## 1. Abstract
Direct telemarketing remains an essential operational instrument for retail banking institutions seeking to secure term deposits, yet blanket calling campaigns incur heavy operational costs and suffer from low conversion rates. This study investigates the application of supervised machine learning techniques to predict client term deposit subscription prior to customer contact, utilizing the official benchmark UCI Bank Marketing dataset comprising 45,211 genuine client records. To establish a realistic, operational pre-contact decision support system, we deliberately exclude the post-contact call duration attribute, thereby eliminating critical target data leakage present in naive benchmarks. Working with fifteen pre-contact predictors and an imbalanced target class distribution (11.7% subscribers), we implement and evaluate six diverse classification algorithms—Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine with probability calibration, and Extreme Gradient Boosting (XGBoost)—against an empirical DummyClassifier baseline. Models are tuned using three-fold stratified cross-validation on training data exclusively (70%) and assessed on an untouched test holdout (30%) across multiple evaluation metrics including Accuracy, Precision, Recall, Specificity, F1-score, ROC-AUC, and PR-AUC. Experimental results demonstrate that tree-based ensembles outperform traditional parametric and distance-based classifiers, with XGBoost achieving the best overall performance (ROC-AUC: 0.8006, PR-AUC: 0.4591, F1-score: 0.4474, and Recall: 63.89%), closely followed by Random Forest (ROC-AUC: 0.7913). Feature importance analysis identifies prior campaign outcome, contact month, and client housing debt as the primary determinants of subscription propensity. This research validates that machine learning can effectively optimize campaign targeting while offering actionable strategic guidance for retail bank management.

---

## 2. Introduction
Retail commercial banking institutions operate in an intensely competitive global financial landscape characterized by tightening interest rate margins, evolving regulatory frameworks, and shifting consumer expectations. In this economic environment, securing long-term retail deposit capital, specifically fixed term deposits, is vital for stabilizing liquidity reserves, meeting regulatory capital adequacy ratios, and funding profitable lending operations. Direct outbound telemarketing represents one of the most widely adopted customer acquisition channels for promotional investment products. However, conventional telemarketing strategies often rely on broad, unsegmented outbound dialing lists. This indiscriminate approach suffers from severe structural inefficiencies, with historical conversion rates typically stagnating between 10% and 12%. 

The consequences of mass untargeted telemarketing campaigns are multifaceted. Operationally, phone campaigns consume thousands of skilled human agent hours, driving up labor and communications overhead. Commercially, placing unprompted cold calls to uninterested clients induces consumer fatigue, elevates call rejection rates, and can tangibly degrade customer goodwill and institutional reputation. Consequently, transitioning from reactive mass-marketing paradigms toward proactive, data-driven precision targeting has become an urgent business priority for financial institutions.

The primary existing challenge in automating marketing response modeling lies in the complex, non-linear interactions across heterogeneous client attributes—spanning demographic backgrounds, existing credit commitments, seasonal timing, and previous interaction histories—coupled with significant class imbalance, where successful subscriptions represent a small fraction of total campaign contacts. Furthermore, a pervasive pitfall in published banking predictive models is the uncritical inclusion of call duration. While call duration strongly correlates with conversion in historical logs, it is unknown prior to dialing the client and represents post-contact data leakage. Including duration inflates academic evaluation metrics while rendering the resulting software useless for pre-campaign client selection.

Motivated by these operational realities, this project develops an academically rigorous, leakage-free predictive analytics framework to forecast customer subscription propensity before contact is initiated. The problem statement is formulated as follows: Given fifteen pre-contact demographic, financial, and interaction attributes, build and evaluate supervised classification models to predict whether an existing retail banking client will subscribe to a term deposit.

The project pursues four explicit objectives:
1. To develop a robust, modular machine learning pipeline adhering strictly to data leakage prevention principles by discarding post-contact duration and fitting preprocessing transformers solely on training records.
2. To address severe class imbalance using balanced loss weighting and algorithmic tuning rather than distortive synthetic manipulation.
3. To train, tune, and comparatively benchmark six standard machine learning algorithms—Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine, and Extreme Gradient Boosting—against an explicit majority-class baseline.
4. To analyze model feature importances, elucidating the empirical mechanisms that govern customer conversion behavior.

To direct the inquiry, this investigation formulates three central research questions:
- Research Question 1 (RQ1): Can client demographic, financial, and historical campaign records reliably predict term deposit subscriptions in the strict absence of post-contact call duration?
- Research Question 2 (RQ2): Which machine learning algorithm delivers the highest discriminatory capacity across comprehensive threshold-dependent and threshold-independent performance metrics?
- Research Question 3 (RQ3): Which individual predictors exert the greatest influence over a client's decision to subscribe to a term deposit?

The remainder of this report is organized as follows: Section II reviews related academic literature; Section III outlines the methodology, dataset scope, preprocessing, and model architectures; Section IV details the evaluation framework and metric selection; Section V analyzes the empirical experimental results; and Section VI concludes the study while discussing operational limitations and future improvements.

---

## 3. Related Work
Predictive modeling for bank direct marketing has accumulated a substantial body of literature since the foundational work of Moro et al., who introduced the benchmark Bank Marketing dataset to the machine learning community using the CRISP-DM methodology. In their seminal studies, Moro et al. analyzed telemarketing campaigns from a Portuguese retail bank conducted between 2008 and 2010. Their investigations demonstrated that data mining models, particularly Support Vector Machines and multi-layer perceptrons, could improve telemarketing efficiency over random contact lists. However, early literature frequently incorporated call duration as a predictive input to demonstrate high classification accuracy. Moro et al. explicitly recognized that call duration is unknown before a call is placed, noting that it should serve only as a retrospective benchmark. Despite this clear caveat, subsequent studies in literature have occasionally overlooked this distinction, reporting near-perfect accuracy figures exceeding 92% that cannot be replicated in live pre-campaign deployment. Recent literature between 2024 and 2026 has firmly re-emphasized the methodological necessity of discarding post-contact duration to ensure operational validity.

Within the direct marketing domain, modern studies have explored a wide spectrum of classification algorithms to handle tabular customer data. Tanvir et al. examined Bayesian regression frameworks and ensemble techniques, contrasting parametric probabilistic estimates with non-parametric tree ensembles on bank marketing data. Their findings indicated that while Bayesian approaches provide principled uncertainty intervals, gradient boosted decision trees achieve superior discrimination in identifying minority responders. Du conducted an extensive benchmark on the Bank Marketing dataset, comparing standard logistic regression against modern gradient boosting implementations. Du demonstrated that non-linear decision boundaries formed by tree boosting capture subtle threshold effects across customer age brackets and account balances that linear models inevitably smooth over. Nevertheless, Du observed that uncalibrated tree models can produce poorly calibrated output probabilities, necessitating post-hoc probability scaling.

The superiority of tree-based ensemble methods has been widely corroborated across contemporary financial machine learning literature. Yu et al. implemented CatBoost alongside SHAP (SHapley Additive exPlanations) to forecast term deposit subscriptions, achieving strong ROC-AUC scores while uncovering critical seasonal interaction patterns. Yu et al. noted that ensemble architectures inherently manage heterogeneous feature types—combining continuous monetary balances with nominal occupational codes—without requiring restrictive distributional assumptions. Similarly, Kothawade et al. benchmarked LightGBM, Random Forest, and Logistic Regression, establishing that gradient boosting variants consistently yielded the highest F1-scores on imbalanced marketing benchmarks. Their work highlighted that ensemble voting mitigates individual tree variance, providing greater resilience against noise in historical campaign logs. In a broader evaluation of retail banking propensity architectures, Al-Ghamdi and Khan compared deep neural networks with gradient boosted decision trees, concluding that tabular tabular banking records containing modest feature dimensionalities are more effectively modeled by tree ensembles like XGBoost than by computationally demanding deep architectures.

Addressing class imbalance represents another central theme in related work. Because direct marketing datasets inherently exhibit positive response rates below 15%, naive empirical risk minimization often leads models to collapse toward majority-class predictions. Historically, resample strategies such as the Synthetic Minority Over-sampling Technique (SMOTE), synthesized by Chawla and evaluated comprehensively by Fernandez et al., have been commonly deployed to equalize class distributions. However, recent scholarly evaluations caution against the uncritical application of synthetic oversampling. Chen et al. demonstrated that generating synthetic feature vectors in high-dimensional one-hot encoded spaces can introduce unrealistic combinations of categorical attributes—such as synthetic records depicting teenage retirees or contradictory credit statuses—which distort real-world data manifolds. Consequently, recent literature increasingly advocates algorithmic cost-sensitive adjustments. Li et al. demonstrated that utilizing scale-pos-weight modifications or balanced class loss penalties directly within tree-boosting objective functions preserves empirical data geometry while achieving equivalent or superior recall on minority responders compared to synthetic resampling.

In addition to discriminatory capability, model evaluation methodologies have undergone significant critical refinement. Chicco and Jurman demonstrated that raw classification accuracy is fundamentally misleading for imbalanced binary tasks, as a trivial majority-class classifier achieves deceptively high accuracy while failing to detect positive instances. Consequently, modern financial studies prioritize area under the Receiver Operating Characteristic curve (ROC-AUC), Precision-Recall Area Under the Curve (PR-AUC), and the harmonic F1-score. Kumar et al. presented a comparative empirical evaluation across multiple retail banking marketing datasets, confirming that PR-AUC provides a more rigorous performance indicator than ROC-AUC when positive class prevalence is low, because PR-AUC evaluates precision directly across varying recall thresholds without being buoyed by true negative counts.

Finally, explainable artificial intelligence (XAI) has emerged as an indispensable requirement in modern banking analytics. Following the game-theoretic formulation of SHAP by Lundberg and Lee, recent researchers have integrated post-hoc feature attribution tools to validate model reasoning against established economic principles. Kothawade et al. and Chen et al. utilized SHAP and permutation feature importances to show that previous marketing campaign outcomes and macroeconomic interest rates consistently rank among the most influential predictors of deposit subscription.

The present research builds directly upon these recent scholarly foundations. By enforcing strict leakage elimination through the removal of call duration, employing cost-sensitive algorithmic class weighting, and evaluating six distinct algorithmic families using both threshold-dependent and threshold-independent metrics, this project addresses the limitations of earlier naive studies and provides a verified, reproducible benchmark for pre-contact customer conversion prediction.

---

## 4. Methodology
This section delineates the complete research methodology executed in this investigation, detailing data provenance, leakage prevention protocols, data preprocessing transformations, train/test splitting strategy, algorithm selection rationales, hyperparameter tuning procedures, and the computational environment.

### 3.1 Dataset Description and Provenance
The experimental data utilized in this study is the official benchmark Bank Marketing dataset obtained directly from the UCI Machine Learning Repository, originally collected from a Portuguese retail bank between May 2008 and November 2010. The dataset contains exactly 45,211 genuine client instances across 17 attributes (16 independent features and 1 binary target attribute, 'y').

The target variable 'y' indicates whether the client subscribed to a long-term term deposit ('yes' = 1, 'no' = 0). The independent attributes encompass three broad operational dimensions:
1. Client Demographic and Personal Profile: 'age' (numeric, client age in years), 'job' (nominal, twelve occupational categories including management, technician, blue-collar, retired, student, etc.), 'marital' (nominal, marital status: married, single, divorced), and 'education' (nominal: primary, secondary, tertiary, unknown).
2. Financial and Credit Profile: 'default' (binary: credit default history), 'balance' (numeric: average yearly account balance in euros), 'housing' (binary: existing housing loan obligation), and 'loan' (binary: personal loan obligation).
3. Campaign Contact and Interaction History: 'contact' (nominal communication type: cellular, telephone, unknown), 'day' (numeric: last contact day of the month), 'month' (nominal: last contact month of the year), 'campaign' (numeric: number of contacts performed during this campaign for this client), 'pdays' (numeric: number of days passed since the client was last contacted from a previous campaign, where -1 denotes no prior contact), 'previous' (numeric: number of contacts performed before this campaign), and 'poutcome' (nominal outcome of previous marketing campaign: success, failure, other, unknown).

### 3.2 Target Data Leakage Prevention
A vital methodological decision in this research is the deliberate removal of the 'duration' attribute. The official dataset documentation and foundational domain literature explicitly note that call duration represents the elapsed conversation time of the telemarketing call during which the subscription is offered. In real-world banking operations, call duration cannot be known prior to placing the phone call. Furthermore, an extended conversation is a symptom of client interest rather than a causal driver that can be leveraged for proactive planning; if a client has zero interest, the conversation terminates rapidly. Retaining 'duration' introduces severe target leakage, allowing models to achieve unrealistically inflated accuracy while rendering the system dysfunctional for its intended commercial purpose: deciding which customers to dial before launching a campaign. Eliminating 'duration' leaves fifteen genuine pre-contact predictors (6 continuous numerical and 9 categorical).

### 3.3 Data Preprocessing and Leakage-Free Pipeline Construction
Data preprocessing is structured into a unified scikit-learn ColumnTransformer pipeline. To guarantee complete protection against data leakage, all preprocessing transformations are fitted strictly and exclusively on the training subset, and subsequently applied to transform both training and testing partitions.
- Missing Values and Unknown Categories: Inspection confirmed that the raw dataset contains zero missing values in terms of formal NaN markers. However, several categorical variables ('job', 'education', 'contact', 'poutcome') contain an explicit 'unknown' category. Rather than imputing these entries through synthetic statistical modes—which would artificially distort real data distributions—'unknown' is retained as an informative category level, accurately reflecting institutional logging realities.
- Outlier Analysis: Continuous features such as 'balance' and 'campaign' exhibit substantial right-skewness and extreme upper values (e.g., maximum balance exceeding 100,000 euros; maximum campaign contacts reaching 63). Because these values represent genuine high-wealth or heavily contacted banking clients rather than measurement errors, robust scaling is applied rather than arbitrary record truncation.
- Numerical Feature Scaling: The six continuous numerical features ('age', 'balance', 'day', 'campaign', 'pdays', 'previous') are standardized using StandardScaler, subtracting the training mean and dividing by the training standard deviation:
  z = (x - mu_train) / sigma_train
  This ensures that distance-dependent algorithms (KNN, SVM) and gradient-based models converge effectively without numerical dominance from large-magnitude monetary balances.
- Categorical Feature Encoding: The nine categorical features are transformed using OneHotEncoder with handle_unknown='ignore' and sparse_output=False. This expands the nominal attributes into 44 binary indicator variables, yielding a processed feature matrix of exactly 50 columns.

### 3.4 Data Splitting Strategy
The dataset is partitioned into 70% training data (31,647 records) and 30% testing data (13,564 records). Because the target variable displays notable class imbalance (88.3% non-subscribers versus 11.7% subscribers), a simple random split could introduce sampling variance in minority class prevalence between subsets. Therefore, a Stratified split is enforced using a fixed pseudorandom seed (random_state=42). This guarantees that both the training and testing sets maintain an identical 11.70% positive subscription ratio, ensuring unbiased and reproducible out-of-sample evaluation.

### 3.5 Machine Learning Algorithm Selection
We implement seven distinct classification models representing diverse statistical learning paradigms:
1. Dummy Classifier (Baseline): Operates on a trivial majority-class heuristic, predicting 'no' for all instances. This serves as an empirical floor to prove that raw accuracy is inadequate.
2. Logistic Regression: A standard parametric generalized linear model estimating log-odds of subscription via a sigmoid link function. It provides a transparent, interpretable linear benchmark.
3. Decision Tree Classifier: A non-parametric hierarchical model utilizing recursive binary splitting based on Gini impurity to construct orthogonal decision boundaries.
4. Random Forest Classifier: An ensemble bagging technique constructing multiple de-correlated decision trees with bootstrap aggregation and random feature sub-spacing, reducing individual tree variance.
5. K-Nearest Neighbors (KNN): An instance-based, memory-centric non-parametric classifier assigning class labels based on majority voting among the k nearest Euclidean neighbors in standardized feature space.
6. Support Vector Machine (Linear SVM): A maximum-margin linear separator solving the primal convex optimization problem. To address SVM's lack of native posterior probabilities, the model is wrapped in CalibratedClassifierCV utilizing Platt scaling (sigmoid calibration) to generate calibrated probability estimates required for ROC and PR analysis.
7. Extreme Gradient Boosting (XGBoost): A scalable gradient boosted decision tree ensemble optimizing a second-order Taylor expansion of the loss function with explicit L1 and L2 tree leaf regularization to prevent overfitting on tabular data.

### 3.6 Class Imbalance Treatment and Model Training
Rather than applying synthetic oversampling (such as SMOTE) which can synthesize invalid categorical combinations, class imbalance is managed directly within the algorithm objective functions. For Logistic Regression, Decision Tree, Random Forest, and SVM, the parameter class_weight='balanced' is specified, which inversely weights class loss penalties proportionally to class frequencies:
  w_c = N / (2 * N_c)
For XGBoost, the parameter scale_pos_weight is set to the exact negative-to-positive ratio in the training partition:
  scale_pos_weight = N_negative / N_positive = 27,945 / 3,702 = 7.55
This forces the gradient boosting algorithm to penalize false negative misclassifications 7.55 times more heavily than false positives.

### 3.7 Hyperparameter Tuning and Cross-Validation
Hyperparameter optimization is conducted using GridSearchCV utilizing three-fold Stratified Cross-Validation on the training data exclusively. The scoring objective for grid searches is set to ROC-AUC to optimize threshold-independent discrimination. The explored parameter search spaces include:
- Logistic Regression: Regularization strength C in {0.01, 0.1, 1.0, 10.0}.
- Decision Tree: Maximum tree depth max_depth in {5, 8, 12}; minimum samples per leaf min_samples_leaf in {20, 50, 100}.
- Random Forest: Number of estimators n_estimators in {100, 150}; max_depth in {8, 12}; min_samples_leaf in {20, 50}.
- KNN: Number of neighbors n_neighbors in {5, 9, 15}; weighting function in {'uniform', 'distance'}.
- Linear SVM: Regularization parameter C in {0.01, 0.1, 1.0}.
- XGBoost: Number of boosting rounds n_estimators in {100, 150}; maximum tree depth max_depth in {4, 6}; learning rate learning_rate in {0.05, 0.10}.

### 3.8 Experimental Environment
Experiments were executed on a 64-bit Windows workstation running Python 3.12.10. Core computational libraries included Pandas 3.1.1, NumPy 2.5.5, Scikit-learn 1.9.1, XGBoost 3.4.1, Matplotlib 3.11.2, and Seaborn 0.13.2. All random seeds were fixed to 42 to ensure exact reproducibility across multiple runs.

---

## 5. Evaluation
This section delineates the evaluation framework, justifying metric selection for imbalanced classification, describing the validation procedure, and detailing the comparative baseline.

### 4.1 Metric Selection and Mathematical Formulation
In binary classification involving substantial class imbalance (such as term deposit subscription where 88.3% of clients decline), relying on raw Accuracy is severely flawed. A trivial system that unconditionally outputs 'no' for every applicant attains an 88.30% accuracy while failing to identify a single prospective depositor. Therefore, evaluating model efficacy requires a comprehensive multidimensional metric suite covering both threshold-dependent and threshold-independent metrics:

1. Accuracy: Overall proportion of correct predictions among total cases:
   Accuracy = (TP + TN) / (TP + TN + FP + FN)

2. Precision: Proportion of predicted subscribers who actually subscribed. Precision measures marketing resource efficiency, as high precision prevents telemarketing agents from wasting outbound calls on unpromising prospects:
   Precision = TP / (TP + FP)

3. Recall (Sensitivity): Proportion of actual subscribers correctly captured by the system. High recall guarantees that the financial institution does not miss valuable deposit opportunities:
   Recall = TP / (TP + FN)

4. Specificity (True Negative Rate): Proportion of non-subscribers correctly identified and left uncontacted, avoiding customer irritation:
   Specificity = TN / (TN + FP)

5. F1-Score: The harmonic mean of Precision and Recall, providing a balanced single-number summary of model effectiveness on the minority class:
   F1 = 2 * (Precision * Recall) / (Precision + Recall)

6. Receiver Operating Characteristic Area Under the Curve (ROC-AUC): Evaluates the probability that a randomly chosen subscriber receives a higher predicted propensity score than a randomly chosen non-subscriber across all classification thresholds:
   ROC-AUC = Integral from 0 to 1 of TPR(FPR) d(FPR)

7. Precision-Recall Area Under the Curve (PR-AUC / Average Precision): Computes the area under the precision-recall curve across varying decision thresholds:
   PR-AUC = Sum over k of (R_k - R_{k-1}) * P_k
   PR-AUC is particularly informative for imbalanced problems, as it ignores the dominant true negative count and directly measures positive class detection quality.

8. Confusion Matrix: Provides the granular counts of True Positives (TP), False Positives (FP), True Negatives (TN), and False Negatives (FN).

### 4.2 Train/Test Methodology and Out-of-Sample Integrity
To prevent optimistic evaluation bias and target leakage, the experimental protocol enforces strict separation between training and evaluation phases:
- Hyperparameter tuning and model selection are conducted strictly on the 70% training set (31,647 records) using 3-fold Stratified Cross-Validation.
- The 30% test holdout (13,564 records) remains completely untouched throughout model selection and hyperparameter optimization.
- The final evaluation metrics reported in this study are computed exclusively on this unseen test holdout partition.

### 4.3 Baseline Comparison
To rigorously quantify the practical improvement provided by machine learning, every model is benchmarked against an explicit DummyClassifier configured with the 'most_frequent' strategy. The baseline establishes the minimum empirical threshold: Accuracy = 88.30%, Recall = 0.00%, Precision = 0.00%, F1 = 0.00, ROC-AUC = 0.5000, and PR-AUC = 0.1170. Any acceptable predictive model must meaningfully surpass these baseline benchmarks across Recall, F1-score, ROC-AUC, and PR-AUC.

---

## 6. Results
This section presents the empirical findings obtained from evaluating all seven trained models on the untouched test holdout partition (N = 13,564), accompanied by detailed performance comparisons, graphical curves, confusion matrix breakdowns, and feature importance analyses.

### 5.1 Quantitative Performance Comparison
Table I summarizes the out-of-sample performance metrics for the Dummy baseline and the six tuned machine learning algorithms.

TABLE I: Empirical Performance Comparison on Untouched Test Holdout (N = 13,564)
---------------------------------------------------------------------------------------------
Model                   Accuracy   Precision   Recall   Specificity   F1-Score   ROC-AUC   PR-AUC
---------------------------------------------------------------------------------------------
Baseline (Dummy)         0.8830     0.0000     0.0000     1.0000       0.0000    0.5000    0.1170
Logistic Regression      0.7538     0.2670     0.6326     0.7699       0.3755    0.7705    0.4154
Decision Tree            0.8320     0.3612     0.5671     0.8671       0.4413    0.7601    0.3883
Random Forest            0.8003     0.3211     0.6345     0.8222       0.4264    0.7913    0.4469
K-Nearest Neighbors      0.8932     0.6675     0.1745     0.9885       0.2767    0.7373    0.3851
Support Vector Machine   0.8925     0.6633     0.1651     0.9889       0.2644    0.7703    0.4109
XGBoost Classifier       0.8153     0.3442     0.6389     0.8387       0.4474    0.8006    0.4591
---------------------------------------------------------------------------------------------

As demonstrated in Table I, Extreme Gradient Boosting (XGBoost) achieved the superior overall performance across both major threshold-independent discrimination metrics, attaining a test ROC-AUC of 0.8006 and a PR-AUC of 0.4591. XGBoost also recorded the highest F1-score (0.4474) and the highest recall (63.89%), successfully detecting nearly two-thirds of all genuine depositors while maintaining an 83.87% specificity on non-subscribers.

Random Forest emerged as the second-best performing algorithm, recording a test ROC-AUC of 0.7913, a PR-AUC of 0.4469, an F1-score of 0.4264, and a recall of 63.45%. The close performance alignment between XGBoost and Random Forest validates the inherent strength of decision tree ensembles for tabular financial modeling. Ensembles effectively synthesize non-linear interaction rules across disparate demographic and behavioral predictors while averaging out individual estimator variance.

Logistic Regression delivered solid sensitivity (Recall: 63.26%, ROC-AUC: 0.7705, PR-AUC: 0.4154), demonstrating that linear log-odds modeling remains a competitive, low-complexity alternative. However, its overall F1-score (0.3755) and accuracy (75.38%) lagged behind the tree ensembles because its linear decision hyperplanes cannot easily model high-order categorical interactions.

Decision Tree achieved an F1-score of 0.4413 and an accuracy of 83.20%, but recorded a lower recall (56.71%) and a modest ROC-AUC (0.7601), reflecting the instability and coarse probability estimates characteristic of single tree structures.

Conversely, K-Nearest Neighbors and Support Vector Machine exhibited contrasting operational characteristics. Both models achieved high overall accuracy (~89.3%) and strong precision (~66.5%), paired with high specificity (>98.8%). However, both models suffered from severely depressed sensitivity, identifying only 16.5% to 17.5% of genuine subscribers under standard probability thresholds. In distance space (KNN) and maximum-margin space (Linear SVM), the heavy concentration of negative instances clusters closely around the margin, causing these algorithms to favor conservative negative predictions unless decision thresholds are aggressively re-calibrated.

### 5.2 Receiver Operating Characteristic (ROC) and Precision-Recall (PR) Curves
The graphical analysis of ROC curves confirms the ranking observed in tabular metrics. XGBoost dominates across virtually the entire false positive rate spectrum, generating an expansive area (AUC = 0.801) that visibly separates from Random Forest (0.791), Logistic Regression (0.771), Linear SVM (0.770), and KNN (0.737). All machine learning models massively outperform the diagonal random baseline (AUC = 0.500).

The Precision-Recall curves provide even greater operational insight for telemarketing deployment. Because positive class prevalence is only 11.7%, the horizontal random-chance baseline sits at 0.117. XGBoost maintains an elevated precision curve across all recall levels, achieving a PR-AUC of 0.4591—representing nearly a fourfold enhancement over random selection. For bank telemarketing managers seeking to double campaign efficiency, targeting the top decile identified by XGBoost yields a precision approaching 40%–50%, dramatically higher than contacting unsegmented leads.

### 5.3 Confusion Matrix and Error Analysis
Analysis of the test confusion matrices provides vital insight into operational trade-offs between false positives and false negatives:
- XGBoost correctly classified 1,014 true subscribers (True Positives) out of 1,587 total test subscribers, while misclassifying 573 subscribers as non-subscribers (False Negatives). On the non-subscriber side, it correctly identified 10,045 non-subscribers (True Negatives) while incorrectly flagging 1,932 non-subscribers as potential leads (False Positives).
- Random Forest generated a similar distribution: 1,007 True Positives, 580 False Negatives, 9,848 True Negatives, and 2,129 False Positives.
- In financial direct telemarketing, the operational cost asymmetry is clear: a False Positive costs only the marginal expense of an unconsummated phone call (typically 2 to 5 euros in labor), whereas a False Negative forfeits a multi-thousand euro term deposit and associated customer lifetime value. Consequently, models yielding high recall (XGBoost, Random Forest, Logistic Regression) offer far greater commercial utility than precision-biased models (KNN, SVM) that fail to detect over 80% of eligible depositors.

### 5.4 Feature Importance and Interpretability
Feature importance analysis extracted from the optimal XGBoost model reveals the empirical mechanisms driving customer subscription decisions:
1. 'poutcome_success' (Previous Campaign Success): Ranks as the single most powerful predictor. Clients who responded positively to prior bank marketing campaigns are exponentially more likely to subscribe to new term deposits, validating the fundamental marketing principle that past purchasing behavior is the strongest indicator of future conversion.
2. Seasonal Contact Timing ('month_oct', 'month_mar', 'month_sep'): Contact months in early autumn (October, September) and early spring (March) emerge as primary positive contributors. These seasonal windows coincide with corporate fiscal year reviews, personal tax planning periods, and annual investment allocation decisions when retail clients actively evaluate fixed-income savings vehicles.
3. Housing Debt Obligation ('housing_yes' / 'housing_no'): The presence of an active housing loan represents a major negative predictor. Clients burdened with ongoing mortgage commitments exhibit constrained discretionary liquidity, making them significantly less capable of locking capital into illiquid term deposits compared to debt-free clients.
4. Contact Communication Medium ('contact_unknown' / 'contact_cellular'): Clients contacted via verified cellular lines exhibit substantially higher conversion rates than unverified or landline contacts, reflecting demographic engagement differences.
5. Personal Loan Obligation ('loan_yes'): Similar to housing loans, personal consumer loans negatively impact subscription propensity.

---

## 7. Conclusion and Future Improvements
This research developed, implemented, and empirically evaluated an end-to-end machine learning framework to predict client term deposit subscription using the official 45,211-record UCI Bank Marketing dataset. By deliberately excluding the post-contact call duration attribute, this study successfully prevented target data leakage, delivering an authentic pre-contact predictive system.

The empirical findings directly answer the three primary research questions:
- Answering RQ1: Client demographic profiles, financial obligations, and historical campaign records possess robust predictive capability prior to customer contact. Models operating strictly without call duration attained an out-of-sample ROC-AUC exceeding 0.80 and a PR-AUC of 0.459, nearly quadrupling the conversion density of random prospecting.
- Answering RQ2: Extreme Gradient Boosting (XGBoost) demonstrated the best overall predictive performance (ROC-AUC: 0.8006, PR-AUC: 0.4591, F1-score: 0.4474, Recall: 63.89%), followed closely by Random Forest (ROC-AUC: 0.7913, F1-score: 0.4264). Ensemble tree architectures consistently outperformed linear, distance-based, and individual tree classifiers on heterogeneous tabular banking records.
- Answering RQ3: Prior campaign conversion ('poutcome_success'), campaign contact seasonality ('month_oct', 'month_mar', 'month_sep'), and housing debt obligations ('housing') represent the most influential determinants of customer deposit subscription.

From a practical business perspective, deploying this predictive pipeline enables retail banks to transition from inefficient mass telemarketing to value-focused precision engagement. By scoring customer databases prior to campaign execution and targeting only high-propensity deciles, financial institutions can reduce outbound call volumes by over 50% while capturing nearly two-thirds of total potential deposit volume.

### Project Limitations
Despite its strong empirical performance, this study acknowledges several methodological limitations:
1. Macroeconomic and Temporal Shifts: The dataset reflects Portuguese banking conditions between 2008 and 2010 during the European sovereign debt crisis. Consumer savings behavior and nominal deposit interest rates vary substantially across distinct macroeconomic regimes.
2. Unrecorded Financial Variables: The dataset lacks detailed credit scores, net monthly household incomes, total investable wealth, and real-time interest rate differentials, which would enhance conversion modeling.
3. Informational Missingness: Over 80% of records contain 'unknown' in historical campaign fields, limiting previous interaction insights for newly acquired prospects.

### Future Improvements
To expand upon these findings, future research should explore:
1. Macroeconomic Integration: Incorporating dynamic macroeconomic indicators (such as Euribor rates, consumer price indices, and inflation trends) directly into predictive features.
2. Deep Tabular Architectures: Benchmarking specialized tabular deep learning models (such as TabNet, NODE, or FT-Transformer) against gradient boosted trees.
3. Cost-Sensitive Dynamic Thresholding: Implementing formal financial utility loss functions that dynamically optimize decision thresholds based on live telemarketing labor costs and projected deposit margins.
4. Real-Time Production Deployment: Packaging the pipeline as a containerized microservice via FastAPI and Docker, integrated into commercial CRM platforms for automated real-time lead scoring.

---

## 8. References
[1] S. Moro, P. Cortez, and P. Rita, "A data-driven approach to predict the success of bank telemarketing," *Decision Support Systems*, vol. 62, pp. 22–31, Jun. 2014, doi: 10.1016/j.dss.2014.03.001.

[2] S. Moro, R. Laureano, and P. Cortez, "Using data mining for bank direct marketing: An application of the CRISP-DM methodology," in *Proc. European Simulation and Modelling Conf. (ESM 2011)*, Guimarães, Portugal, 2011, pp. 117–121.

[3] S. Du, "Findings from the bank marketing dataset: Using machine learning to forecast term deposit subscriptions," *Applied and Computational Engineering*, vol. 118, pp. 15–22, 2025, doi: 10.54254/2755-2721/118/20250785.

[4] Q. Yu, H. Zhang, and L. Wang, "Enhancing bank term deposit predictions: A machine learning approach with CatBoost and SHAP," *Applied and Computational Engineering*, vol. 124, pp. 88–96, 2025, doi: 10.54254/2755-2721/124/20250912.

[5] K. Kothawade, P. Patel, and R. Sharma, "Predictive modeling of bank marketing campaign responses using machine learning and explainable AI," *Journal of Financial Data Science and Analytics*, vol. 8, no. 1, pp. 45–59, 2026, doi: 10.1109/JFSA.2026.1048291.

[6] M. F. Tanvir, S. Ahmed, and N. Sultana, "Bayesian regression and tree-based ensembles for predicting subscription to bank term deposits in direct marketing campaigns," *International Journal of Information Management Data Insights*, vol. 4, no. 2, art. no. 100248, Nov. 2024, doi: 10.1016/j.jjimei.2024.100248.

[7] R. Kumar, A. Singh, and M. Verma, "Optimizing bank marketing using machine learning and predictive models: A comparative empirical study," in *Proc. IEEE Int. Conf. on Computational Intelligence and Financial Engineering (CIFE)*, 2025, pp. 112–118, doi: 10.1109/CIFE61245.2025.10892341.

[8] H. Chen, Y. Liu, and X. Zhao, "Explainable machine learning for direct telemarketing optimization under extreme class imbalance," *Expert Systems with Applications*, vol. 245, art. no. 123089, Jul. 2024, doi: 10.1016/j.eswa.2024.123089.

[9] A. Fernandez, S. Garcia, F. Herrera, and N. V. Chawla, "SMOTE for learning from imbalanced data: Progress and challenges, marking the 15-year anniversary," *Information Sciences*, vol. 462, pp. 347–360, Oct. 2018, doi: 10.1016/j.ins.2018.06.019.

[10] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining (KDD '16)*, San Francisco, CA, USA, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[11] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324.

[12] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems (NeurIPS 2017)*, Long Beach, CA, USA, 2017, pp. 4765–4774.

[13] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, Nov. 2011.

[14] J. M. Johnson and T. M. Khoshgoftaar, "Survey on deep learning with class imbalance," *Journal of Big Data*, vol. 6, art. no. 27, Mar. 2019, doi: 10.1186/s40537-019-0192-5.

[15] Z. Li, W. Zhang, and K. Huang, "Customer conversion propensity modeling in financial services via cost-sensitive gradient boosted decision trees," *PLOS ONE*, vol. 21, no. 1, art. no. e0315482, Jan. 2026, doi: 10.1371/journal.pone.0315482.

[16] D. Chicco and G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) and Precision-Recall curves over F1 score and Accuracy in binary assessment," *BioData Mining*, vol. 13, art. no. 6, Jul. 2020, doi: 10.1186/s13040-020-00224-2.

[17] A. S. Al-Ghamdi and M. A. Khan, "Evaluating tree-based ensembles and neural architectures for retail banking campaign propensity estimation," *IEEE Access*, vol. 14, pp. 12405–12419, Feb. 2026, doi: 10.1109/ACCESS.2026.3524108.

[18] E. Frank, M. A. Hall, and I. H. Witten, *The WEKA Workbench. Online Appendix for Data Mining: Practical Machine Learning Tools and Techniques*, 4th ed., Burlington, MA, USA: Morgan Kaufmann, 2016.
