# bnpl-credit-risk-analytics
# BNPL Credit Risk Analytics
### Multiclass Risk Classification, Borrower Scorecard Development, Explainable Modeling & Expected Credit Loss Framework

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458)
![Status](https://img.shields.io/badge/Project-Research%20Prototype-green)

## 1. Project Overview

Buy Now, Pay Later (BNPL) services allow customers to purchase products and repay their obligations over time. While BNPL increases purchasing flexibility and financial accessibility, it also creates credit risk for lenders through late payments, excessive borrowing and potential customer defaults.

This project develops a machine learning-based BNPL credit risk classification framework to categorize borrowers into three risk groups:

- **Low Risk**
- **Medium Risk**
- **High Risk**

Using borrower financial information, credit characteristics and repayment-related variables, the project compares multiple classification algorithms and demonstrates how model outputs can support lending review and risk assessment.

The project also incorporates feature engineering, model explainability, a borrower scorecard prototype, a lending review framework and an Expected Credit Loss (ECL) calculation structure.

> **Important:** The available dataset contains pre-existing Low, Medium and High risk labels, not verified observed-default outcomes. Therefore, this project predicts risk categories rather than actual future defaults. Its class probabilities must not be interpreted as Probability of Default (PD).

---

## 2. Research Objectives

1. Analyze borrower financial and credit characteristics.
2. Identify patterns associated with different BNPL risk categories.
3. Develop financial and repayment-related features.
4. Compare machine learning classification algorithms.
5. Address class imbalance and improve minority-risk detection.
6. Evaluate model performance using multiple classification metrics.
7. Interpret model predictions using feature importance and explainability techniques.
8. Demonstrate how risk classification can support lending review decisions.
9. Develop a preliminary borrower scorecard and an ECL calculation framework.

---

## 3. Dataset Description

The dataset contains **10,000 customer records** and 11 columns.

| Variable | Description |
|---|---|
| Customer_ID | Unique customer identifier |
| Age | Customer age |
| Employment_Status | Employment category |
| Income_USD | Customer income |
| Credit_Score | Customer credit score |
| Total_BNPL_Active_Loans | Number of active BNPL loans |
| Total_BNPL_Debt_USD | Outstanding BNPL debt |
| Late_Payment_History | Historical late-payment indicator |
| Shopping_Category_Most_Frequent | Most frequent shopping category |
| Average_Transaction_Value_USD | Average transaction value |
| Default_Risk | Existing risk category (target) |

### Target Distribution

| Risk Category | Records | Percentage |
|---|---:|---:|
| Low | 8,801 | 88.01% |
| Medium | 678 | 6.78% |
| High | 521 | 5.21% |
| **Total** | **10,000** | **100%** |

The target distribution is imbalanced, with Low-risk customers representing the majority of observations. Consequently, model evaluation considers balanced accuracy and macro F1 in addition to overall accuracy.

---

## 4. Technology Stack

| Technology | Application |
|---|---|
| Python | Programming and model development |
| Pandas & NumPy | Data manipulation and numerical analysis |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Machine learning and model evaluation |
| Imbalanced-learn | SMOTE-based class imbalance treatment |
| XGBoost | Optional advanced model comparison |
| LightGBM | Optional advanced model comparison |
| SHAP | Model explainability |
| Joblib | Model serialization |

---

## 5. Methodology

### Step 1 — Data Preparation
- Dataset loading and structural validation.
- Missing-value and duplicate checks.
- Data type and plausibility checks.
- Exclusion of Customer_ID from model predictors.
- Stratified train-test splitting.

### Step 2 — Feature Engineering

Additional borrower-level variables are developed, including:

- Debt-to-income proxy.
- Debt burden.
- Log-transformed income.
- Log-transformed BNPL debt.
- Age groups.

These features are intended to capture borrower indebtedness and financial characteristics.

### Step 3 — Data Preprocessing

A machine learning preprocessing pipeline is implemented:

- Median imputation for numerical variables.
- Most-frequent imputation for categorical variables.
- Standard scaling of numerical features.
- One-hot encoding of categorical variables.

### Step 4 — Model Development

Four candidate classification models are compared:

1. Logistic Regression (Balanced)
2. Random Forest (Balanced)
3. Extra Trees (Balanced)
4. Random Forest + SMOTE

Stratified 5-fold cross-validation is used to compare model performance. Macro F1 is prioritized for champion model selection.

### Step 5 — Model Evaluation

The selected model is evaluated using:

- Accuracy
- Balanced Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Confusion Matrix
- Multiclass ROC-AUC (One-vs-Rest)

---

## 6. Model Performance

### Selected Model: Random Forest + SMOTE

The selected model achieved the following results on the held-out test dataset:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | **96.15%** |
| Balanced Accuracy | **89.72%** |
| Macro F1-score | **87.31%** |
| Macro Recall | **89.72%** |
| Macro ROC-AUC (OvR) | **99.10%** |

### Class-Level Performance

| Risk Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| High | 89% | 88% | 89% |
| Low | 99% | 98% | 98% |
| Medium | 68% | 83% | 75% |

**Interpretation:**

- The model correctly identifies a high proportion of High-risk-labelled customers.
- Low-risk classification performance is particularly strong.
- Medium-risk precision is comparatively weaker, indicating scope to reduce false-positive Medium classifications.
- Balanced accuracy and macro F1 provide a more informative assessment than accuracy alone for this imbalanced dataset.

---

## 7. Lending Review Framework

The model output is translated into a demonstration-based lending review workflow.

| Predicted Risk | Suggested Review Action |
|---|---|
| Low | Continue standard checks |
| Medium | Manual review |
| High | Enhanced manual review |

The purpose is to demonstrate how classification results can help prioritize applications for further assessment.

The framework is **not an automated approval or rejection policy**. Final lending decisions should incorporate affordability assessment, document verification, fraud controls, customer circumstances and the lender's approved credit policy.

---

## 8. Model Explainability

Permutation feature importance is used to examine the predictive contribution of borrower characteristics.

The notebook also includes a SHAP explainability module.

The leading reported predictive drivers include:

- Late payment history
- Debt-to-income proxy
- Debt burden
- Employment status
- Credit score
- Number of active BNPL loans
- Total BNPL debt

These results describe predictive relationships within the supplied dataset. They should not be interpreted as proof of causation.

---

## 9. Borrower Scorecard Development

A logistic regression-based scorecard prototype is developed using the existing High-risk category as the adverse label.

The scorecard includes:

- Binary High-risk-label classification.
- Predicted High-risk-label probabilities.
- Illustrative score scaling.
- Base score of 600.
- Points to Double the Odds (PDO) of 50.

The scorecard achieves a reported ROC-AUC of 0.9985 for distinguishing the existing High-risk label.

**Limitation:** This is a proxy scorecard for an existing risk category, not a validated default scorecard. The illustrative scale requires recalibration and validation before operational use.

---

## 10. Probability of Default (PD) and Expected Credit Loss (ECL)

The project includes a framework for future PD modeling and ECL calculation.

The standard calculation structure is:

\[
ECL = PD \times LGD \times EAD
\]

Where:

- **PD:** Probability of Default.
- **LGD:** Loss Given Default.
- **EAD:** Exposure at Default.

The notebook includes an ECL calculation function with input validation.

However, actual PD modeling is skipped because the dataset does not contain a verified observed-default flag. Actual ECL is also not estimated because validated PD, LGD and EAD observations are unavailable.

This distinction is important: risk-category probabilities are not equivalent to observed-default probabilities.

---

## 11. Key Limitations

1. The methodology used to create the existing risk labels is not documented.
2. No verified observed-default flag or default observation horizon is available.
3. No application date or repayment-performance date is available for out-of-time validation.
4. The income periodicity needs confirmation before interpreting debt-to-income measures.
5. The two engineered debt ratios are mathematically redundant under the notebook's formulas.
6. Validated LGD and EAD data are unavailable.
7. The scorecard is illustrative and not approved for operational lending decisions.

### Future Improvements

- Obtain verified default and repayment outcome data.
- Develop a genuine PD model with a defined prediction horizon.
- Perform out-of-time validation.
- Improve affordability and repayment-burden features.
- Calibrate probabilities and scorecard scaling.
- Estimate LGD and EAD using historical lending outcomes.
- Conduct model stability, fairness and monitoring assessments.

---

## 12. Repository Structure

```text
bnpl-credit-risk-analytics/
│
├── BNPL Project(1).ipynb
├── BNPL_Financial_Default_Risk_Dataset.csv
├── BNPL_Credit_Risk_Research_Report.pdf
│
├── README.md
└── requirements.txt
```

---

## 13. How to Run the Project

### Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/bnpl-credit-risk-analytics.git

cd bnpl-credit-risk-analytics
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the notebook

Open the notebook using Jupyter:

```bash
jupyter notebook
```

Run `BNPL Project(1).ipynb` from top to bottom.

Make sure the dataset CSV is available in the notebook's working directory.

### Suggested requirements.txt

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
lightgbm
shap
joblib
jupyter
```

---

## 14. Key Research Takeaways

This project demonstrates how machine learning can be applied to BNPL borrower risk classification and how model outputs can be connected to a practical lending review process.

The strongest result is the model's ability to distinguish the supplied risk categories while accounting for class imbalance. The project also demonstrates the importance of feature engineering, model explainability and careful interpretation of credit-risk outputs.

The next major development step is to replace the existing categorical risk labels with verified default outcomes, enabling genuine PD estimation and subsequent ECL modeling.

---

## 15. Author
MD. ASRAFUL  ISLAM 

**Credit Risk Analytics | Financial Modeling | Machine Learning**

Developed as an applied research and portfolio project to explore the intersection of financial analysis, borrower assessment, machine learning and credit risk management.

---

*Disclaimer: This project is an educational and research prototype. It is not a validated credit decision system, regulatory capital model, production PD model or approved ECL methodology.*
