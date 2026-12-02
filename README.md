# Customer Churn Prediction

Machine learning pipeline that predicts which subscription customers are likely to churn, evaluates two classifiers, and exports a churn risk score for every customer.

> **Note:** The dataset is synthetic and for learning purposes only. Results do not represent real business performance.

## Project Overview

| Step | What was done |
|---|---|
| 1. Feature encoding | One-Hot encoding for categorical features, MinMax scaling for numeric features |
| 2. Train/test split | Stratified 80/20 split (640 train / 160 test), `random_state=42` |
| 3. Modeling | Logistic Regression and Random Forest |
| 4. Evaluation | Precision, Recall, F1-Score, ROC-AUC and ROC curve |
| 5. Output | Churn risk score per customer (`churn_risk_scores.csv`) |

## Repository Structure

```
.
├── churn_model.py                  # Encode, split, train, evaluate, export scores
├── make_report.py                  # Builds the PDF report from metrics.json
├── customer_churn_model_v2.csv     # Input dataset (800 customers)
├── churn_risk_scores.csv           # Output: risk score for every customer
├── metrics.json                    # Evaluation metrics
├── roc_curve.png                   # ROC curves for both models
├── churn_report.pdf                # Full written report
├── requirements.txt
└── README.md
```

## Dataset

800 customers, 12 features plus the target `Churn` (41.8% churned). No missing values or duplicates.

| Type | Features |
|---|---|
| Categorical (One-Hot) | Region, SubscriptionType, ContractType, PaymentMethod, AutoPay |
| Numeric (MinMax) | Age, TenureMonths, MonthlyChargesINR, TotalChargesINR, SupportTickets, LatePayments |
| Dropped | CustomerID (identifier) |

Encoders and scalers are part of a scikit-learn `Pipeline` and are fitted on training data only, so no information leaks from the test set.

## How to Run

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install -r requirements.txt
python churn_model.py      # trains models, writes metrics, ROC plot and risk scores
python make_report.py      # optional: needs reportlab (pip install reportlab)
```

Python 3.9+ recommended. Results are reproducible (fixed seed).

## Results (20% held-out test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.638 | 0.576 | 0.507 | 0.540 | 0.679 |
| Random Forest | 0.656 | 0.600 | 0.537 | 0.567 | 0.674 |

**Selected model:** Logistic Regression (highest ROC-AUC and easiest to interpret).

![ROC curves](roc_curve.png)

### Key drivers of churn

- **Lower risk:** One-Year and Two-Year contracts, longer tenure
- **Higher risk:** more late payments, more support tickets

### Interpretation

Performance is modest (ROC-AUC about 0.68). The model ranks customers better than chance but misses roughly half of churners at the default 0.5 threshold. Both models perform similarly, which suggests limited signal in the data rather than an overly simple model. With only 160 test customers, the gap between models is within noise. Lowering the decision threshold would raise recall at the cost of precision.

## Output: Churn Risk Scores

`churn_risk_scores.csv` is sorted from highest to lowest risk.

| Column | Description |
|---|---|
| CustomerID | Customer identifier |
| ChurnRiskScore | Predicted churn probability (0 to 1) |
| RiskBand | Low (< 0.33), Medium (0.33 to 0.66), High (> 0.66) |
| PredictedChurn | 1 if score >= 0.5 |
| ActualChurn | True label |
| Split | `train` or `test`; only `test` rows are unseen by the model |

Use only `test` rows to judge accuracy; `train` rows are in-sample.

## Limitations

- Synthetic data, single dataset, no external validation
- Small test set (160 rows), so metrics have wide uncertainty
- Default 0.5 threshold; no hyperparameter tuning or cross-validation
- Risk band cut-offs are illustrative, not calibrated to business costs

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, ReportLab
