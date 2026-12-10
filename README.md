# Credit Card Fraud Detection 💳

Detects fraudulent card transactions in a highly imbalanced dataset: **0.17% fraud**, 492 out of 284,807. Compares 4 imbalance strategies, including **SMOTE**, and chooses the alert threshold with a **€-based cost function**, tested on a later, unseen time period.

**Tools:** Python · pandas · scikit-learn · imbalanced-learn (SMOTE) · XGBoost · SHAP

![Test results](images/04_test_results.png)

## Why this is done the realistic way
- **Time-based split** (train 60% → validation 20% → test 20%). Earlier transactions train the model and later ones test it, which matches how a bank deploys.
- **SMOTE runs inside the training pipeline only.** Validation and test data are never resampled, so nothing leaks.
- **PR-AUC, not accuracy.** A model that never flags fraud is 99.83% "accurate".
- **The threshold is set on validation, then frozen** before scoring the test period.

## Model comparison (validation period)
| Model | PR-AUC | ROC-AUC |
|---|---|---|
| **XGBoost + SMOTE** | **0.791** | 0.971 |
| XGBoost (scale_pos_weight) | 0.785 | 0.983 |
| Logistic Regression (class weights) | 0.762 | 0.972 |
| Logistic Regression + SMOTE | 0.712 | 0.965 |

SMOTE helped XGBoost slightly but **hurt** logistic regression, so it is not a magic fix.

## Results on the unseen test period (XGBoost + SMOTE, PR-AUC 0.792)
Assumed costs: a missed fraud loses its amount, and every alert costs €5 to review. Total cost is almost flat across a wide threshold range, so two operating points were chosen on validation:

| | Max saving (t = 0.17) | Low friction (t = 0.90) |
|---|---|---|
| Frauds caught | **62 / 75 (83%)** | 54 / 75 (72%) |
| Precision | 22% | **93%** |
| False alarms | 224 | **4** |
| Alerts per 1,000 transactions | 5.0 | 1.0 |
| Net saving vs no model | **€4,733 (61%)** | €3,517 (46%) |

**Business recommendation:** use a two-tier rule. **Auto-block above 0.90**, and **send an SMS/OTP check between 0.17 and 0.90**. This keeps most of the saving without blocking hundreds of genuine customers.

![Threshold](images/03_threshold.png)

## Project structure
```
credit-card-fraud-detection/
├── data/raw/creditcard.csv          # not in git (150 MB); see "Data" below
├── notebooks/fraud_detection.ipynb
├── images/  models/  reports/       # charts, saved model, test_results.csv
```

## Data
*Credit Card Fraud Detection*, ULB Machine Learning Group and Worldline (Dal Pozzolo et al., 2015). Available from Kaggle (`mlg-ulb/creditcardfraud`) or OpenML (id 1597). Put `creditcard.csv` in `data/raw/`. Features V1–V28 are PCA-anonymised.

## Run it
```bash
pip install -r requirements.txt
cd notebooks && jupyter notebook fraud_detection.ipynb
```

## Limitations
The data covers only 2 days and the features are anonymised, so there is no merchant, device or location context. The €5 review cost is an assumption. In production you would add velocity features (transactions per hour, new merchant, distance from home) and retrain often as fraud patterns drift.

---
**Kazi Rashadul Haque** · [Portfolio](https://kazi-rashadul-haque.netlify.app) · [LinkedIn](https://www.linkedin.com/in/kazi-rashadul-haque-neon-49055b354)
