# Customer Churn Prediction with XGBoost

Predicts telecom customer churn using XGBoost, with SMOTE for class imbalance,
GridSearchCV for hyperparameter tuning, and SHAP for model explainability.

## Problem

Telecom companies lose significant revenue when customers cancel their
subscriptions. This project builds a model to flag customers who are likely
to churn *before* they leave, enabling proactive retention outreach.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(Kaggle / IBM) — 7,043 customers, 21 features, ~26.5% churn rate (imbalanced).

## Approach

1. **Data cleaning** — Fixed the `TotalCharges` column (loaded as text due to
   blank values), imputed missing values with the median.
2. **Encoding** — Binary categorical columns label-encoded; multi-category
   columns one-hot encoded to avoid fake ordinality.
3. **EDA** — Visualized churn distribution, tenure vs churn, and monthly
   charges vs churn to understand key drivers before modeling.
4. **Class imbalance** — Applied SMOTE on the training split only (fit after
   the train/test split to avoid data leakage).
5. **Modeling** — XGBoost Classifier, hyperparameters tuned via GridSearchCV
   (5-fold cross-validation) over `max_depth`, `learning_rate`,
   `n_estimators`, and `subsample`.
6. **Evaluation** — Classification report, confusion matrix, and ROC-AUC on
   the untouched, original test set.
7. **Explainability** — SHAP values used to identify which features most
   influence individual churn predictions.

## Results

| Metric | Score |
|---|---|
| ROC-AUC | 0.823 |
| Recall (Churn) | 0.80 |
| Precision (Churn) | 0.53 |
| F1 (Churn) | 0.64 |
| Accuracy | 0.76 |

**Why recall was prioritized:** missing an at-risk customer (false negative)
is costlier than a false retention offer (false positive), so the model was
tuned to catch as many actual churners as possible while keeping precision
at a workable level.

## Key Insights (SHAP)

- Month-to-month contracts and low tenure are the strongest churn drivers.
- Long-term contracts and add-on services (tech support, online security)
  reduce churn risk.
- High monthly charges combined with short tenure is a strong risk signal.

![Churn Distribution](images/churn_distribution.png)
![ROC Curve](images/roc_curve.png)
![Confusion Matrix](images/confusion_matrix.png)
![SHAP Summary](images/shap_summary.png)

## Tech Stack

Python · pandas · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · SHAP ·
matplotlib · seaborn

## Project Structure

```
customer-churn-prediction/
├── README.md
├── requirements.txt
├── data/
│   └── (dataset — see Dataset section for download link)
├── notebooks/
│   └── churn_prediction.ipynb
└── images/
    ├── churn_distribution.png
    ├── roc_curve.png
    ├── confusion_matrix.png
    └── shap_summary.png
```

## How to Run

```bash
git clone https://github.com/yuvan05-ship-it/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
jupyter notebook notebooks/churn_prediction.ipynb
```

## Future Improvements

- Compare SMOTE against `scale_pos_weight` as an alternative imbalance
  strategy.
- Deploy the model behind a simple API (Flask/FastAPI) for a live demo.
- Add threshold tuning based on a precision-recall curve rather than the
  default 0.5 cutoff.

## Author

Yuvanraj M — [GitHub](https://github.com/yuvan05-ship-it) ·
[LinkedIn](https://linkedin.com/in/yuvanraj05)
