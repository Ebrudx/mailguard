---
license: mit
language:
  - en
  - tr
tags:
  - phishing-detection
  - email-security
  - text-classification
  - scikit-learn
base_model: distilbert/distilbert-base-multilingual-cased
---

# MailGuard models

Trained models used by the MailGuard email security application. They are loaded by `app/predictor.py` from the source repository: https://github.com/Ebrudx/mailguard

| File | Description |
|---|---|
| `distilbert_phishing/` | `distilbert-base-multilingual-cased` fine-tuned for attack vs. normal emails (40K samples, max 256 tokens) |
| `tfidf_vectorizer.pkl`, `best_classical_phishing.pkl` | TF-IDF (50K uni/bi-grams) + calibrated LinearSVC |
| `ensemble_weights.json` | Ensemble weights (BERT 0.35, SVM 0.65) |
| `optimal_thresholds.json` | Thresholds selected on validation (phishing 0.5, nigerian_fraud 0.96 — evaluation only, ceo_fraud 0.899) |
| `ceo_fraud_rf.pkl`, `ceo_feature_cols.csv` | CEO Fraud Random Forest and its 34 input columns |
| `isolation_forest.pkl`, `graph_scaler.pkl`, `graph_features.csv` | Enron communication-graph features and anomaly detector |

Test results (phishing ensemble): F1 0.9902, AUC 0.9999. CEO Fraud (Random Forest): F1 0.547, PR-AUC 0.550.

**Limitations:** CEO Fraud labels were produced by keyword-based weak labeling of Enron emails, and the CEO Fraud model was trained while all graph features were zero (see the source repository). The `.pkl` files require `scikit-learn==1.6.1`. Only load pickle files you trust.
