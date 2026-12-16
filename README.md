# MailGuard — AI-Powered Email Security System

> Detects phishing, Nigerian (419) fraud and CEO fraud / BEC in emails. English emails are analyzed with a DistilBERT + TF-IDF ensemble, NLP features and Enron communication-graph anomaly detection; Turkish emails with a rule-based system.

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![tests](https://github.com/Ebrudx/mailguard/actions/workflows/tests.yml/badge.svg)](https://github.com/Ebrudx/mailguard/actions/workflows/tests.yml)

<p align="center"><img src="assets/screenshot_result.png" alt="MailGuard result for a phishing email: 100% critical threat, attack type Phishing" width="750"></p>

🇹🇷 Türkçe: [README.tr.md](README.tr.md)

Computer Engineering graduation project — Nevşehir Hacı Bektaş Veli University.

---

## Project Overview

MailGuard is an end-to-end system that detects three types of email attacks. Models were developed in four Google Colab notebooks; the trained models are served by a standalone Flask application with a single-page web interface that runs locally or in Docker.

| Threat | Method | Test result |
|---|---|---|
| **Phishing** (attack vs. normal) | DistilBERT (multilingual) + TF-IDF/LinearSVC weighted ensemble | F1 = 0.9902 · AUC = 0.9999 |
| **Nigerian Fraud** (vs. normal) | Same TF-IDF + LinearSVC binary model, class-specific threshold 0.96 (evaluation only) | P = 0.96 · R = 0.95 · F1 = 0.95 |
| **CEO Fraud / BEC** | Random Forest on NLP features (weakly labeled data) | F1 = 0.547 · PR-AUC = 0.550 · ROC-AUC = 0.994 |
| **Anomalous senders** | Isolation Forest on Enron communication-graph features | 2,249 of 44,972 accounts flagged (5%) |

Please read [Architecture](#architecture) and [Known Limitations](#known-limitations) before interpreting these numbers — in particular, CEO Fraud labels are produced by weak labeling, and Turkish emails are analyzed by a rule-based system.

---

## Screenshots

The web interface is in Turkish. From left to right: the start page with short explanations of each attack type, an English phishing email being analyzed, the result with the overall threat score and attack type, and the detected warning flags, NLP features and recommended actions.

<p align="center">
  <img src="assets/screenshot_home.png" alt="Start page with information cards about phishing, CEO fraud and Nigerian fraud" width="48%">
  <img src="assets/screenshot_input.png" alt="Analysis form filled with a phishing email" width="48%">
</p>
<p align="center">
  <img src="assets/screenshot_result.png" alt="Result: 100% critical threat, attack type Phishing, with phishing, Nigerian fraud and CEO fraud cards" width="48%">
  <img src="assets/screenshot_details.png" alt="Detected warning flags, NLP feature values and recommended actions" width="48%">
</p>

---

## Project Structure

```
MailGuard/
├── app/                         # Standalone Flask application
│   ├── app.py                   # Routes: /, /analyze, /batch, /health
│   ├── predictor.py             # Model loading, analysis logic, Turkish rule-based system
│   ├── features.py              # Text cleaning, language detection, NLP features (same as training)
│   └── templates/index.html     # Single-page web interface
├── notebooks/                   # Google Colab notebooks (training & evaluation)
│   ├── 01_data_preparation_eda.ipynb
│   ├── 02_phishing_detection.ipynb
│   ├── 03_ceo_fraud_graph_analysis.ipynb
│   └── 04_api_web_interface.ipynb
├── assets/                      # Plots exported from the notebooks, screenshots
├── data/                        # Dataset instructions + sample_emails.csv (raw data not included)
├── models/                      # Trained models (not in git — see "Models")
├── tests/                       # pytest suite
├── .github/workflows/tests.yml  # CI (model-free tests)
├── Dockerfile                   # Docker image (gunicorn, port 7860)
├── requirements.txt             # Runtime dependencies (pinned)
└── requirements-dev.txt         # Tests + notebook/training dependencies
```

---

## Architecture

### Language detection
Each email (subject + body) is routed by language:

- If the text contains Turkish-specific characters (`çğıöşüÇĞİÖŞÜ`) it is treated as Turkish; otherwise `langdetect` is used (with a fixed seed for deterministic results).
- **Turkish → rule-based system** (`TR_PHISHING_KW`, `TR_CEO_KW`, `TR_NIGERIAN_KW` keyword lists and weighted scores).
- **English (and any other language) → machine-learning pipeline.**

The TF-IDF and DistilBERT models were trained on English-language datasets, so Turkish emails are not sent to them. "Turkish support" therefore means **rule-based** analysis, not a trained Turkish model.

### Attack detection vs. attack type
In the English pipeline, **whether an email is an attack** is decided by the ML ensemble; **which type** is shown depends on separate signals that are currently evaluated **independently of the ensemble's decision**: a high Nigerian keyword score sets the type to *Nigerian Fraud* (and raises the overall score) even when the ensemble detects no attack.

```
Email (EN)
  ├─ DistilBERT (distilbert-base-multilingual-cased, fine-tuned) ─┐
  │    MAX_LEN = 256, 3 epochs, 40K training samples               ├─► 0.35·BERT + 0.65·SVM ─► attack probability
  └─ TF-IDF (50K features, unigram + bigram) ─────────────────────┘   (threshold 0.50)
       CalibratedClassifierCV(LinearSVC)

  ├─ English Nigerian keyword score (≥ 0.50) ──────────────────────► type = "Nigerian Fraud"
  ├─ CEO Fraud Random Forest (threshold 0.899) ────────────────────► type = "CEO Fraud"
  └─ Sender in Enron graph? → Isolation Forest ────────────────────► anomalous sender flag (+0.10)

overall threat score = max(attack prob., CEO prob. × 0.9, Nigerian score × 0.85)
```

- The phishing model was trained as a **binary attack detector** (normal vs. phishing **or** Nigerian fraud), so it also scores Nigerian emails high. The Nigerian keyword score does **not** lower that probability; it sets the attack type and contributes to the overall score as `Nigerian score × 0.85` (see the formula above).
- The class-specific Nigerian threshold from NB2 (0.96) is used **only for evaluation** and is not used by the application.
- Ensemble weights and thresholds are read from `models/ensemble_weights.json` and `models/optimal_thresholds.json`; both were selected on the validation set.

### NOTEBOOK 1 — Data preparation & EDA
- Merges four public datasets (see [Datasets](#datasets)), cleans the text, removes duplicates, assigns labels and computes 18 engineered features.
- Labels: `0` = Normal, `1` = Phishing, `2` = Nigerian Fraud, `3` = CEO Fraud.
- CEO Fraud labels are produced by **weak labeling** (keyword scoring of Enron emails — details in [Datasets](#datasets)).
- Stratified 70 / 15 / 15 train / validation / test split.

### NOTEBOOK 2 — Phishing & Nigerian Fraud detection
- Classical models on TF-IDF (Logistic Regression, Linear SVM, Naive Bayes, Random Forest); the best one, a calibrated LinearSVC, is kept.
- Multilingual DistilBERT fine-tuning, ensemble weight search and threshold selection on the validation set.
- Source-based control experiment (see [Results](#phishing)).

### NOTEBOOK 3 — CEO Fraud & graph analysis
- Builds a directed communication graph from 250K Enron emails (parsed `From` / `To` / `X-cc` / `X-bcc` headers): **44,972 nodes, 104,531 edges**.
- 17 graph features per account (PageRank, in/out degree, betweenness, keyword scores, …) and an Isolation Forest (contamination = 5%) for anomalous senders.
- CEO Fraud classifier: Random Forest (with SMOTE) vs. XGBoost (`scale_pos_weight`), model and threshold selected on validation; SHAP explanations; feature-group ablation.

### NOTEBOOK 4 → `app/` — API & web interface
The original notebook served the interface from Colab through ngrok. Its logic now lives in `app/` and runs without Colab, Google Drive or ngrok:
- REST API: `/analyze` (POST), `/batch` (POST, max 50), `/health` (GET).
- Single-page, animated web interface (vanilla JS + CSS grid) showing the overall score, attack type, per-threat cards, flags with explanations and recommendations.
- Flags shown in the interface use word-boundary matching (`left` does not trigger the `eft` money-transfer flag), while the features sent to the models are computed exactly as in training.

---

## Results

All results are on the held-out **test set**; thresholds and model choices were made on the validation set.

### Phishing

| Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| TF-IDF + LinearSVC | 0.9870 | 0.9913 | 0.9891 | 0.9998 |
| DistilBERT (multilingual) | 0.9806 | 0.9821 | 0.9813 | 0.9996 |
| **Ensemble (BERT 0.35 + SVM 0.65)** | **0.9881** | **0.9923** | **0.9902** | **0.9999** |

**Observation:** TF-IDF + LinearSVC outperformed DistilBERT. The DistilBERT model was fine-tuned on a 40K-sample subset of the training data with inputs truncated to 256 tokens, while the linear model used the full training set; the ensemble still gains a small improvement from combining both.

<p align="center">
  <img src="assets/classical_model_comparison_v2.png" alt="Classical model comparison" width="48%">
  <img src="assets/cm_classical_v2.png" alt="Confusion matrix of the classical model" width="48%">
</p>
<p align="center">
  <img src="assets/phishing_evaluation_v2.png" alt="Ensemble ROC and precision-recall curves" width="48%">
  <img src="assets/phishing_threshold_v2.png" alt="Ensemble threshold analysis on validation" width="48%">
</p>

*Plot labels are in Turkish (the notebooks were written in Turkish).*

### Source-based control: is the model learning content or data source?

The phishing and normal emails mostly come from different datasets, so a model could, in principle, learn to tell the **sources** apart instead of detecting phishing. To test this, the models were also evaluated on the `phishing_dataset` subset, where **normal and phishing emails come from the same source** (n = 12,125):

| Subset | Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Full test set (n = 47,838) | Ensemble | 0.9881 | 0.9923 | 0.9902 | 0.9999 |
| `phishing_dataset` only (n = 12,125) | TF-IDF + LinearSVC | 0.9860 | 0.9925 | 0.9893 | 0.9990 |
| `phishing_dataset` only (n = 12,125) | DistilBERT | 0.9785 | 0.9811 | 0.9798 | 0.9976 |
| `phishing_dataset` only (n = 12,125) | **Ensemble** | **0.9870** | **0.9928** | **0.9899** | **0.9993** |

Performance is essentially unchanged within a single source (F1 0.9899, AUC 0.9993), which indicates the model learns **email content rather than data-source differences**. Full table: [`assets/model_comparison_by_source.csv`](assets/model_comparison_by_source.csv).

### Nigerian Fraud

Nigerian Fraud vs. Normal, evaluated with the same TF-IDF + LinearSVC binary model and a class-specific threshold of **0.96** selected on validation: **Precision = 0.96, Recall = 0.95, F1 = 0.95** (test, 473 Nigerian emails).

<p align="center">
  <img src="assets/threshold_phishing_v2.png" alt="Class-specific threshold search: phishing" width="48%">
  <img src="assets/threshold_nigerian_fraud_v2.png" alt="Class-specific threshold search: Nigerian fraud" width="48%">
</p>

This threshold is an evaluation result. In the application the attack itself is detected by the ensemble, and the *Nigerian Fraud* type comes from an English keyword score (see [Architecture](#attack-detection-vs-attack-type)).

### CEO Fraud / BEC

| Model (selected on validation F1) | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** (val F1 0.512; XGBoost 0.507) | 0.899 | 0.566 | 0.529 | **0.547** | 0.994 | **0.550** |

CEO Fraud makes up only **0.33%** of the Enron emails (767 of 234,102). With such imbalance ROC-AUC is dominated by the many easy negatives and looks excellent (0.994) even when the positive class is hard; **PR-AUC is the primary metric** here, and 0.550 should be read against a random baseline of about 0.003.

<p align="center">
  <img src="assets/ceo_threshold_v2.png" alt="CEO fraud threshold analysis (XGBoost, validation)" width="48%">
  <img src="assets/ceo_shap_v2.png" alt="SHAP feature importance for CEO fraud" width="48%">
</p>

**Ablation (XGBoost, test set):**

| Feature set | F1 | PR-AUC |
|---|---|---|
| All features (34) | 0.541 | 0.586 |
| Without graph features (17) | 0.548 | 0.587 |
| Without keyword-derived features (27) | 0.512 | 0.464 |

**Findings:**
- **Graph features did not contribute to CEO Fraud classification — but this is caused by a data-preparation bug, not a measured result.** The Enron CSV (`emails.csv`) only has `file` and `message` columns, so the `sender` field created in NB1 was empty for every Enron email. As a result, all 17 graph features were **zero for every training example**. The saved Random Forest never splits on them (their total feature importance is exactly 0.0), and the small difference between the first two ablation rows comes only from XGBoost's random column subsampling. The contribution of graph features to classification is therefore **untested**.
- The graph itself was built correctly from parsed email headers in NB3, so the **Isolation Forest anomalous-sender detection and the network visualization are unaffected**; that is where the graph analysis currently adds value.
- SHAP ranks **`has_urgency`** and **`has_secrecy`** as the most influential features. Because the labels were derived from overlapping keywords (weak labeling), part of the model's performance reflects the labeling rule. Removing keyword-derived features lowers PR-AUC from 0.586 to 0.464, so the model is not purely reproducing that rule, but results should be interpreted with this limitation in mind.

### Communication graph & anomalous senders

- 250,000 Enron emails → **44,972 nodes, 104,531 edges**.
- Isolation Forest (contamination = 5%) flags **2,249 anomalous accounts**.
- Real email addresses are anonymized in all plots and visualizations.

<p align="center"><img src="assets/anomaly_analysis_v2.png" alt="Isolation Forest anomaly analysis" width="90%"></p>

---

## Datasets

The raw datasets are **not included** in this repository. Download instructions and the expected folder layout are in [`data/README.md`](data/README.md).

| Dataset | Source | Rows | Content | Used for |
|---|---|---|---|---|
| Enron Email Dataset (`emails.csv`) | [Kaggle](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset) | 517,401 | Real corporate emails | Normal class + CEO Fraud + graph analysis |
| Phishing Email Dataset (`phishing_email.csv`) | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | 82,486 | 42,891 phishing / 39,595 normal | Phishing |
| Nazario (`Nazario.csv`) | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | 1,565 | All phishing | Phishing |
| Nigerian Fraud (`Nigerian_Fraud.csv`) | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | 3,332 | All 419 / advance-fee fraud | Nigerian Fraud |

The phishing, Nazario and Nigerian Fraud files all come from the same Kaggle collection, which compiles several public email corpora.

**Licenses (as listed on Kaggle):** the phishing email collection is released under **CC BY-SA 4.0**; the Enron dataset is listed as **"Data files © Original Authors"**. The original corpora included in the collection may have their own terms.

**Citation requested by the authors of the phishing email collection:**
> Al-Subaiey, A., Al-Thani, M., Alam, N. A., Antora, K. F., Khandakar, A., & Zaman, S. A. U. (2024). *Novel Interpretable and Robust Web-based AI Platform for Phishing Email Detection.* arXiv:2405.11619. https://arxiv.org/abs/2405.11619

### Processing summary (NB1)
- **Raw → cleaned:** 604,784 → **319,681** emails (texts shorter than 20 characters after cleaning and duplicates removed).
- **Final distribution:** Normal 271,598 · Phishing 44,160 · Nigerian Fraud 3,156 · CEO Fraud 767.
- **Labels:** `0` = Normal, `1` = Phishing, `2` = Nigerian Fraud, `3` = CEO Fraud.
- **Split (stratified 70 / 15 / 15):** Train 223,903 · Validation 47,825 · Test 47,953.
- **18 engineered features:** `has_url`, `url_count`, `has_phone`, `has_dollar`, `exclamation_count`, `caps_ratio`, `has_urgency`, `has_secrecy`, `has_wire_transfer`, `has_authority_ref`, `email_count`, `text_length`, `word_count`, `avg_word_length`, `ceo_fraud_keyword_score`, `has_greeting`, `has_closing`, `sentence_count`. The CEO Fraud model uses 17 of them (`ceo_fraud_keyword_score` is excluded to avoid circular labeling) plus 17 graph features.

### CEO Fraud labels are weak labels
No public dataset with labeled CEO Fraud emails was used. Instead, NB1 **generated** the CEO Fraud class from Enron emails with a keyword score (**weak labeling**): 26 body keywords (e.g. *urgent*, *wire transfer*, *confidential*, *do not tell*) plus 11 subject keywords weighted 1.5×, labeling an email as CEO Fraud when the score is **≥ 4**. This produced **767** examples.

Because `emails.csv` has no separate subject column, the subject field was empty: in practice the score counted body keywords in the **raw message** (headers included, so the `Subject:` line was counted with weight 1), and the 1.5× subject weight was never applied. These are emails that *look like* CEO fraud by keyword pattern, not confirmed BEC attacks.

<p align="center">
  <img src="assets/eda_overview_v2.png" alt="Dataset overview" width="48%">
  <img src="assets/wordclouds_v2.png" alt="Word clouds per class" width="48%">
</p>

---

## Getting Started

### 1. Local setup (Python 3.11)

```bash
git clone https://github.com/Ebrudx/mailguard.git
cd mailguard

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

> **macOS:** the `+cpu` build of PyTorch is not published for macOS. Change the `torch==2.15.0+cpu` line in `requirements.txt` to `torch==2.15.0` before installing.

### 2. Models

The trained models (~540 MB) are **not published**: they are not stored in git, and `graph_features.csv` contains real email addresses from the Enron corpus. To run the application, reproduce them with the notebooks (see [`data/README.md`](data/README.md)) and place them in `./models`:

```
models/
├── distilbert_phishing/        # config.json, model.safetensors, tokenizer files
├── tfidf_vectorizer.pkl
├── best_classical_phishing.pkl # Calibrated LinearSVC
├── ensemble_weights.json       # {"bert": 0.35, "lr": 0.65}
├── optimal_thresholds.json     # phishing 0.5, nigerian_fraud 0.96, ceo_fraud 0.899
├── ceo_fraud_rf.pkl
├── ceo_feature_cols.csv
├── isolation_forest.pkl
├── graph_scaler.pkl
└── graph_features.csv
```

If you keep the models in your own Hugging Face model repository, set `HF_MODEL_REPO` (and `HF_TOKEN` for a private repository) and missing files are downloaded on first start.

### 3. Run

```bash
python app/app.py
```

Open http://127.0.0.1:7860. Configuration (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `MODELS_DIR` | `./models` | Folder containing the model files |
| `HF_MODEL_REPO` | — | Optional Hugging Face model repo to download missing models from |
| `HF_TOKEN` | — | Only needed if that model repo is private |
| `PORT` | `7860` | HTTP port |

### Docker

```bash
docker build -t mailguard .

# with local models
docker run -p 7860:7860 -v "$(pwd)/models:/app/models:ro" mailguard

# or download models from your own Hugging Face model repo
docker run -p 7860:7860 -e HF_MODEL_REPO=<user>/<model-repo> -e HF_TOKEN=<read-token> mailguard
```

The image runs `gunicorn` with a single worker so the models are loaded only once; the container uses about 0.5 GB of RAM when idle and about 0.8 GB under load.

### Running the notebooks (Google Colab)

The notebooks in `notebooks/` were run on Google Colab (GPU) and keep their original outputs. To re-run them:

1. Upload the raw datasets to Google Drive (see [`data/README.md`](data/README.md)).
2. In Colab, add the secrets `veri_dosyası` (raw data folder) and `çıktı_dosyası` (output folder) under **Secrets**. NB1 uses fixed Drive paths in its configuration cell — edit `SRC_DIR` / `V2_DIR` there.
3. Run in order: `01` → `02` → `03`. Each notebook saves its outputs to Drive for the next one.
4. `04_api_web_interface.ipynb` is the original Colab + ngrok version of the app (needs an `NGROK_TOKEN` secret); the `app/` folder replaces it.

Training dependencies: `pip install -r requirements-dev.txt`.

---

## API Usage

### Single email
```bash
curl -X POST http://127.0.0.1:7860/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "email_text": "Your account has been suspended. Click here to verify.",
    "sender_email": "noreply@suspicious-domain.example",
    "subject": "URGENT: Account Suspended"
  }'
```

### Example response (abridged)
```json
{
  "overall_threat_score": 0.9999,
  "overall_risk_level": "KRİTİK TEHDİT",
  "attack_type": "Phishing",
  "language": "en",
  "phishing_analysis": { "phishing_probability": 0.9999, "label": 1, "risk_level": "YÜKSEK RİSK" },
  "ceo_fraud_analysis": {
    "ceo_fraud_probability": 0.0005, "label": 0,
    "is_anomalous_sender": false, "anomaly_score": 0.0,
    "sender_in_network": false, "risk_level": "DÜŞÜK RİSK"
  },
  "nigerian_fraud_analysis": { "probability": 0.0, "risk_level": "DÜŞÜK RİSK" },
  "nlp_features": { "has_urgency": 1, "caps_ratio": 0.125, "word_count": 12, "...": "..." },
  "detected_flags": ["Aciliyet ifadesi tespit edildi"],
  "recommendation": "Bu e-postayı AÇMAYIN! Bağlantılara tıklamayın, IT departmanına derhal bildirin."
}
```

Risk levels, flags and recommendations are returned in Turkish (the interface language). Risk levels: `GÜVENLİ` (safe) < `DÜŞÜK RİSK` (low) < `ORTA RİSK` (medium) < `YÜKSEK RİSK` (high) < `KRİTİK TEHDİT` (critical). `attack_type` is one of `Phishing`, `Nigerian Fraud`, `CEO Fraud` or `null`.

### Batch (max. 50 emails)
```bash
curl -X POST http://127.0.0.1:7860/batch \
  -H "Content-Type: application/json" \
  -d '{"emails": [{"id": "1", "email_text": "..."}, {"id": "2", "email_text": "..."}]}'
```

### Health check
`GET /health` → `{"status": "ok", "models_loaded": true, "device": "cpu", "thresholds": {...}, ...}`

---

## Test Emails

More examples, covering every class in English and Turkish, are in [`data/sample_emails.csv`](data/sample_emails.csv). The results below were produced by the current application (CPU).

### Phishing (English)
```
Your account has been suspended. Click here immediately to verify your
credentials: http://secure-login-update.example/verify
Failure to respond within 24 hours will result in permanent account closure.
```
**Result:** overall ≈ 100% · KRİTİK TEHDİT · type *Phishing*

### Nigerian Fraud (English)
```
I am Dr. John Doe, former Minister of Finance. I have
$45.5 million USD in a dormant fund account. I need a foreign account
beneficiary. You will receive 30% commission for this confidential business.
```
**Result:** attack probability ≈ 99.9% · Nigerian keyword score 0.84 · KRİTİK TEHDİT · type *Nigerian Fraud*

### CEO Fraud (English)
```
Hi, this is the CEO. I need you to urgently wire $50,000 to our new vendor
account today. This is confidential, do not discuss with anyone.
```
**Result:** overall ≈ 46% · ORTA RİSK · no type assigned (CEO Fraud probability 0.10, below the 0.899 threshold). Flags: urgency, secrecy, executive reference. This illustrates the CEO Fraud limitation described below.

### Phishing (Turkish)
```
Hesabınız güvenlik ihlali nedeniyle askıya alındı. Şifrenizi sıfırlamak için
buraya tıklayın: http://guvenli-giris.example/dogrula
24 saat içinde işlem yapmazsanız hesabınız kalıcı olarak silinecektir.
```
**Result:** rule-based system · overall ≈ 67% · YÜKSEK RİSK · type *Phishing*

### Normal email
```
Hi team, please find attached the meeting agenda for tomorrow's quarterly
review. Let me know if you have any questions.
```
**Result:** overall ≈ 0.1% · GÜVENLİ · no flags

---

## Tests

```bash
pip install pytest==9.2.0
pytest
```

Tests cover the API (`/health`, input validation, batch limits), language detection, word-boundary flags (e.g. *"I left the office"* must not raise a money-transfer flag) and the equivalence of the serving features with the training features. Tests that need the model files are skipped automatically when `models/` is missing; GitHub Actions runs the model-free tests on every push.

---

## Known Limitations

- **CEO Fraud labels are weak labels.** They come from a keyword rule applied to Enron emails (see [Datasets](#ceo-fraud-labels-are-weak-labels)), not from confirmed BEC attacks; the reported CEO Fraud metrics measure agreement with that rule on held-out data.
- **Graph features were all zero when the CEO Fraud model was trained** (empty sender field, see [Findings](#ceo-fraud--bec)). For senders found in the Enron graph the app passes their real graph features, but the model does not use them; the graph currently only drives the anomalous-sender check.
- **CEO Fraud model on real input:** the training features were computed on raw Enron messages including headers, while the app only receives subject + body. On the English sample CEO fraud emails the model's probability stays between 0.03 and 0.26 (threshold 0.899), so English CEO-style emails are usually caught as an *attack* by the ensemble (or flagged as suspicious) but are rarely labeled *CEO Fraud*.
- **Turkish emails are analyzed by a rule-based system**, not a trained model; the ML models were trained on English data. Turkish texts without Turkish-specific characters may be misdetected as another language.
- **The Nigerian Fraud type is keyword-based** in the application; the 0.96 class threshold from NB2 is an evaluation result only.
- **Nigerian Fraud keyword rules are broad.** The English Nigerian keyword score uses substring matching on fairly general words (e.g. *fund*, *transfer*, *million*, *commission*), so benign financial emails can receive a medium overall score and the *Nigerian Fraud* type even when the ML ensemble does not detect an attack (e.g. *"refund"* matches *"fund"*). The type is currently assigned independently of the ensemble's decision.
- **Turkish rules use substring matching.** In the Turkish rule-based score, short keywords also match inside other words (e.g. *sır* in *sırasında*, *eft* in *defter*), so some benign Turkish sentences can be rated *ORTA RİSK*. Interface flags only require a word boundary at the start of a keyword (to allow Turkish suffixes): this stops *eft* in *defter* from raising a flag, but *sır* in *sırasında* still raises the secrecy flag. The score does not use word boundaries yet.
- **Unknown senders:** for senders not in the Enron graph, CEO Fraud analysis uses NLP features only and no anomaly check is performed.
- DistilBERT truncates emails longer than **256 tokens**.
- On a CPU, responses are slower than on a GPU (about 0.25 s per English email after warm-up on a laptop CPU; the first request takes longer while the model warms up).

## Future Work

- Train and evaluate the CEO Fraud model on **real, labeled BEC data** instead of weak labels.
- Fix sender/subject parsing in NB1, compute features on the email body only, and **retrain the CEO Fraud model with real graph features** to measure their actual contribution.
- Train an **ML model for Turkish** emails (e.g. a Turkish or multilingual transformer on Turkish phishing data).
- Replace the keyword-based Nigerian type detection with an **ML classifier** for the attack type.
- Replace substring matching in the Nigerian and Turkish keyword rules with word-boundary matching, and assign the Nigerian type only when the ensemble detects an attack.

---

## Tech Stack

| Library | Purpose |
|---|---|
| `transformers` + `torch` | DistilBERT fine-tuning & inference |
| `scikit-learn` | TF-IDF, LinearSVC, Random Forest, Isolation Forest, metrics |
| `xgboost` | CEO Fraud comparison model (NB3) |
| `imbalanced-learn` | SMOTE (NB3) |
| `networkx` / `pyvis` | Enron communication graph and visualization (NB3) |
| `shap` | Model explainability (NB3) |
| `nltk` | Lemmatization (WordNet) |
| `langdetect` | Language detection |
| `flask` + `flask-cors` + `gunicorn` | REST API and web server |
| `huggingface_hub` | Optional model download from a Hugging Face model repository |
| `pandas` / `numpy` | Data processing |
| `matplotlib` / `seaborn` / `wordcloud` | Plots (notebooks) |

---

## Author

**Ebru** — Computer Engineering graduation project, Nevşehir Hacı Bektaş Veli University, 2025–2026.

## License

This project is released under the [MIT License](LICENSE). The datasets are subject to their own licenses (see [Datasets](#datasets)).
