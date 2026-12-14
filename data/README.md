# Data

The raw and processed datasets are **not included** in this repository:

- they are large (the processed `all_data.csv` alone is ~1.2 GB);
- they are distributed by third parties under their own licenses;
- the Enron corpus contains real people's email addresses and messages.

This folder only contains this description and [`sample_emails.csv`](sample_emails.csv), a small hand-made set of examples for trying the application.

## 1. Download

| File | Dataset | Source | License |
|---|---|---|---|
| `emails.csv` | Enron Email Dataset | [Kaggle](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset) | Data files © Original Authors |
| `phishing_email.csv` | Phishing Email Dataset | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | CC BY-SA 4.0 |
| `Nazario.csv` | Nazario phishing corpus | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | CC BY-SA 4.0 |
| `Nigerian_Fraud.csv` | Nigerian (419) fraud emails | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | CC BY-SA 4.0 |

`phishing_email.csv`, `Nazario.csv` and `Nigerian_Fraud.csv` are files of the same Kaggle collection; licenses are as listed on Kaggle, and the original corpora in the collection may have their own terms. Its authors ask that you cite:

> Al-Subaiey, A., Al-Thani, M., Alam, N. A., Antora, K. F., Khandakar, A., & Zaman, S. A. U. (2024). *Novel Interpretable and Robust Web-based AI Platform for Phishing Email Detection.* arXiv:2405.11619. https://arxiv.org/abs/2405.11619

## 2. Where to put the files

Locally (git ignores everything in `data/` except this file and `sample_emails.csv`):

```
data/
└── raw/
    ├── emails.csv            # Enron — columns: file, message (raw message with headers)
    ├── phishing_email.csv    # columns used: text_combined, label (1 = phishing, 0 = normal)
    ├── Nazario.csv           # columns: sender, receiver, date, subject, body, urls, label
    └── Nigerian_Fraud.csv    # columns used: body, label
```

The notebooks were run on **Google Colab** and read the data from **Google Drive**. Upload the four files into one Drive folder (the *source folder*) and create a second, empty folder for the outputs (the *output folder*):

```
MyDrive/…/<source folder>/          MyDrive/…/<output folder>/
├── emails.csv                      ├── processed/   # all_data.csv, train.csv, val.csv, test.csv, graph_features.csv
├── phishing_email.csv              ├── models/      # trained models (copy these to ./models for the app)
├── Nazario.csv                     ├── plots/       # figures (copies are in ../assets)
└── Nigerian_Fraud.csv              └── results/     # ablation table, network visualization, statistics
```

## 3. Colab Secrets

In Colab, open **Secrets** (key icon in the left sidebar) and add:

| Name | Value | Used by |
|---|---|---|
| `veri_dosyası` | Path of the source folder, e.g. `/content/drive/MyDrive/<source folder>` | NB3 |
| `çıktı_dosyası` | Path of the output folder, e.g. `/content/drive/MyDrive/<output folder>` | NB2, NB3, NB4 |
| `NGROK_TOKEN` | ngrok auth token (only for the original NB4 web demo) | NB4 |

NB1 does not read these secrets: set `SRC_DIR` (source folder) and `V2_DIR` (output folder) in its path-configuration cell.

## 4. Notebook order

1. `notebooks/01_data_preparation_eda.ipynb` — merges and cleans the raw data, creates labels and features, writes `processed/*.csv`.
2. `notebooks/02_phishing_detection.ipynb` — TF-IDF models, DistilBERT, ensemble, thresholds → `models/`.
3. `notebooks/03_ceo_fraud_graph_analysis.ipynb` — Enron graph, Isolation Forest, CEO Fraud model → `models/`, `processed/graph_features.csv`.
4. `notebooks/04_api_web_interface.ipynb` — original Colab + ngrok demo (replaced by `app/`).

After step 3, copy the contents of the output folder's `models/` directory and `processed/graph_features.csv` into `./models` to run the application.

## 5. Processed data (`processed/all_data.csv`, `train.csv`, `val.csv`, `test.csv`)

319,681 rows after cleaning; stratified 70 / 15 / 15 split (train 223,903 · val 47,825 · test 47,953).

| Column | Description |
|---|---|
| `text` | Original email text (for Enron: the raw message including headers) |
| `attack_type` | `normal_enron`, `phishing`, `nigerian_fraud` or `ceo_fraud_candidate` |
| `source` | `enron`, `phishing_dataset`, `nazario` or `nigerian` |
| `label` | `0` Normal · `1` Phishing · `2` Nigerian Fraud · `3` CEO Fraud |
| `sender` | Sender address when the source has a sender column; **empty for all Enron rows** (`emails.csv` has no separate sender column) |
| `subject` | Subject when available; **empty for all Enron rows** |
| `text_clean` | Cleaned, lower-cased, lemmatized text (headers, HTML removed; URLs/emails/phone numbers replaced by `URL`/`EMAIL`/`PHONE`; Turkish characters kept) — input of the TF-IDF and DistilBERT models |
| `ceo_fraud_score` | Keyword score used for weak labeling of CEO Fraud (label 3 when ≥ 4, Enron only) |
| `has_url` … `sentence_count` | 18 engineered features (see the main README); `ceo_fraud_keyword_score` equals `ceo_fraud_score` |

### `graph_features.csv`

One row per email address in the Enron communication graph (44,972 rows): `email` followed by 17 graph features — `in_degree`, `out_degree`, `degree_ratio`, `pagerank`, `in_degree_centrality`, `out_degree_centrality`, `betweenness`, `avg_out_weight`, `max_out_weight`, `total_sent`, `kw_score_total`, `avg_kw_score`, `max_kw_score`, `one_time_ratio`, `unique_recipients`, `unique_senders`, `total_out_kw`.

> This file contains **real Enron email addresses**.

## 6. `sample_emails.csv`

24 examples (6 per class, English and Turkish) for trying the application. They come from the main README's test emails, the quick tests in NB4 and synthetic messages written for this project. They contain **no real people's names, addresses or phone numbers**: addresses use reserved domains such as `example.com`, links use the reserved `.example` top-level domain, and phone numbers are fictional `555` numbers.

| Column | Description |
|---|---|
| `id` | Row number |
| `language` | `en` or `tr` |
| `label` / `label_name` | `0` Normal · `1` Phishing · `2` Nigerian Fraud · `3` CEO Fraud (the intended class of the example) |
| `subject`, `sender_email`, `email_text` | Fields accepted by the `/analyze` endpoint |
| `source` | `readme`, `nb4` or `synthetic` |

The labels describe what each example is meant to be, not what the model predicts. For example, the English CEO Fraud examples are usually *not* labeled CEO Fraud by the application (see "Known Limitations" in the main README).
