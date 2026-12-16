# MailGuard — Yapay Zeka Destekli E-Posta Güvenlik Sistemi

> E-postalarda phishing, Nigerian (419) dolandırıcılığı ve CEO Fraud / BEC saldırılarını tespit eder. İngilizce e-postalar DistilBERT + TF-IDF ensemble modeli, NLP özellikleri ve Enron iletişim ağı üzerinde anomali tespitiyle, Türkçe e-postalar ise kural tabanlı bir sistemle analiz edilir.

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![tests](https://github.com/Ebrudx/mailguard/actions/workflows/tests.yml/badge.svg)](https://github.com/Ebrudx/mailguard/actions/workflows/tests.yml)

<p align="center"><img src="assets/screenshot_result.png" alt="Bir phishing e-postası için MailGuard sonucu: %100 kritik tehdit, saldırı türü Phishing" width="750"></p>

🇬🇧 English: [README.md](README.md)

Bilgisayar Mühendisliği Bitirme Projesi — Nevşehir Hacı Bektaş Veli Üniversitesi.

---

## Proje Özeti

MailGuard, üç tür e-posta saldırısını tespit eden uçtan uca bir sistemdir. Modeller dört Google Colab notebook'unda geliştirildi; eğitilen modeller, yerelde veya Docker'da çalışan bağımsız bir Flask uygulaması ve tek sayfalık web arayüzü üzerinden sunulur.

| Tehdit | Yöntem | Test sonucu |
|---|---|---|
| **Phishing** (saldırı / normal) | DistilBERT (multilingual) + TF-IDF/LinearSVC ağırlıklı ensemble | F1 = 0.9902 · AUC = 0.9999 |
| **Nigerian Fraud** (normale karşı) | Aynı TF-IDF + LinearSVC ikili modeli, sınıf bazlı eşik 0.96 (yalnızca değerlendirme) | P = 0.96 · R = 0.95 · F1 = 0.95 |
| **CEO Fraud / BEC** | NLP özellikleri üzerinde Random Forest (zayıf etiketli veri) | F1 = 0.547 · PR-AUC = 0.550 · ROC-AUC = 0.994 |
| **Anormal göndericiler** | Enron iletişim ağı özellikleri üzerinde Isolation Forest | 44,972 hesaptan 2,249'u işaretlendi (%5) |

Bu rakamları yorumlamadan önce lütfen [Mimari](#mimari) ve [Bilinen Kısıtlamalar](#bilinen-kısıtlamalar) bölümlerini okuyun: özellikle CEO Fraud etiketleri zayıf etiketlemeyle üretilmiştir ve Türkçe e-postalar kural tabanlı sistemle analiz edilir.

---

## Ekran Görüntüleri

Soldan sağa: saldırı türlerini kısaca açıklayan başlangıç sayfası, analiz edilen İngilizce bir phishing e-postası, genel tehdit skoru ve saldırı türünü gösteren sonuç ekranı, tespit edilen uyarılar, NLP özellikleri ve öneriler.

<p align="center">
  <img src="assets/screenshot_home.png" alt="Phishing, CEO fraud ve Nigerian fraud bilgi kartlarıyla başlangıç sayfası" width="48%">
  <img src="assets/screenshot_input.png" alt="Phishing e-postasıyla doldurulmuş analiz formu" width="48%">
</p>
<p align="center">
  <img src="assets/screenshot_result.png" alt="Sonuç: %100 kritik tehdit, saldırı türü Phishing; phishing, Nigerian fraud ve CEO fraud kartları" width="48%">
  <img src="assets/screenshot_details.png" alt="Tespit edilen uyarılar, NLP özellik değerleri ve öneriler" width="48%">
</p>

---

## Proje Yapısı

```
MailGuard/
├── app/                         # Bağımsız Flask uygulaması
│   ├── app.py                   # Route'lar: /, /analyze, /batch, /health
│   ├── predictor.py             # Model yükleme, analiz mantığı, Türkçe kural tabanlı sistem
│   ├── features.py              # Metin temizleme, dil tespiti, NLP özellikleri (eğitimle aynı)
│   └── templates/index.html     # Tek sayfalık web arayüzü
├── notebooks/                   # Google Colab notebook'ları (eğitim ve değerlendirme)
│   ├── 01_data_preparation_eda.ipynb
│   ├── 02_phishing_detection.ipynb
│   ├── 03_ceo_fraud_graph_analysis.ipynb
│   └── 04_api_web_interface.ipynb
├── assets/                      # Notebook'lardan alınan grafikler, ekran görüntüleri
├── data/                        # Veri seti açıklamaları + sample_emails.csv (ham veri yok)
├── models/                      # Eğitilmiş modeller (git'e girmez — bkz. "Modeller")
├── tests/                       # pytest testleri
├── .github/workflows/tests.yml  # CI (modelsiz testler)
├── Dockerfile                   # Docker imajı (gunicorn, port 7860)
├── requirements.txt             # Çalışma zamanı bağımlılıkları (sabit sürümler)
└── requirements-dev.txt         # Test + notebook/eğitim bağımlılıkları
```

---

## Mimari

### Dil tespiti
Her e-posta (konu + gövde) diline göre yönlendirilir:

- Metin Türkçe'ye özgü karakter (`çğıöşüÇĞİÖŞÜ`) içeriyorsa Türkçe kabul edilir; aksi halde `langdetect` kullanılır (deterministik sonuç için sabit seed ile).
- **Türkçe → kural tabanlı sistem** (`TR_PHISHING_KW`, `TR_CEO_KW`, `TR_NIGERIAN_KW` anahtar kelime listeleri ve ağırlıklı skorlar).
- **İngilizce (ve diğer diller) → makine öğrenmesi pipeline'ı.**

TF-IDF ve DistilBERT modelleri İngilizce veri setleriyle eğitildiği için Türkçe e-postalar bu modellere gönderilmez. Dolayısıyla "Türkçe desteği", eğitilmiş bir Türkçe model değil, **kural tabanlı** analiz anlamına gelir.

### Saldırı tespiti ve saldırı türü
İngilizce akışta **e-postanın saldırı olup olmadığına** ML ensemble'ı karar verir; **gösterilen saldırı türü** ise şu anda **ensemble'ın kararından bağımsız** değerlendirilen ayrı sinyallerden gelir: yüksek bir Nigerian anahtar kelime skoru, ensemble saldırı tespit etmese bile türü *Nigerian Fraud* yapar (ve genel skoru yükseltir).

```
E-posta (EN)
  ├─ DistilBERT (distilbert-base-multilingual-cased, fine-tuned) ─┐
  │    MAX_LEN = 256, 3 epoch, 40K eğitim örneği                   ├─► 0.35·BERT + 0.65·SVM ─► saldırı olasılığı
  └─ TF-IDF (50K özellik, unigram + bigram) ──────────────────────┘   (eşik 0.50)
       CalibratedClassifierCV(LinearSVC)

  ├─ İngilizce Nigerian anahtar kelime skoru (≥ 0.50) ──────────────► tür = "Nigerian Fraud"
  ├─ CEO Fraud Random Forest (eşik 0.899) ─────────────────────────► tür = "CEO Fraud"
  └─ Gönderici Enron ağında mı? → Isolation Forest ────────────────► anormal gönderici uyarısı (+0.10)

genel tehdit skoru = max(saldırı olasılığı, CEO olasılığı × 0.9, Nigerian skoru × 0.85)
```

- Phishing modeli **ikili saldırı dedektörü** olarak eğitildi (normal / phishing **veya** Nigerian fraud); bu yüzden Nigerian e-postalara da yüksek skor verir. Nigerian anahtar kelime skoru bu olasılığı **düşürmez**, saldırı türünü belirler ve genel skora `Nigerian skoru × 0.85` olarak katılır (yukarıdaki formüle bakınız).
- NB2'deki Nigerian sınıf bazlı eşiği (0.96) **yalnızca değerlendirme amaçlıdır**; uygulamada kullanılmaz.
- Ensemble ağırlıkları ve eşikler `models/ensemble_weights.json` ve `models/optimal_thresholds.json` dosyalarından okunur; ikisi de validation setinde seçildi.

### NOTEBOOK 1 — Veri hazırlama ve EDA
- Dört açık veri setini birleştirir (bkz. [Veri Setleri](#veri-setleri)), metni temizler, tekrarları kaldırır, etiketleri atar ve 18 mühendislik özelliği hesaplar.
- Etiketler: `0` = Normal, `1` = Phishing, `2` = Nigerian Fraud, `3` = CEO Fraud.
- CEO Fraud etiketleri **zayıf etiketleme** (weak labeling) ile üretilir (Enron e-postalarına anahtar kelime skoru — ayrıntılar [Veri Setleri](#veri-setleri) bölümünde).
- Stratified %70 / %15 / %15 train / validation / test bölmesi.

### NOTEBOOK 2 — Phishing ve Nigerian Fraud tespiti
- TF-IDF üzerinde klasik modeller (Logistic Regression, Linear SVM, Naive Bayes, Random Forest); en iyisi olan kalibre edilmiş LinearSVC seçildi.
- Multilingual DistilBERT fine-tuning, ensemble ağırlık araması ve validation setinde eşik seçimi.
- Kaynak bazlı kontrol deneyi (bkz. [Sonuçlar](#phishing)).

### NOTEBOOK 3 — CEO Fraud ve graf analizi
- 250K Enron e-postasından (ayrıştırılmış `From` / `To` / `X-cc` / `X-bcc` başlıkları) yönlü iletişim ağı kurar: **44,972 düğüm, 104,531 kenar**.
- Her hesap için 17 graf özelliği (PageRank, giriş/çıkış derecesi, betweenness, anahtar kelime skorları, …) ve anormal göndericiler için Isolation Forest (contamination = %5).
- CEO Fraud sınıflandırıcısı: Random Forest (SMOTE ile) ve XGBoost (`scale_pos_weight`); model ve eşik validation'da seçildi; SHAP açıklamaları; özellik grubu ablasyonu.

### NOTEBOOK 4 → `app/` — API ve web arayüzü
Orijinal notebook arayüzü Colab'dan ngrok üzerinden sunuyordu. Bu mantık artık `app/` klasöründe ve Colab, Google Drive veya ngrok olmadan çalışıyor:
- REST API: `/analyze` (POST), `/batch` (POST, en fazla 50), `/health` (GET).
- Genel skoru, saldırı türünü, tehdit kartlarını, açıklamalı uyarıları ve önerileri gösteren tek sayfalık animasyonlu arayüz (vanilla JS + CSS grid).
- Arayüzdeki uyarılar kelime sınırlı eşleşme kullanır (`left` kelimesi `eft` para transferi uyarısını tetiklemez); modele giden özellikler ise eğitimdekiyle birebir aynı hesaplanır.

---

## Sonuçlar

Tüm sonuçlar ayrılmış **test setine** aittir; eşikler ve model seçimleri validation setinde yapıldı.

### Phishing

| Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| TF-IDF + LinearSVC | 0.9870 | 0.9913 | 0.9891 | 0.9998 |
| DistilBERT (multilingual) | 0.9806 | 0.9821 | 0.9813 | 0.9996 |
| **Ensemble (BERT 0.35 + SVM 0.65)** | **0.9881** | **0.9923** | **0.9902** | **0.9999** |

**Gözlem:** TF-IDF + LinearSVC, DistilBERT'ten daha iyi sonuç verdi. DistilBERT eğitim verisinin 40K örneklik bir alt kümesiyle ve 256 token'da kırpılmış girdilerle eğitildi; doğrusal model ise eğitim setinin tamamını kullandı. Ensemble, iki modeli birleştirerek yine de küçük bir iyileşme sağlıyor.

<p align="center">
  <img src="assets/classical_model_comparison_v2.png" alt="Klasik model karşılaştırması" width="48%">
  <img src="assets/cm_classical_v2.png" alt="Klasik modelin karışıklık matrisi" width="48%">
</p>
<p align="center">
  <img src="assets/phishing_evaluation_v2.png" alt="Ensemble ROC ve precision-recall eğrileri" width="48%">
  <img src="assets/phishing_threshold_v2.png" alt="Validation üzerinde ensemble eşik analizi" width="48%">
</p>

### Kaynak bazlı kontrol: model içeriği mi öğreniyor, veri kaynağını mı?

Phishing ve normal e-postalar çoğunlukla farklı veri setlerinden geldiği için bir model, ilke olarak phishing'i tespit etmek yerine **kaynakları** ayırt etmeyi öğrenebilir. Bunu sınamak için modeller, **normal ve phishing e-postaların aynı kaynaktan geldiği** `phishing_dataset` alt kümesinde de değerlendirildi (n = 12,125):

| Alt küme | Model | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Tüm test seti (n = 47,838) | Ensemble | 0.9881 | 0.9923 | 0.9902 | 0.9999 |
| Yalnızca `phishing_dataset` (n = 12,125) | TF-IDF + LinearSVC | 0.9860 | 0.9925 | 0.9893 | 0.9990 |
| Yalnızca `phishing_dataset` (n = 12,125) | DistilBERT | 0.9785 | 0.9811 | 0.9798 | 0.9976 |
| Yalnızca `phishing_dataset` (n = 12,125) | **Ensemble** | **0.9870** | **0.9928** | **0.9899** | **0.9993** |

Tek bir kaynak içinde de performans neredeyse değişmiyor (F1 0.9899, AUC 0.9993). Bu, modelin **veri kaynağı farkını değil e-posta içeriğini öğrendiğini** gösteriyor. Tablonun tamamı: [`assets/model_comparison_by_source.csv`](assets/model_comparison_by_source.csv).

### Nigerian Fraud

Nigerian Fraud / Normal, aynı TF-IDF + LinearSVC ikili modeli ve validation'da seçilen **0.96** sınıf bazlı eşikle değerlendirildi: **Precision = 0.96, Recall = 0.95, F1 = 0.95** (test, 473 Nigerian e-postası).

<p align="center">
  <img src="assets/threshold_phishing_v2.png" alt="Sınıf bazlı eşik araması: phishing" width="48%">
  <img src="assets/threshold_nigerian_fraud_v2.png" alt="Sınıf bazlı eşik araması: Nigerian fraud" width="48%">
</p>

Bu eşik bir değerlendirme sonucudur. Uygulamada saldırının kendisi ensemble ile tespit edilir; *Nigerian Fraud* türü ise İngilizce anahtar kelime skorundan gelir (bkz. [Mimari](#saldırı-tespiti-ve-saldırı-türü)).

### CEO Fraud / BEC

| Model (validation F1 ile seçildi) | Eşik | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** (val F1 0.512; XGBoost 0.507) | 0.899 | 0.566 | 0.529 | **0.547** | 0.994 | **0.550** |

CEO Fraud, Enron e-postalarının yalnızca **%0.33**'ünü oluşturuyor (234,102 e-postadan 767'si). Bu kadar dengesiz veride ROC-AUC, sayıca çok olan kolay negatif örnekler tarafından belirlenir ve pozitif sınıf zor olsa bile mükemmel görünür (0.994). Bu yüzden burada **esas ölçüt PR-AUC'dir**; 0.550 değeri, yaklaşık 0.003 olan rastgele taban çizgisiyle karşılaştırılarak okunmalıdır.

<p align="center">
  <img src="assets/ceo_threshold_v2.png" alt="CEO fraud eşik analizi (XGBoost, validation)" width="48%">
  <img src="assets/ceo_shap_v2.png" alt="CEO fraud için SHAP özellik önemi" width="48%">
</p>

**Ablasyon (XGBoost, test seti):**

| Özellik seti | F1 | PR-AUC |
|---|---|---|
| Tüm özellikler (34) | 0.541 | 0.586 |
| Graf özellikleri olmadan (17) | 0.548 | 0.587 |
| Anahtar kelime türevleri hariç (27) | 0.512 | 0.464 |

**Bulgular:**
- **Graf özellikleri CEO Fraud sınıflandırmasına katkı sağlamadı — ancak bunun nedeni ölçülmüş bir sonuç değil, veri hazırlama hatasıdır.** Enron CSV dosyasında (`emails.csv`) yalnızca `file` ve `message` sütunları var; bu yüzden NB1'de oluşturulan `sender` alanı tüm Enron e-postaları için boş kaldı. Sonuç olarak 17 graf özelliğinin tamamı **her eğitim örneğinde sıfırdı**. Kaydedilen Random Forest hiçbir graf özelliğinde dallanmıyor (toplam özellik önemleri tam olarak 0.0); ablasyonun ilk iki satırı arasındaki küçük fark yalnızca XGBoost'un rastgele sütun örneklemesinden kaynaklanıyor. Dolayısıyla graf özelliklerinin sınıflandırmaya katkısı **henüz sınanmamıştır**.
- Graf, NB3'te e-posta başlıklarından doğru şekilde kuruldu; bu yüzden **Isolation Forest ile anormal gönderici tespiti ve ağ görselleştirmesi bu hatadan etkilenmedi**. Graf analizinin şu anki değeri bu iki alandadır.
- SHAP'a göre en etkili özellikler **`has_urgency`** ve **`has_secrecy`**. Etiketler örtüşen anahtar kelimelerden türetildiği için (zayıf etiketleme), modelin performansının bir kısmı etiketleme kuralını yansıtır. Anahtar kelime türevi özellikler çıkarıldığında PR-AUC 0.586'dan 0.464'e düşüyor; yani model kuralı yalnızca tekrarlamıyor, ancak sonuçlar bu sınırlılıkla birlikte yorumlanmalıdır.

### İletişim ağı ve anormal göndericiler

- 250,000 Enron e-postası → **44,972 düğüm, 104,531 kenar**.
- Isolation Forest (contamination = %5) **2,249 anormal hesap** işaretliyor.
- Tüm grafik ve görselleştirmelerde gerçek e-posta adresleri anonimleştirilmiştir.

<p align="center"><img src="assets/anomaly_analysis_v2.png" alt="Isolation Forest anomali analizi" width="90%"></p>

---

## Veri Setleri

Ham veri setleri bu repoda **yer almaz**. İndirme talimatları ve beklenen klasör yapısı [`data/README.md`](data/README.md) dosyasındadır.

| Veri seti | Kaynak | Satır | İçerik | Kullanım |
|---|---|---|---|---|
| Enron Email Dataset (`emails.csv`) | [Kaggle](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset) | 517,401 | Gerçek kurumsal e-postalar | Normal sınıf + CEO Fraud + graf analizi |
| Phishing Email Dataset (`phishing_email.csv`) | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | 82,486 | 42,891 phishing / 39,595 normal | Phishing |
| Nazario (`Nazario.csv`) | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | 1,565 | Tamamı phishing | Phishing |
| Nigerian Fraud (`Nigerian_Fraud.csv`) | [Kaggle](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) | 3,332 | Tamamı 419 dolandırıcılığı | Nigerian Fraud |

Phishing, Nazario ve Nigerian Fraud dosyalarının üçü de birçok açık e-posta veri setini bir araya getiren aynı Kaggle koleksiyonundan gelir.

**Lisanslar (Kaggle'da belirtildiği şekliyle):** phishing e-posta koleksiyonu **CC BY-SA 4.0** lisansıyla yayımlanmıştır; Enron veri seti **"Data files © Original Authors"** olarak listelenmiştir. Koleksiyondaki orijinal veri setlerinin kendi kullanım koşulları olabilir.

**Phishing e-posta koleksiyonunun yazarlarının istediği atıf:**
> Al-Subaiey, A., Al-Thani, M., Alam, N. A., Antora, K. F., Khandakar, A., & Zaman, S. A. U. (2024). *Novel Interpretable and Robust Web-based AI Platform for Phishing Email Detection.* arXiv:2405.11619. https://arxiv.org/abs/2405.11619

### İşleme özeti (NB1)
- **Ham → temizlik sonrası:** 604,784 → **319,681** e-posta (temizlik sonrası 20 karakterden kısa metinler ve tekrarlar kaldırıldı).
- **Son dağılım:** Normal 271,598 · Phishing 44,160 · Nigerian Fraud 3,156 · CEO Fraud 767.
- **Etiketler:** `0` = Normal, `1` = Phishing, `2` = Nigerian Fraud, `3` = CEO Fraud.
- **Bölme (stratified %70 / %15 / %15):** Train 223,903 · Validation 47,825 · Test 47,953.
- **18 mühendislik özelliği:** `has_url`, `url_count`, `has_phone`, `has_dollar`, `exclamation_count`, `caps_ratio`, `has_urgency`, `has_secrecy`, `has_wire_transfer`, `has_authority_ref`, `email_count`, `text_length`, `word_count`, `avg_word_length`, `ceo_fraud_keyword_score`, `has_greeting`, `has_closing`, `sentence_count`. CEO Fraud modeli bunların 17'sini (`ceo_fraud_keyword_score`, döngüsel etiketlemeyi önlemek için hariç) ve 17 graf özelliğini kullanır.

### CEO Fraud etiketleri zayıf etiketlerdir
Etiketli CEO Fraud e-postaları içeren hazır bir veri seti kullanılmadı. CEO Fraud sınıfı NB1'de Enron e-postalarından anahtar kelime skoruyla **üretildi** (**zayıf etiketleme / weak labeling**): 26 gövde anahtar kelimesi (ör. *urgent*, *wire transfer*, *confidential*, *do not tell*) ve 1.5× ağırlıklı 11 konu anahtar kelimesi; skor **≥ 4** olduğunda e-posta CEO Fraud olarak etiketlendi. Bu yöntemle **767** örnek elde edildi.

`emails.csv` dosyasında ayrı bir konu sütunu olmadığı için konu alanı boş kaldı. Pratikte skor, gövde anahtar kelimelerini **ham mesaj** üzerinde saydı (başlıklar dahil; yani `Subject:` satırı 1 ağırlıkla sayıldı) ve 1.5× konu ağırlığı hiç uygulanmadı. Bu örnekler doğrulanmış BEC saldırıları değil, anahtar kelime örüntüsüyle CEO Fraud'a *benzeyen* e-postalardır.

<p align="center">
  <img src="assets/eda_overview_v2.png" alt="Veri seti genel görünümü" width="48%">
  <img src="assets/wordclouds_v2.png" alt="Sınıflara göre kelime bulutları" width="48%">
</p>

---

## Kurulum ve Çalıştırma

### 1. Yerel kurulum (Python 3.11)

```bash
git clone https://github.com/Ebrudx/mailguard.git
cd mailguard

python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

> **macOS:** PyTorch'un `+cpu` sürümü macOS için yayımlanmıyor. Kurulumdan önce `requirements.txt` içindeki `torch==2.15.0+cpu` satırını `torch==2.15.0` olarak değiştirin.

### 2. Modeller

Eğitilmiş modeller (~540 MB) **yayımlanmamıştır**: git'te tutulmazlar ve `graph_features.csv` Enron veri setindeki gerçek e-posta adreslerini içerir. Uygulamayı çalıştırmak için modelleri notebook'larla yeniden üretip (bkz. [`data/README.md`](data/README.md)) `./models` klasörüne koyun:

```
models/
├── distilbert_phishing/        # config.json, model.safetensors, tokenizer dosyaları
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

Modelleri kendi Hugging Face model reponuzda tutuyorsanız `HF_MODEL_REPO` değişkenini (repo gizliyse `HF_TOKEN`'ı da) ayarlayın; eksik dosyalar ilk açılışta indirilir.

### 3. Çalıştırma

```bash
python app/app.py
```

Tarayıcıda http://127.0.0.1:7860 adresini açın. Ayarlar (bkz. `.env.example`):

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `MODELS_DIR` | `./models` | Model dosyalarının bulunduğu klasör |
| `HF_MODEL_REPO` | — | Eksik modellerin indirileceği isteğe bağlı Hugging Face model reposu |
| `HF_TOKEN` | — | Yalnızca model reposu gizliyse gerekir |
| `PORT` | `7860` | HTTP portu |

### Docker

```bash
docker build -t mailguard .

# yerel modellerle
docker run -p 7860:7860 -v "$(pwd)/models:/app/models:ro" mailguard

# ya da modelleri kendi Hugging Face model reponuzdan indirerek
docker run -p 7860:7860 -e HF_MODEL_REPO=<kullanici>/<model-repo> -e HF_TOKEN=<okuma-tokeni> mailguard
```

İmaj `gunicorn`'u tek worker ile çalıştırır, böylece modeller yalnızca bir kez yüklenir; konteyner boştayken yaklaşık 0.5 GB, yük altında yaklaşık 0.8 GB bellek kullanır.

### Notebook'ları çalıştırma (Google Colab)

`notebooks/` klasöründeki notebook'lar Google Colab'da (GPU) çalıştırıldı ve orijinal çıktılarını koruyor. Yeniden çalıştırmak için:

1. Ham veri setlerini Google Drive'a yükleyin (bkz. [`data/README.md`](data/README.md)).
2. Colab'da **Secrets** bölümüne `veri_dosyası` (ham veri klasörü) ve `çıktı_dosyası` (çıktı klasörü) ekleyin. NB1, yapılandırma hücresinde sabit Drive yolları kullanır; `SRC_DIR` / `V2_DIR` değerlerini orada düzenleyin.
3. Sırayla çalıştırın: `01` → `02` → `03`. Her notebook çıktılarını bir sonraki için Drive'a kaydeder.
4. `04_api_web_interface.ipynb`, uygulamanın orijinal Colab + ngrok sürümüdür (`NGROK_TOKEN` secret'ı gerekir); `app/` klasörü bunun yerini alır.

Eğitim bağımlılıkları: `pip install -r requirements-dev.txt`.

---

## API Kullanımı

### Tekil analiz
```bash
curl -X POST http://127.0.0.1:7860/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "email_text": "Your account has been suspended. Click here to verify.",
    "sender_email": "noreply@suspicious-domain.example",
    "subject": "URGENT: Account Suspended"
  }'
```

### Örnek yanıt (kısaltılmış)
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

Risk seviyeleri: `GÜVENLİ` < `DÜŞÜK RİSK` < `ORTA RİSK` < `YÜKSEK RİSK` < `KRİTİK TEHDİT`. `attack_type` değeri `Phishing`, `Nigerian Fraud`, `CEO Fraud` veya `null` olabilir.

### Toplu analiz (en fazla 50 e-posta)
```bash
curl -X POST http://127.0.0.1:7860/batch \
  -H "Content-Type: application/json" \
  -d '{"emails": [{"id": "1", "email_text": "..."}, {"id": "2", "email_text": "..."}]}'
```

### Sağlık kontrolü
`GET /health` → `{"status": "ok", "models_loaded": true, "device": "cpu", "thresholds": {...}, ...}`

---

## Test E-Postaları

Her sınıftan İngilizce ve Türkçe daha fazla örnek [`data/sample_emails.csv`](data/sample_emails.csv) dosyasında. Aşağıdaki sonuçlar güncel uygulamayla (CPU) üretildi.

### Phishing (İngilizce)
```
Your account has been suspended. Click here immediately to verify your
credentials: http://secure-login-update.example/verify
Failure to respond within 24 hours will result in permanent account closure.
```
**Sonuç:** genel skor ≈ %100 · KRİTİK TEHDİT · tür *Phishing*

### Nigerian Fraud (İngilizce)
```
I am Dr. John Doe, former Minister of Finance. I have
$45.5 million USD in a dormant fund account. I need a foreign account
beneficiary. You will receive 30% commission for this confidential business.
```
**Sonuç:** saldırı olasılığı ≈ %99.9 · Nigerian anahtar kelime skoru 0.84 · KRİTİK TEHDİT · tür *Nigerian Fraud*

### CEO Fraud (İngilizce)
```
Hi, this is the CEO. I need you to urgently wire $50,000 to our new vendor
account today. This is confidential, do not discuss with anyone.
```
**Sonuç:** genel skor ≈ %46 · ORTA RİSK · tür atanmadı (CEO Fraud olasılığı 0.10, 0.899 eşiğinin altında). Uyarılar: aciliyet, gizlilik, üst yönetici referansı. Bu örnek, aşağıda anlatılan CEO Fraud kısıtlamasını gösterir.

### Phishing (Türkçe)
```
Hesabınız güvenlik ihlali nedeniyle askıya alındı. Şifrenizi sıfırlamak için
buraya tıklayın: http://guvenli-giris.example/dogrula
24 saat içinde işlem yapmazsanız hesabınız kalıcı olarak silinecektir.
```
**Sonuç:** kural tabanlı sistem · genel skor ≈ %67 · YÜKSEK RİSK · tür *Phishing*

### Normal e-posta
```
Hi team, please find attached the meeting agenda for tomorrow's quarterly
review. Let me know if you have any questions.
```
**Sonuç:** genel skor ≈ %0.1 · GÜVENLİ · uyarı yok

---

## Testler

```bash
pip install pytest==9.2.0
pytest
```

Testler API'yi (`/health`, girdi doğrulama, toplu analiz sınırları), dil tespitini, kelime sınırlı uyarıları (ör. *"I left the office"* para transferi uyarısı üretmemeli) ve uygulamadaki özelliklerin eğitimdekilerle aynı olduğunu kapsar. Model dosyası gerektiren testler `models/` yoksa otomatik olarak atlanır; GitHub Actions her push'ta modelsiz testleri çalıştırır.

---

## Bilinen Kısıtlamalar

- **CEO Fraud etiketleri zayıf etiketlerdir.** Doğrulanmış BEC saldırılarından değil, Enron e-postalarına uygulanan bir anahtar kelime kuralından gelirler (bkz. [Veri Setleri](#ceo-fraud-etiketleri-zayıf-etiketlerdir)); raporlanan CEO Fraud metrikleri, ayrılmış verideki bu kuralla uyumu ölçer.
- **CEO Fraud modeli eğitilirken graf özelliklerinin tamamı sıfırdı** (boş gönderici alanı, bkz. [Bulgular](#ceo-fraud--bec)). Enron ağında bulunan göndericiler için uygulama gerçek graf özelliklerini modele verir, ancak model bunları kullanmaz; graf şu anda yalnızca anormal gönderici kontrolünde etkilidir.
- **CEO Fraud modeli gerçek girdide:** eğitim özellikleri başlıklar dahil ham Enron mesajları üzerinden hesaplandı, uygulama ise yalnızca konu + gövde alır. İngilizce örnek CEO Fraud e-postalarında modelin olasılığı 0.03–0.26 arasında kalıyor (eşik 0.899); bu nedenle İngilizce CEO tarzı e-postalar genellikle ensemble tarafından *saldırı* olarak yakalanır ya da şüpheli olarak işaretlenir, ancak nadiren *CEO Fraud* olarak etiketlenir.
- **Türkçe e-postalar eğitilmiş bir modelle değil, kural tabanlı sistemle analiz edilir**; ML modelleri İngilizce veriyle eğitildi. Türkçe'ye özgü karakter içermeyen Türkçe metinler başka bir dil olarak algılanabilir.
- **Nigerian Fraud türü** uygulamada anahtar kelimeye dayalıdır; NB2'deki 0.96 sınıf eşiği yalnızca bir değerlendirme sonucudur.
- **Nigerian Fraud anahtar kelime kuralları geniş kapsamlıdır.** İngilizce Nigerian anahtar kelime skoru oldukça genel kelimeler (ör. *fund*, *transfer*, *million*, *commission*) üzerinde alt dize eşleşmesi kullanır; bu yüzden zararsız finans e-postaları, ML ensemble'ı saldırı tespit etmese bile orta düzeyde genel skor ve *Nigerian Fraud* türü alabilir (ör. *"refund"*, *"fund"* ile eşleşir). Tür şu anda ensemble'ın kararından bağımsız olarak atanır.
- **Türkçe kurallar alt dize eşleşmesi kullanır.** Türkçe kural tabanlı skorda kısa anahtar kelimeler başka kelimelerin içinde de eşleşir (ör. *sırasında* içindeki *sır*, *defter* içindeki *eft*); bu yüzden bazı zararsız Türkçe cümleler *ORTA RİSK* alabilir. Arayüz uyarıları, Türkçe ekler nedeniyle yalnızca anahtar kelimenin başında kelime sınırı arar: bu, *defter* içindeki *eft*'in uyarı üretmesini engeller, ancak *sırasında* içindeki *sır* hâlâ gizlilik uyarısı üretir. Skor henüz kelime sınırı kullanmıyor.
- **Bilinmeyen göndericiler:** Enron ağında olmayan göndericiler için CEO Fraud analizi yalnızca NLP özellikleriyle yapılır ve anomali kontrolü yapılmaz.
- DistilBERT **256 token**'dan uzun e-postaları kırpar.
- CPU'da yanıtlar GPU'ya göre daha yavaştır (bir dizüstü bilgisayar CPU'sunda ısınmadan sonra İngilizce e-posta başına yaklaşık 0.25 sn; model ısınırken ilk istek daha uzun sürer).

## Gelecek Çalışmalar

- CEO Fraud modelini zayıf etiketler yerine **gerçek, etiketli BEC verisiyle** eğitmek ve değerlendirmek.
- NB1'deki gönderici/konu ayrıştırmasını düzeltmek, özellikleri yalnızca e-posta gövdesi üzerinden hesaplamak ve graf özelliklerinin gerçek katkısını ölçmek için **CEO Fraud modelini gerçek graf özellikleriyle yeniden eğitmek**.
- Türkçe e-postalar için bir **ML modeli** eğitmek (ör. Türkçe phishing verisiyle Türkçe veya çok dilli bir transformer).
- Anahtar kelimeye dayalı Nigerian türü tespitini, saldırı türü için bir **ML sınıflandırıcısıyla** değiştirmek.
- Nigerian ve Türkçe anahtar kelime kurallarındaki alt dize eşleşmesini kelime sınırlı eşleşmeyle değiştirmek ve Nigerian türünü yalnızca ensemble saldırı tespit ettiğinde atamak.

---

## Kullanılan Teknolojiler

| Kütüphane | Kullanım |
|---|---|
| `transformers` + `torch` | DistilBERT fine-tuning ve çıkarım |
| `scikit-learn` | TF-IDF, LinearSVC, Random Forest, Isolation Forest, metrikler |
| `xgboost` | CEO Fraud karşılaştırma modeli (NB3) |
| `imbalanced-learn` | SMOTE (NB3) |
| `networkx` / `pyvis` | Enron iletişim ağı ve görselleştirme (NB3) |
| `shap` | Model açıklanabilirliği (NB3) |
| `nltk` | Lemmatization (WordNet) |
| `langdetect` | Dil tespiti |
| `flask` + `flask-cors` + `gunicorn` | REST API ve web sunucusu |
| `huggingface_hub` | Hugging Face model reposundan isteğe bağlı model indirme |
| `pandas` / `numpy` | Veri işleme |
| `matplotlib` / `seaborn` / `wordcloud` | Grafikler (notebook'lar) |

---

## Geliştirici

**Ebru** — Bilgisayar Mühendisliği Bitirme Projesi, Nevşehir Hacı Bektaş Veli Üniversitesi, 2025–2026.

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile yayımlanmıştır. Veri setleri kendi lisanslarına tabidir (bkz. [Veri Setleri](#veri-setleri)).
