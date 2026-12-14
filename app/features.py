"""Metin ön işleme, dil tespiti ve özellik çıkarma.

Bu modüldeki model girdileri (``clean_text``, ``extract_features``,
``ceo_keyword_score``) eğitim notebook'larıyla birebir aynı tutulmalıdır;
aksi halde eğitim/sunum farkı (train/serve skew) oluşur. Arayüzde gösterilen
uyarılar ise ayrı olarak, kelime sınırlı düzenli ifadelerle hesaplanır
(``match_any``) ve modele giden özellikleri etkilemez.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

# ── Dil tespiti ───────────────────────────────────────────────────────────────
TURKISH_CHARS = re.compile(r'[çğıöşüÇĞİÖŞÜ]')


def detect_language(text: str) -> str:
    """'tr', 'en' veya langdetect'in döndürdüğü başka bir ISO kodu.

    Türkçe'ye özgü karakter içeren metinler doğrudan 'tr' kabul edilir.
    langdetect deterministik çalışsın diye ``DetectorFactory.seed = 0``.
    """
    if TURKISH_CHARS.search(text or ''):
        return 'tr'
    from langdetect import DetectorFactory, LangDetectException, detect
    DetectorFactory.seed = 0
    try:
        return detect(text[:500])
    except LangDetectException:
        return 'en'


def tr_lower(text: str) -> str:
    """Türkçe'ye uygun küçük harf: 'İ'→'i', 'I'→'ı'.

    Python'da 'İ'.lower() 'i̇' (i + birleşik nokta) verir ve 'ACİL' metni
    'acil' anahtar kelimesiyle eşleşmez. Yalnızca Türkçe akışta kullanılır.
    """
    return text.replace('İ', 'i').replace('I', 'ı').lower()


# ── Phishing modeli girdisi (NB1 clean_email_text ile BİREBİR aynı) ───────────
# TF-IDF ve DistilBERT, NB1'de bu fonksiyonla üretilen 'text_clean' sütunuyla
# eğitildi (NB2). Fonksiyon değiştirilirse modeller yeniden eğitilmelidir.
@lru_cache(maxsize=1)
def _lemmatizer():
    import nltk
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
    from nltk.stem import WordNetLemmatizer
    return WordNetLemmatizer()


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ''
    lemmatizer = _lemmatizer()
    # E-posta başlıkları
    text = re.sub(
        r'^(From|To|Subject|Date|Cc|Bcc|Message-ID|Content-Type|'
        r'MIME-Version|X-[\w-]+|Return-Path|Received):.*$',
        '', text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r'<[^>]+>', ' ', text)                           # HTML
    text = re.sub(r'http\S+|www\.\S+', ' URL ', text)             # URL
    text = re.sub(r'[\w.+-]+@[\w-]+\.[\w.]+', ' EMAIL ', text)    # E-posta
    text = re.sub(r'\+?\d[\d\s\-().]{7,}\d', ' PHONE ', text)     # Telefon
    # Türkçe karakterler korunur (NB1 ile aynı)
    text = re.sub(r'[^a-zA-ZğüşıöçĞÜŞİÖÇ0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    tokens = [lemmatizer.lemmatize(t) for t in text.split() if len(t) > 2]
    return ' '.join(tokens)


# ── CEO Fraud anahtar kelime skoru (NB1 ceo_score_improved ile aynı) ──────────
CEO_KW_BODY = [
    'urgent', 'wire transfer', 'confidential', 'act now', 'immediately',
    'secret', 'personal favor', 'do not tell', 'swift', 'iban',
    'bank account', 'fund transfer', 'acquisition', 'sensitive', 'asap',
    'do not forward', 'keep this between', 'surprise', 'board approval',
    'payment request', 'invoice', 'approve this', 'authorize',
    'make it happen', 'keep quiet', 'private matter'
]

CEO_KW_SUBJECT = [
    'urgent', 'confidential', 'private', 'secret', 'wire', 'transfer',
    'payment', 'invoice', 'approval needed', 'action required', 'asap'
]


def ceo_keyword_score(body: str, subject: str = '') -> float:
    body_text = str(body).lower()
    subj_text = str(subject).lower()
    body_score = sum(1 for kw in CEO_KW_BODY if kw in body_text)
    subj_score = sum(1.5 for kw in CEO_KW_SUBJECT if kw in subj_text)  # 1.5x ağırlık
    return body_score + subj_score


# ── NLP özellikleri (NB1 extract_features ile BİREBİR aynı) ───────────────────
# Anahtar kelime listeleri NB1'den olduğu gibi alınmıştır. 'genel mür'
# ("genel mür") NB1'deki yazım hatasıdır; model bu haliyle eğitildiği için
# burada da korunur.
URGENCY_KW = ['urgent', 'immediately', 'asap', 'act now', 'deadline', 'acil', 'derhal']
SECRECY_KW = ['confidential', 'secret', 'do not tell', 'private', 'keep this', 'gizli']
WIRE_KW = ['wire transfer', 'swift', 'iban', 'bank account', 'transfer funds', 'havale', 'eft']
AUTHORITY_KW = ['ceo', 'president', 'director', 'executive', 'board', 'genel mür', 'direktör']


def extract_features(text: str, ceo_fraud_score: float = 0) -> dict:
    text = str(text)
    t = text.lower()
    words = text.split()
    sentences = re.split(r'[.!?]+', text)

    return {
        'has_url'              : int(bool(re.search(r'http|www\.', t))),
        'url_count'            : len(re.findall(r'http\S+|www\.\S+', t)),
        'has_phone'            : int(bool(re.search(r'\+?\d[\d\s\-().]{7,}\d', text))),
        'has_dollar'           : int('$' in text or 'usd' in t or '€' in text),
        'exclamation_count'    : text.count('!'),
        'caps_ratio'           : sum(1 for c in text if c.isupper()) / max(len(text), 1),
        'has_urgency'          : int(any(k in t for k in URGENCY_KW)),
        'has_secrecy'          : int(any(k in t for k in SECRECY_KW)),
        'has_wire_transfer'    : int(any(k in t for k in WIRE_KW)),
        'has_authority_ref'    : int(any(k in t for k in AUTHORITY_KW)),
        'email_count'          : len(re.findall(r'[\w.+-]+@[\w-]+\.[\w.]+', text)),
        'text_length'          : len(text),
        'word_count'           : len(words),
        'avg_word_length'      : float(np.mean([len(w) for w in words])) if words else 0,
        'ceo_fraud_keyword_score': ceo_fraud_score,
        'has_greeting'         : int(any(k in t[:100] for k in ['dear', 'hello', 'hi ', 'merhaba', 'sayın'])),
        'has_closing'          : int(any(k in t[-200:] for k in ['regards', 'sincerely', 'best', 'saygılarımla', 'teşekkürler'])),
        'sentence_count'       : max(len([s for s in sentences if s.strip()]), 1),
    }


# ── Arayüz uyarıları için kelime sınırlı eşleşme ──────────────────────────────
# Yalnızca detected_flags için kullanılır; modele giden özellikleri değiştirmez.
# İngilizce: kelimenin iki yanında sınır, yaygın ekler (s/es/ly) serbest
#   ('left' içindeki 'eft', 'keyboard' içindeki 'board' eşleşmez; 'urgently' eşleşir).
# Türkçe: yalnızca sol sınır; sondan eklemeli yapı nedeniyle ekler serbest
#   ('gizlidir' eşleşir, 'sırasında' içindeki 'sır' de eşleşir).
FLAG_URGENCY_KW = URGENCY_KW
FLAG_SECRECY_KW = SECRECY_KW
FLAG_WIRE_KW = WIRE_KW
FLAG_AUTHORITY_KW = ['ceo', 'president', 'director', 'executive', 'board', 'genel müdür', 'direktör']


@lru_cache(maxsize=None)
def _word_pattern(keyword: str, lang: str) -> re.Pattern:
    kw = re.escape(keyword.lower())
    if lang == 'tr':
        return re.compile(rf'(?<!\w){kw}')
    return re.compile(rf'(?<!\w){kw}(?:s|es|ly)?(?!\w)')


def match_any(text: str, keywords, lang: str = 'en') -> bool:
    t = tr_lower(text) if lang == 'tr' else text.lower()
    return any(_word_pattern(k, lang).search(t) for k in keywords)
