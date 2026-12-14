"""Model yükleme ve e-posta analiz mantığı (NB4'ten taşındı).

Model dosyaları ``MODELS_DIR`` ortam değişkenindeki klasörden okunur
(varsayılan ``./models``). Dosyalar yoksa ve ``HF_MODEL_REPO`` tanımlıysa
Hugging Face Hub'dan indirilir.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path

import numpy as np

from .features import (
    FLAG_AUTHORITY_KW, FLAG_SECRECY_KW, FLAG_URGENCY_KW, FLAG_WIRE_KW,
    ceo_keyword_score, clean_text, detect_language, extract_features, match_any, tr_lower,
)

log = logging.getLogger(__name__)

MAX_LEN = 256

REQUIRED_FILES = [
    'tfidf_vectorizer.pkl', 'best_classical_phishing.pkl',
    'ensemble_weights.json', 'optimal_thresholds.json',
    'ceo_fraud_rf.pkl', 'isolation_forest.pkl', 'graph_scaler.pkl',
    'ceo_feature_cols.csv', 'graph_features.csv',
    'distilbert_phishing/config.json',
]

GRAPH_COLS = [
    'in_degree', 'out_degree', 'degree_ratio', 'pagerank',
    'in_degree_centrality', 'out_degree_centrality', 'betweenness',
    'avg_out_weight', 'max_out_weight', 'total_sent',
    'kw_score_total', 'avg_kw_score', 'max_kw_score',
    'one_time_ratio', 'unique_recipients', 'unique_senders', 'total_out_kw'
]

# ── Türkçe anahtar kelimeler (NB4) ────────────────────────────────────────────
TR_PHISHING_KW = [
    'şifre', 'parola', 'pin kodu', 'kart numarası', 'kart bilgi',
    'banka hesab', 'hesabınız', 'hesap bilgi', 'banka bilgi',
    'acil', 'ivediyle', 'hemen tıklayın', 'hemen giriş',
    'doğrulama', 'onaylayın', 'kimliğinizi doğrulayın',
    'ödül kazandınız', 'hediye kazandınız', 'para ödülü', 'çekiliş',
    'askıya alındı', 'bloke edildi', 'engellendi', 'kapatılacak',
    'güncelle', 'güncelleyin', 'bilgilerinizi girin',
    'tc kimlik', 'kimlik numarası', 'kişisel bilgi',
    'bağlantıya tıkla', 'buraya tıkla', 'linke tıkla',
    'ücretsiz', 'bedava', 'kampanya fırsatı',
    'son gün', 'son tarih', 'süre dolmadan',
]

TR_CEO_KW = [
    'acil', 'gizli', 'kimseye söyleme', 'sadece sana söylüyorum',
    'havale', 'eft yap', 'swift', 'iban', 'para gönder', 'transfer et',
    'genel müdür', 'direktör', 'yönetim kurulu', 'başkan',
    'sır olarak tut', 'özel bilgi', 'gizli tut',
    'hemen yap', 'bekletme', 'derhal', 'şu an yap',
    'fatura öde', 'ödeme yap', 'hemen öde',
]

TR_NIGERIAN_KW = [
    'milyar dolar', 'milyon dolar', 'miras', 'servet',
    'banka transferi', 'yabancı fon', 'devlet hesabı',
    'güvenilir ortak', 'komisyon', 'varlık transfer',
    'prens', 'bakan', 'general', 'yardımınıza ihtiyacım var',
]

EN_NIGERIAN_KW = [
    'million', 'inheritance', 'fund', 'commission', 'transfer',
    'prince', 'minister', 'next of kin', 'beneficiary', 'deceased',
    'diplomat', 'consignment', 'foreign account', 'percentage',
    'confidential business', 'God bless', 'risk-free',
]

TR_URGENCY_KW = ['acil', 'ivediyle', 'hemen', 'derhal', 'bekletme']
TR_SECRECY_KW = ['gizli', 'kimseye söyleme', 'sır', 'özel bilgi']
TR_WIRE_KW = ['havale', 'eft', 'swift', 'iban', 'transfer']
TR_AUTHORITY_KW = ['genel müdür', 'direktör', 'başkan', 'yönetim kurulu', 'ceo']

NIGERIAN_TYPE_TH = 0.50  # Nigerian anahtar kelime skoru bu değeri geçerse tür "Nigerian Fraud"

REC_MAP = {
    'KRİTİK TEHDİT': 'Bu e-postayı AÇMAYIN! Bağlantılara tıklamayın, IT departmanına derhal bildirin.',
    'YÜKSEK RİSK'  : 'Bu e-postayı AÇMAYIN veya linklere tıklamayın. IT güvenlik ekibinize bildirin.',
    'ORTA RİSK'    : 'Şüpheli e-posta. Göndericinin kimliğini doğrulayın, IT departmanını bilgilendirin.',
    'DÜŞÜK RİSK'   : 'Düşük risk. Dikkatli olmak tavsiye edilir.',
    'GÜVENLİ'      : 'E-posta güvenli görünüyor. Yine de şüpheli bağlantılara dikkat edin.',
}
REC_MAP_TR = {**REC_MAP, 'DÜŞÜK RİSK': 'Düşük risk. Dikkatli olmak tavsiye edilir, şüpheli linklere tıklamayın.'}


def overall_level(score: float) -> str:
    return ('KRİTİK TEHDİT' if score >= 0.85 else 'YÜKSEK RİSK' if score >= 0.65
            else 'ORTA RİSK' if score >= 0.40 else 'DÜŞÜK RİSK' if score >= 0.20 else 'GÜVENLİ')


def nigerian_level(p: float) -> str:
    return 'YÜKSEK RİSK' if p >= 0.50 else 'ORTA RİSK' if p >= 0.25 else 'DÜŞÜK RİSK'


def ceo_level(p: float) -> str:
    return 'YÜKSEK RİSK' if p >= 0.80 else 'ORTA RİSK' if p >= 0.50 else 'DÜŞÜK RİSK'


def attack_type(nig_prob: float, ceo_label: int, ph_label: int):
    """Saldırı türü etiketi. Nigerian türü anahtar kelime skoruyla belirlenir."""
    if nig_prob >= NIGERIAN_TYPE_TH:
        return 'Nigerian Fraud'
    if ceo_label:
        return 'CEO Fraud'
    if ph_label:
        return 'Phishing'
    return None


def build_flags(text: str, lang: str, *, url_count: int, caps_ratio: float, exc_count: int,
                ph_score: int = 0, nig_score: int = 0, anomaly: bool = False) -> list[str]:
    """Arayüzde gösterilen uyarılar (kelime sınırlı eşleşme)."""
    if lang == 'tr':
        lists = (TR_URGENCY_KW, TR_SECRECY_KW, TR_WIRE_KW, TR_AUTHORITY_KW)
    else:
        lists = (FLAG_URGENCY_KW, FLAG_SECRECY_KW, FLAG_WIRE_KW, FLAG_AUTHORITY_KW)
    urg, sec, wire, auth = (match_any(text, kws, lang) for kws in lists)

    flags = []
    if urg:               flags.append('Aciliyet ifadesi tespit edildi')
    if sec:               flags.append('Gizlilik talebi tespit edildi')
    if wire:              flags.append('Para transferi isteği tespit edildi')
    if auth:              flags.append('Üst yönetici referansı kullanılmış')
    if url_count > 2:     flags.append(f'{url_count} şüpheli URL bulundu')
    if caps_ratio > 0.30: flags.append('Aşırı büyük harf kullanımı')
    if exc_count > 3:     flags.append('Aşırı ünlem işareti')
    if lang == 'tr':
        if ph_score >= 2: flags.append(f'Türkçe phishing kalıpları tespit edildi ({ph_score} adet)')
        if nig_score >= 1: flags.append('Nijeryalı dolandırıcılık kalıpları tespit edildi')
    elif nig_score >= 2:
        flags.append('Nijeryalı dolandırıcılık kalıpları tespit edildi')
    if anomaly:           flags.append('Gönderici ağda anomalı davranış sergiliyor')
    return flags


def ensure_models(models_dir: Path, hf_repo: str | None) -> None:
    missing = [f for f in REQUIRED_FILES if not (models_dir / f).exists()]
    if not missing:
        return
    if not hf_repo:
        raise FileNotFoundError(
            f'{models_dir} içinde eksik model dosyaları: {missing}. '
            'Dosyaları bu klasöre koyun ya da HF_MODEL_REPO ortam değişkenini ayarlayın.')
    log.info('Modeller Hugging Face Hub\'dan indiriliyor: %s', hf_repo)
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=hf_repo, local_dir=str(models_dir))
    still_missing = [f for f in REQUIRED_FILES if not (models_dir / f).exists()]
    if still_missing:
        raise FileNotFoundError(f'{hf_repo} indirildi ama eksik dosyalar var: {still_missing}')


class Predictor:
    def __init__(self, models_dir: str | os.PathLike | None = None, hf_repo: str | None = None):
        self.models_dir = Path(models_dir or os.environ.get('MODELS_DIR', 'models'))
        self.hf_repo = hf_repo if hf_repo is not None else (os.environ.get('HF_MODEL_REPO') or None)
        self.loaded = False

    def load(self) -> 'Predictor':
        import joblib
        import pandas as pd
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        ensure_models(self.models_dir, self.hf_repo)
        md = self.models_dir
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.tfidf = joblib.load(md / 'tfidf_vectorizer.pkl')
        self.lr_model = joblib.load(md / 'best_classical_phishing.pkl')

        bert_dir = md / 'distilbert_phishing'
        self.tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        self.bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(self.device)
        self.bert.eval()

        with open(md / 'ensemble_weights.json', encoding='utf-8') as f:
            w = json.load(f)
        self.bert_w, self.lr_w = float(w['bert']), float(w['lr'])

        with open(md / 'optimal_thresholds.json', encoding='utf-8') as f:
            self.thresholds = json.load(f)
        self.phishing_th = float(self.thresholds['phishing'])
        self.ceo_th = float(self.thresholds['ceo_fraud'])

        self.ceo_clf = joblib.load(md / 'ceo_fraud_rf.pkl')
        self.iso_forest = joblib.load(md / 'isolation_forest.pkl')
        self.graph_scaler = joblib.load(md / 'graph_scaler.pkl')
        self.graph_df = pd.read_csv(md / 'graph_features.csv').set_index('email')
        self.feature_cols = pd.read_csv(md / 'ceo_feature_cols.csv', header=None).iloc[:, 0].tolist()

        self.loaded = True
        log.info('Modeller yüklendi | cihaz=%s | graf=%d hesap | %d CEO özelliği',
                 self.device, len(self.graph_df), len(self.feature_cols))
        return self

    def info(self) -> dict:
        if not self.loaded:
            return {'models_loaded': False}
        return {'models_loaded': True, 'device': self.device,
                'bert_w': self.bert_w, 'lr_w': self.lr_w,
                'thresholds': {'phishing': self.phishing_th, 'ceo_fraud': self.ceo_th}}

    # ── Gönderici graf özellikleri ve anomali ────────────────────────────────
    def _sender_graph(self, sender_email: str):
        sender_known = bool(sender_email and sender_email in self.graph_df.index)
        if sender_known:
            row = self.graph_df.loc[sender_email]
            gf = {c: float(row[c]) if c in self.graph_df.columns else 0.0 for c in GRAPH_COLS}
        else:
            gf = {c: 0.0 for c in GRAPH_COLS}
        return sender_known, gf

    def _anomaly(self, sender_known: bool, gf: dict):
        """Isolation Forest yalnızca ağda kayıtlı göndericiler için çalışır."""
        if not sender_known:
            return False, 0.0
        gsc = self.graph_scaler.transform(np.array([[gf[c] for c in GRAPH_COLS]]))
        return bool(self.iso_forest.predict(gsc)[0] == -1), float(self.iso_forest.decision_function(gsc)[0])

    # ── İngilizce ML akışı ────────────────────────────────────────────────────
    def predict_phishing(self, email_text: str) -> dict:
        torch = self.torch
        cleaned = clean_text(email_text)
        lr_prob = self.lr_model.predict_proba(self.tfidf.transform([cleaned]))[0]
        enc = self.tokenizer(cleaned, truncation=True, padding=True,
                             max_length=MAX_LEN, return_tensors='pt')
        with torch.no_grad():
            logits = self.bert(**{k: v.to(self.device) for k, v in enc.items()}).logits
            bp = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()[0]
        prob = float(self.bert_w * bp[1] + self.lr_w * lr_prob[1])
        return {
            'phishing_probability': round(prob, 4),
            'label'               : int(prob >= self.phishing_th),
            'risk_level'          : ('YÜKSEK RİSK' if prob >= 0.85 else
                                     'ORTA RİSK'   if prob >= 0.60 else
                                     'DÜŞÜK RİSK'  if prob >= 0.40 else 'NORMAL'),
        }

    def predict_ceo_fraud(self, nlp: dict, sender_email: str = '') -> dict:
        sender_known, gf = self._sender_graph(sender_email)
        merged = {**nlp, **gf}
        X = np.array([[merged.get(c, 0) for c in self.feature_cols]], dtype=float)
        prob = float(self.ceo_clf.predict_proba(X)[0][1])
        anomaly, ascore = self._anomaly(sender_known, gf)
        return {
            'ceo_fraud_probability': round(prob, 4),
            'label'                : int(prob >= self.ceo_th),
            'is_anomalous_sender'  : anomaly,
            'anomaly_score'        : round(ascore, 4),
            'sender_in_network'    : sender_known,
            'risk_level'           : ceo_level(prob),
        }

    # ── Türkçe kural tabanlı sistem ───────────────────────────────────────────
    def score_turkish(self, text: str, sender_email: str = '') -> dict:
        t = tr_lower(text)
        ph_score  = sum(1 for kw in TR_PHISHING_KW if kw in t)
        ceo_score = sum(1 for kw in TR_CEO_KW if kw in t)
        nig_score = sum(1 for kw in TR_NIGERIAN_KW if kw in t)
        url_count = len(re.findall(r'http\S+|www\.\S+', t))
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        exc_count = text.count('!')
        has_url  = int(bool(re.search(r'http|www\.', t)))
        has_urg  = int(any(k in t for k in TR_URGENCY_KW))
        has_sec  = int(any(k in t for k in TR_SECRECY_KW))
        has_wire = int(any(k in t for k in TR_WIRE_KW))
        has_auth = int(any(k in t for k in TR_AUTHORITY_KW))

        ph_prob  = min(ph_score * 0.14 + has_url * 0.10 + (url_count > 2) * 0.10
                       + has_urg * 0.12 + caps_ratio * 0.50 + exc_count * 0.03, 1.0)
        ceo_prob = min(ceo_score * 0.18 + has_sec * 0.22 + has_wire * 0.25
                       + has_auth * 0.15 + has_urg * 0.10, 1.0)
        nig_prob = min(nig_score * 0.22, 1.0)

        # İngilizce akışla aynı: Nigerian skoru phishing skorunu düşürmez, yalnızca
        # saldırı türünü belirler (attack_type).

        sender_known, gf = self._sender_graph(sender_email)
        anomaly, ascore = self._anomaly(sender_known, gf)

        overall = max(ph_prob, ceo_prob * 0.9, nig_prob * 0.85)
        if anomaly:
            overall = min(1.0, overall + 0.10)

        flags = build_flags(text, 'tr', url_count=url_count, caps_ratio=caps_ratio,
                            exc_count=exc_count, ph_score=ph_score, nig_score=nig_score,
                            anomaly=anomaly)
        level = overall_level(overall)
        ph_label, ceo_label = int(ph_prob >= 0.5), int(ceo_prob >= 0.5)
        words = text.split()

        return {
            'overall_threat_score'   : round(overall, 4),
            'overall_risk_level'     : level,
            'attack_type'            : attack_type(nig_prob, ceo_label, ph_label),
            'language'               : 'tr',
            'phishing_analysis'      : {'phishing_probability': round(ph_prob, 4),
                                        'label': ph_label,
                                        'risk_level': ('YÜKSEK RİSK' if ph_prob >= 0.85 else
                                                       'ORTA RİSK' if ph_prob >= 0.60 else 'DÜŞÜK RİSK')},
            'ceo_fraud_analysis'     : {'ceo_fraud_probability': round(ceo_prob, 4),
                                        'label': ceo_label,
                                        'is_anomalous_sender': anomaly,
                                        'anomaly_score': round(ascore, 4),
                                        'sender_in_network': sender_known,
                                        'risk_level': ceo_level(ceo_prob)},
            'nigerian_fraud_analysis': {'probability': round(nig_prob, 4),
                                        'risk_level': nigerian_level(nig_prob)},
            'nlp_features'           : {'has_url': has_url, 'url_count': url_count,
                                        'has_phone': 0, 'has_dollar': int('$' in text or '€' in text),
                                        'exclamation_count': exc_count, 'caps_ratio': caps_ratio,
                                        'has_urgency': has_urg, 'has_secrecy': has_sec,
                                        'has_wire_transfer': has_wire, 'has_authority_ref': has_auth,
                                        'email_count': len(re.findall(r'[\w.+-]+@[\w-]+\.[\w.]+', text)),
                                        'text_length': len(text), 'word_count': len(words),
                                        'avg_word_length': float(np.mean([len(w) for w in words])) if words else 0,
                                        'ceo_fraud_keyword_score': ceo_score},
            'detected_flags'         : flags,
            'recommendation'         : REC_MAP_TR[level],
        }

    # ── Ana analiz fonksiyonu ─────────────────────────────────────────────────
    def full_analysis(self, email_text: str, sender_email: str = '', subject: str = '') -> dict:
        if not self.loaded:
            raise RuntimeError('Modeller yüklenmedi')
        sender_email = sender_email or ''
        full = f'{subject} {email_text}' if subject else email_text
        lang = detect_language(full)

        if lang == 'tr':
            return self.score_turkish(full, sender_email)

        ph = self.predict_phishing(full)
        nlp = extract_features(full, ceo_keyword_score(email_text, subject))
        ceo = self.predict_ceo_fraud(nlp, sender_email)

        # İngilizce Nigerian Fraud anahtar kelime skoru: yalnızca saldırı TÜRÜNÜ belirler,
        # phishing (saldırı) olasılığını düşürmez.
        t_lower = full.lower()
        nig_score_en = sum(1 for kw in EN_NIGERIAN_KW if kw in t_lower)
        nig_prob_en = min(nig_score_en * 0.12, 1.0)

        score = max(ph['phishing_probability'],
                    ceo['ceo_fraud_probability'] * 0.9,
                    nig_prob_en * 0.85)
        if ceo['is_anomalous_sender']:
            score = min(1.0, score + 0.10)

        flags = build_flags(full, 'en', url_count=nlp['url_count'], caps_ratio=nlp['caps_ratio'],
                            exc_count=nlp['exclamation_count'], nig_score=nig_score_en,
                            anomaly=ceo['is_anomalous_sender'])
        level = overall_level(score)

        return {
            'overall_threat_score'   : round(score, 4),
            'overall_risk_level'     : level,
            'attack_type'            : attack_type(nig_prob_en, ceo['label'], ph['label']),
            'language'               : lang,
            'phishing_analysis'      : ph,
            'ceo_fraud_analysis'     : ceo,
            'nigerian_fraud_analysis': {'probability': round(nig_prob_en, 4),
                                        'risk_level': nigerian_level(nig_prob_en)},
            'nlp_features'           : nlp,
            'detected_flags'         : flags,
            'recommendation'         : REC_MAP[level],
        }


_predictor: Predictor | None = None
_lock = threading.Lock()


def get_predictor() -> Predictor:
    """Süreç başına tek Predictor; ilk çağrıda modelleri yükler."""
    global _predictor
    with _lock:
        if _predictor is None:
            _predictor = Predictor().load()
        return _predictor
