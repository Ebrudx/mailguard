"""Model gerektirmeyen özellik, dil ve uyarı testleri."""
import pytest

from app.features import (
    ceo_keyword_score, clean_text, detect_language, extract_features, match_any, tr_lower,
)
from app.predictor import GRAPH_COLS, build_flags

EXPECTED_FEATURES = [  # NB1 extract_features sırası
    'has_url', 'url_count', 'has_phone', 'has_dollar', 'exclamation_count', 'caps_ratio',
    'has_urgency', 'has_secrecy', 'has_wire_transfer', 'has_authority_ref', 'email_count',
    'text_length', 'word_count', 'avg_word_length', 'ceo_fraud_keyword_score',
    'has_greeting', 'has_closing', 'sentence_count',
]


# ── Dil tespiti ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize('text', [
    'Hesabınız güvenlik ihlali nedeniyle askıya alındı. Şifrenizi sıfırlayın.',
    'Merhaba, yarınki toplantıya katılabilir misin?',
    'Ödeme',  # tek kelime: Türkçe karakter kuralı
])
def test_detects_turkish(text):
    assert detect_language(text) == 'tr'


@pytest.mark.parametrize('text', [
    'Your account has been suspended. Click here immediately to verify your credentials.',
    "Hi team, please find attached the meeting agenda for tomorrow's quarterly review.",
])
def test_detects_english(text):
    assert detect_language(text) == 'en'


def test_language_detection_is_deterministic():
    text = 'Please send the report by Friday.'
    assert len({detect_language(text) for _ in range(10)}) == 1


# ── Arayüz uyarıları ──────────────────────────────────────────────────────────
def _flags(text, lang='en'):
    return build_flags(text, lang, url_count=0, caps_ratio=0.0, exc_count=0)


def test_left_the_office_has_no_wire_transfer_flag():
    flags = _flags('I left the office early today.')
    assert 'Para transferi isteği tespit edildi' not in flags


def test_keyboard_has_no_authority_flag():
    assert 'Üst yönetici referansı kullanılmış' not in _flags('My keyboard is broken.')


def test_real_keywords_still_flag():
    flags = _flags('This is the CEO. I urgently need a wire transfer, keep it confidential.')
    assert 'Para transferi isteği tespit edildi' in flags
    assert 'Üst yönetici referansı kullanılmış' in flags
    assert 'Aciliyet ifadesi tespit edildi' in flags  # 'urgently'
    assert 'Gizlilik talebi tespit edildi' in flags


def test_turkish_flags_allow_suffixes_and_dotted_i():
    flags = _flags('ACİL: bu bilgi gizlidir, hemen havale yapın.', 'tr')
    assert 'Aciliyet ifadesi tespit edildi' in flags
    assert 'Gizlilik talebi tespit edildi' in flags
    assert 'Para transferi isteği tespit edildi' in flags


def test_match_any_word_boundaries():
    assert not match_any('left', ['eft'])
    assert match_any('Send via EFT today', ['eft'])


# ── Modele giden özellikler (eğitimle aynı kalmalı) ───────────────────────────
def test_extract_features_matches_training_schema():
    f = extract_features('hello')
    assert list(f) == EXPECTED_FEATURES


def test_model_features_keep_substring_matching():
    # Eğitimdeki gibi alt dize eşleşmesi: 'left' içindeki 'eft' özelliği tetikler
    f = extract_features('I left the office')
    assert f['has_wire_transfer'] == 1


def test_extract_features_nb1_keywords():
    assert extract_features('please keep this between us')['has_secrecy'] == 1
    assert extract_features('we need to transfer funds today')['has_wire_transfer'] == 1


def test_ceo_feature_cols_are_produced():
    from tests.conftest import MODELS_DIR
    path = MODELS_DIR / 'ceo_feature_cols.csv'
    if not path.exists():
        pytest.skip('ceo_feature_cols.csv yok')
    cols = path.read_text(encoding='utf-8').split()
    available = set(extract_features('x')) | set(GRAPH_COLS)
    assert set(cols) <= available


def test_ceo_keyword_score_weights_subject():
    assert ceo_keyword_score('urgent wire transfer', '') == 2
    assert ceo_keyword_score('', 'urgent') == 1.5


# ── Metin temizleme (NB1 clean_email_text) ────────────────────────────────────
def test_clean_text_matches_training_preprocessing():
    out = clean_text('Subject: hi\nCall +1 (800) 555-0199 or visit http://x.io, mail a@b.com')
    assert 'subject' not in out
    assert 'phone' in out.split() and 'url' in out.split() and 'email' in out.split()


def test_clean_text_keeps_turkish_characters():
    assert 'şifrenizi' in clean_text('Şifrenizi güncelleyin')


def test_tr_lower():
    assert tr_lower('ACİL IŞIK') == 'acil ışık'
