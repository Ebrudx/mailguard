"""API uç noktaları."""
import pytest

from tests.conftest import requires_models

PHISHING_EN = ('Your account has been suspended. Click here immediately to verify your '
               'credentials: http://secure-login-update.xyz/verify')
NIGERIAN_EN = ('I am Dr. Emmanuel Okafor, former Minister of Finance of Nigeria. I have '
               '$45.5 million USD in a dormant fund account. I need a foreign account '
               'beneficiary. You will receive 30% commission for this confidential business.')
NORMAL_EN = ("Hi team, please find attached the meeting agenda for tomorrow's quarterly "
             'review. Let me know if you have any questions.')


# ── Modelsiz testler ──────────────────────────────────────────────────────────
def test_health_returns_200_without_models(client_no_models):
    r = client_no_models.get('/health')
    assert r.status_code == 200
    assert r.get_json()['status'] == 'ok'
    assert r.get_json()['models_loaded'] is False


def test_index_serves_html(client_no_models):
    r = client_no_models.get('/')
    assert r.status_code == 200
    assert 'Türkçe (kural tabanlı)' in r.get_data(as_text=True)


@pytest.mark.parametrize('payload', [
    {'email_text': ''},
    {'email_text': '   '},
    {'subject': 'konu var, metin yok'},
    {},
])
def test_analyze_empty_input_returns_400(client_no_models, payload):
    r = client_no_models.post('/analyze', json=payload)
    assert r.status_code == 400
    assert 'error' in r.get_json()


def test_analyze_non_json_returns_400(client_no_models):
    r = client_no_models.post('/analyze', data='düz metin', content_type='text/plain')
    assert r.status_code == 400


def test_analyze_without_models_returns_503(client_no_models):
    r = client_no_models.post('/analyze', json={'email_text': 'hello'})
    assert r.status_code == 503


@pytest.mark.parametrize('emails', [[], [{'email_text': 'x'}] * 51])
def test_batch_size_limits(client_no_models, emails):
    r = client_no_models.post('/batch', json={'emails': emails})
    assert r.status_code == 400


# ── Model gerektiren testler ──────────────────────────────────────────────────
@requires_models
def test_health_reports_loaded_models(client):
    d = client.get('/health').get_json()
    assert d['models_loaded'] is True
    assert d['thresholds'] == {'phishing': 0.5, 'ceo_fraud': 0.899}
    assert (d['bert_w'], d['lr_w']) == (0.35, 0.65)


@requires_models
def test_phishing_email_is_critical(client):
    d = client.post('/analyze', json={'email_text': PHISHING_EN}).get_json()
    assert d['language'] == 'en'
    assert d['phishing_analysis']['label'] == 1
    assert d['overall_risk_level'] == 'KRİTİK TEHDİT'
    assert d['attack_type'] == 'Phishing'


@requires_models
def test_nigerian_email_keeps_phishing_score(client):
    d = client.post('/analyze', json={'email_text': NIGERIAN_EN}).get_json()
    assert d['attack_type'] == 'Nigerian Fraud'
    assert d['nigerian_fraud_analysis']['probability'] >= 0.5
    # Override kaldırıldı: phishing olasılığı düşürülmez
    assert d['phishing_analysis']['phishing_probability'] > 0.5
    assert d['overall_threat_score'] >= d['phishing_analysis']['phishing_probability']


@requires_models
def test_normal_email_is_safe(client):
    d = client.post('/analyze', json={'email_text': NORMAL_EN}).get_json()
    assert d['overall_risk_level'] == 'GÜVENLİ'
    assert d['attack_type'] is None
    assert d['detected_flags'] == []


@requires_models
def test_turkish_email_uses_rule_based_flow(client):
    d = client.post('/analyze', json={
        'email_text': 'ACİL! Banka hesabınız askıya alındı. Şifrenizi güncelleyin, buraya tıklayın.',
    }).get_json()
    assert d['language'] == 'tr'
    assert 'Aciliyet ifadesi tespit edildi' in d['detected_flags']  # 'ACİL' → 'acil'
    assert d['overall_risk_level'] == 'KRİTİK TEHDİT'


@requires_models
def test_unknown_sender_skips_anomaly_check(client):
    d = client.post('/analyze', json={'email_text': NORMAL_EN,
                                      'sender_email': 'nobody@example.com'}).get_json()
    ceo = d['ceo_fraud_analysis']
    assert ceo['sender_in_network'] is False
    assert ceo['is_anomalous_sender'] is False
    assert ceo['anomaly_score'] == 0.0


@requires_models
def test_batch_returns_ids(client):
    r = client.post('/batch', json={'emails': [
        {'id': 'a', 'email_text': NORMAL_EN}, {'id': 'b', 'email_text': PHISHING_EN}]})
    d = r.get_json()
    assert r.status_code == 200 and d['count'] == 2
    assert [x['id'] for x in d['results']] == ['a', 'b']
