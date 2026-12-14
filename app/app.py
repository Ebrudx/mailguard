"""MailGuard Flask uygulaması.

Yerel çalıştırma:   python app/app.py
Üretim (Docker):    gunicorn "app.app:create_app()"
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

if __package__ in (None, ''):  # `python app/app.py` ile doğrudan çalıştırma
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from app.predictor import Predictor, get_predictor

log = logging.getLogger('mailguard')
TEMPLATE = Path(__file__).resolve().parent / 'templates' / 'index.html'
MAX_BATCH = 50


def create_app(predictor: Predictor | None = None, load_models: bool = True) -> Flask:
    app = Flask(__name__)
    CORS(app)
    html_page = TEMPLATE.read_text(encoding='utf-8')
    state = {'predictor': predictor, 'error': None}

    if state['predictor'] is None and load_models:
        try:
            state['predictor'] = get_predictor()
        except Exception as e:  # modeller yoksa uygulama yine açılır; /analyze 503 döner
            state['error'] = str(e)
            log.error('Modeller yüklenemedi: %s', e)

    def ready_predictor():
        p = state['predictor']
        return p if p is not None and p.loaded else None

    @app.route('/')
    def index():
        # Jinja2 kullanılmıyor: sayfa olduğu gibi döndürülür
        return Response(html_page, mimetype='text/html')

    @app.route('/health')
    def health():
        p = ready_predictor()
        body = {'status': 'ok', **(p.info() if p else {'models_loaded': False})}
        if state['error']:
            body['error'] = state['error']
        return jsonify(body)

    @app.route('/analyze', methods=['POST'])
    def analyze():
        d = request.get_json(silent=True)
        if not d or not str(d.get('email_text', '')).strip():
            return jsonify({'error': 'email_text zorunludur'}), 400
        p = ready_predictor()
        if p is None:
            return jsonify({'error': 'Modeller yüklenmedi'}), 503
        try:
            return jsonify(p.full_analysis(d['email_text'], d.get('sender_email', ''), d.get('subject', '')))
        except Exception as e:
            log.exception('Analiz hatası')
            return jsonify({'error': str(e)}), 500

    @app.route('/batch', methods=['POST'])
    def batch():
        d = request.get_json(silent=True) or {}
        emails = d.get('emails', [])
        if not emails or len(emails) > MAX_BATCH:
            return jsonify({'error': f'1-{MAX_BATCH} arasi e-posta gonderin'}), 400
        p = ready_predictor()
        if p is None:
            return jsonify({'error': 'Modeller yüklenmedi'}), 503
        try:
            results = []
            for item in emails:
                r = p.full_analysis(item.get('email_text', ''), item.get('sender_email', ''),
                                    item.get('subject', ''))
                r['id'] = item.get('id')
                results.append(r)
            return jsonify({'results': results, 'count': len(results)})
        except Exception as e:
            log.exception('Toplu analiz hatası')
            return jsonify({'error': str(e)}), 500

    return app


logging.basicConfig(level=os.environ.get('LOG_LEVEL', 'INFO'),
                    format='%(asctime)s %(levelname)s %(name)s: %(message)s')

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    create_app().run(host='0.0.0.0', port=port, debug=False)
