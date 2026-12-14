import os
from pathlib import Path

import pytest

from app.app import create_app
from app.predictor import REQUIRED_FILES, Predictor

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get('MODELS_DIR', ROOT / 'models'))
MODELS_AVAILABLE = all((MODELS_DIR / f).exists() for f in REQUIRED_FILES)

requires_models = pytest.mark.skipif(
    not MODELS_AVAILABLE, reason=f'model dosyaları yok: {MODELS_DIR}')


@pytest.fixture
def client_no_models():
    """Model yüklemeden oluşturulan uygulama (CI'da da çalışır)."""
    app = create_app(load_models=False)
    app.config.update(TESTING=True)
    return app.test_client()


@pytest.fixture(scope='session')
def predictor():
    if not MODELS_AVAILABLE:
        pytest.skip(f'model dosyaları yok: {MODELS_DIR}')
    return Predictor(models_dir=MODELS_DIR, hf_repo='').load()


@pytest.fixture(scope='session')
def client(predictor):
    app = create_app(predictor=predictor)
    app.config.update(TESTING=True)
    return app.test_client()
