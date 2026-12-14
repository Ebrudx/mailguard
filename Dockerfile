# MailGuard — Hugging Face Spaces (Docker SDK) imajı
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/usr/share/nltk_data

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt \
    && python -m nltk.downloader -d /usr/share/nltk_data wordnet

# Hugging Face Spaces konteyneri UID 1000 ile çalıştırır
RUN useradd -m -u 1000 user
COPY --chown=user app/ ./app/
RUN mkdir -p /app/models && chown user /app/models
USER user

# Modeller /app/models'ta yoksa HF_MODEL_REPO'dan indirilir (Space ayarlarında
# değişken olarak tanımlayın; repo gizliyse HF_TOKEN secret'ı da gerekir).
ENV MODELS_DIR=/app/models \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=7860

EXPOSE 7860

# Tek worker: modeller bir kez yüklenir. İlk açılışta model indirme
# sürebileceği için zaman aşımı uzun tutuldu.
CMD ["sh", "-c", "exec gunicorn 'app.app:create_app()' --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 600"]
