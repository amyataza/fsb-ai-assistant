FROM python:3.12-slim
WORKDIR /srv

COPY pyproject.toml .
RUN mkdir -p fsb_rag app && touch fsb_rag/__init__.py app/__init__.py \
    && pip install --no-cache-dir .

COPY . .

# Bake the report, the embedding model and the chunk vectors into the image:
# wake-up downloads and embeds nothing; runtime only embeds each question.
ENV FASTEMBED_CACHE_PATH=/srv/.fastembed_cache
RUN python scripts/fetch_pdf.py \
    && python scripts/build_index.py

ENV PORT=10000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
