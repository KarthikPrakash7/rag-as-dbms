FROM python:3.11-slim

WORKDIR /app

COPY services/ingestion/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY services/ingestion/ingestion_app ./ingestion_app

# Corpus JSON is fetched on the host (scripts/fetch_corpus.py) and mounted at
# runtime. Do not COPY data/corpus: that directory is gitignored and absent in CI.
RUN mkdir -p /data/corpus

ENV PYTHONPATH=/app
ENV CORPUS_DIR=/data/corpus
CMD ["python", "-m", "ingestion_app"]
