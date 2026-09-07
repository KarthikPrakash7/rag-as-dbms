FROM python:3.11-slim

WORKDIR /app

COPY libs/rag_common ./libs/rag_common
RUN pip install --no-cache-dir -e ./libs/rag_common

COPY services/gateway/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm

COPY services/gateway/gateway_app ./gateway_app

EXPOSE 8000
CMD ["uvicorn", "gateway_app.main:app", "--host", "0.0.0.0", "--port", "8000"]
