FROM python:3.11-slim

WORKDIR /app

COPY libs/rag_common ./libs/rag_common
RUN pip install --no-cache-dir -e ./libs/rag_common

COPY services/retrieval/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY services/retrieval/retrieval_app ./retrieval_app

EXPOSE 8003
CMD ["uvicorn", "retrieval_app.main:app", "--host", "0.0.0.0", "--port", "8003"]
