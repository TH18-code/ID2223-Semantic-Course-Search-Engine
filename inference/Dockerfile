FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache

COPY inference/requirements.txt ./inference/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN pip install --no-cache-dir -r inference/requirements.txt

COPY inference/ ./inference/

EXPOSE 8001

CMD ["uvicorn", "inference.api:app", "--host", "0.0.0.0", "--port", "8001"]
