# Match the Python version currently used by the Render native service.
FROM python:3.13.4-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng poppler-utils && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/check_ocr_runtime.py scripts/check_ocr_runtime.py
RUN python scripts/check_ocr_runtime.py

COPY . .

CMD ["sh", "-c", "python scripts/check_ocr_runtime.py && exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000}"]
