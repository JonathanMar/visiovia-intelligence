FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Diretórios de dados persistentes (montados via volume)
RUN mkdir -p /data/frames /models

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
