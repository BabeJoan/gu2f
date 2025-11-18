FROM python:3.10-slim

RUN apt-get update && apt-get install -y git unzip wget && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt