FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY README.md ./README.md

RUN pip install --no-cache-dir -r requirements.txt && pip install -e .

CMD ["python", "scripts/train.py", "--config", "configs/config.yaml"]
