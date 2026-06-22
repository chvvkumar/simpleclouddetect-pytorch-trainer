FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements-torch.txt ./
# cu128 wheels; they also run on CPU when no GPU is present.
RUN pip install --index-url https://download.pytorch.org/whl/cu128 -r requirements-torch.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install .

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# In-container mount points; docker-compose maps these to host drives.
ENV RAW_DIR=/raw THINNED_DIR=/thinned SORTED_DIR=/sorted DATA_DIR=/data PREPARED_DIR=/prepared RUNS_DIR=/runs
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
