ARG BASE=python:3.11-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM ${BASE}

ARG TORCH_INDEX

LABEL org.opencontainers.image.title="CellToxPred CLI" \
      org.opencontainers.image.description="Tissue-resolved drug cytotoxicity prediction CLI" \
      org.opencontainers.image.version="2.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    CELLTOXPRED_ROOT=/app \
    CELLTOXPRED_DATA=/app/data \
    CELLTOXPRED_CACHE=/cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libxrender1 libxext6 libexpat1 libsm6 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system celltoxpred \
    && useradd --system --gid celltoxpred --create-home --home-dir /home/celltoxpred celltoxpred

RUN pip install --upgrade pip \
 && pip install \
        numpy==2.4.6 \
        pandas==3.1.1 \
        pyarrow==26.0.1 \
        scikit-learn==1.9.1 \
        scipy==1.17.1 \
        rdkit==2026.9.2 \
        requests>=2.32.0 \
 && (python -c "import torch" 2>/dev/null || pip install --index-url ${TORCH_INDEX} torch==2.15.0)

WORKDIR /app
COPY --chown=celltoxpred:celltoxpred config.py /app/config.py
COPY --chown=celltoxpred:celltoxpred src/      /app/src/
COPY --chown=celltoxpred:celltoxpred pathways/ /app/pathways/
COPY --chown=celltoxpred:celltoxpred data/     /app/data/
COPY --chown=celltoxpred:celltoxpred docker/predict_cli.py /app/predict_cli.py

VOLUME ["/app/data", "/cache"]

RUN find /app -name '._*' -delete \
 && mkdir -p /cache && chown -R celltoxpred:celltoxpred /cache \
 && printf '#!/bin/sh\nexec python /app/predict_cli.py "$@"\n' > /usr/local/bin/predict \
 && chmod +x /usr/local/bin/predict

USER celltoxpred

ENTRYPOINT ["predict"]
CMD ["--help"]
