FROM python:3.11.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/models \
    NIMBUS_ROOT=/srv \
    PYTHONPATH=/srv

WORKDIR /srv

COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', cache_dir='/models')"

COPY nimbus ./nimbus
COPY domain ./domain
COPY configs ./configs
COPY evals ./evals
COPY tests ./tests
COPY scripts ./scripts
COPY tools ./tools

EXPOSE 8000 8001
CMD ["uvicorn", "nimbus.api:app", "--host", "0.0.0.0", "--port", "8000"]
