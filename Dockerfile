FROM python:3.11-slim

# cpu (default) or a CUDA tag such as cu121; see https://pytorch.org/get-started/locally/
ARG TORCH_VARIANT=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt \
 && pip install torch --index-url https://download.pytorch.org/whl/${TORCH_VARIANT} \
 && pip install jupyterlab

COPY otwg ./otwg
COPY scripts ./scripts
COPY tests ./tests
COPY notebooks ./notebooks
COPY docs ./docs
COPY README.md ./

# data/ and runs/ are mounted as volumes (see docker-compose.yml)
RUN mkdir -p data runs

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--notebook-dir=/app"]
