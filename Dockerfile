# One image for CPU laptops and GPU hosts: PyPI's torch wheels ship CUDA support and fall back to CPU when no GPU
# is visible. Run with `--gpus all` (NVIDIA Container Toolkit) to use a GPU. The image is large (several GB) for that reason.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    DOCMMIR_WORKDIR=/data/workdir

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Bake the pretrained encoders (MiniLM, CLIP ViT-B/32) into the image so the demo does not need them at run time.
RUN docmmir prefetch --device cpu

VOLUME ["/data"]
ENTRYPOINT ["docmmir"]
CMD ["--help"]
