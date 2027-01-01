# Build this image with a locally staged models/qwen2.5-coder-7b-instruct-q5_k_m.gguf.
# Build-time network is used only to resolve pinned packages. Runtime uses --network none.
FROM python:3.11.18-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES=0 \
    XDG_CACHE_HOME=/tmp/iicpc-cache \
    HF_HOME=/tmp/iicpc-cache/huggingface \
    TMPDIR=/tmp/iicpc-tmp \
    AI_IV_MODEL_PATH=/opt/models/qwen2.5-coder-7b-instruct-q5_k_m.gguf \
    AI_IV_MODEL_SHA256=586844eac4d6d6321689f0192c8aa8e69cd8625974a5cc2d925b1a03366e4d16 \
    AI_IV_SEED=42 \
    AI_IV_N_CTX=4096 \
    AI_IV_MAX_TOKENS=384 \
    AI_IV_N_GPU_LAYERS=-1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       git=1:2.47.3-0+deb13u1 ca-certificates=20250419+deb13u1 \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir \
      --only-binary=llama-cpp-python \
      --index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 \
      --extra-index-url https://pypi.org/simple \
      -r /app/requirements.txt \
    && python -m pip check

COPY src /app/src
COPY copilot.py /app/copilot.py
COPY models/qwen2.5-coder-7b-instruct-q5_k_m.gguf /opt/models/qwen2.5-coder-7b-instruct-q5_k_m.gguf
COPY models/qwen2.5-coder-7b-instruct-q5_k_m.gguf.sha256 /opt/models/qwen2.5-coder-7b-instruct-q5_k_m.gguf.sha256
RUN cd /opt/models \
    && sha256sum -c qwen2.5-coder-7b-instruct-q5_k_m.gguf.sha256 \
    && mkdir -p /tmp/iicpc-cache /tmp/iicpc-tmp \
    && chmod 1777 /tmp/iicpc-cache /tmp/iicpc-tmp \
    && useradd --uid 10001 --create-home --home-dir /tmp/iicpc-home app \
    && chown -R app:app /app

USER 10001:10001
ENTRYPOINT ["python", "/app/copilot.py"]
