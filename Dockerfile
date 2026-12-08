# Root Dockerfile for AI Interviewer submission (pinned base image digest + exact deps).
# Note: Local LLM runtime and pinned model weights will be added after T4 benchmarking.
FROM python:3.11.18-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

# git is required to inspect candidate repository history on /data (read-only mount).
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src /app/src
COPY copilot.py /app/copilot.py

# Standard input/output JSON-lines protocol; logs go strictly to stderr.
ENTRYPOINT ["python", "/app/copilot.py"]
