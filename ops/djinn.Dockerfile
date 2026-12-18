# Djinn's verifiers for model-written code (issue 8). Built by `entrypoints/transfer.py djinn`, which passes the pinned
# revision and runs the image with no network, no capabilities and read-only inputs.
FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ARG DJINN_REPO
ARG DJINN_REVISION
RUN apt-get update && apt-get install -y --no-install-recommends git=1:2.* && rm -rf /var/lib/apt/lists/*
# What `djinn.core` imports on the way to its verifiers; Djinn's own dependency list (vllm, torch) serves its training code.
RUN pip install --no-cache-dir psutil==7.0.0 python-dotenv==1.1.0 PyYAML==6.0.2 numpy==2.2.6 datasets==3.6.0
RUN git init -q /djinn && cd /djinn && git fetch -q --depth 1 "https://github.com/${DJINN_REPO}.git" "${DJINN_REVISION}" \
    && git checkout -q FETCH_HEAD && test "$(git rev-parse HEAD)" = "${DJINN_REVISION}"
ENV PYTHONPATH=/djinn PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
USER nobody
