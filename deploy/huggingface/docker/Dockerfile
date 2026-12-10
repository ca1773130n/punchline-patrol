# Punchline Patrol on a free Hugging Face CPU Space.
#
# Two processes in one container: llama.cpp's OpenAI-compatible server (the
# 0.5B model) and web.py (the page judges click). start.sh runs both.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_REPO=Qwen/Qwen2.5-0.5B-Instruct-GGUF \
    MODEL_FILE=qwen2.5-0.5b-instruct-q4_k_m.gguf \
    MODEL_DIR=/app/models

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

# CPU wheel of llama.cpp with its OpenAI-compatible server.
RUN pip install "llama-cpp-python[server]" \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# Bake the GGUF into the image so a cold start does not wait for 400 MB.
# It is never committed to the repo; start.sh re-downloads it if it is gone.
RUN mkdir -p "$MODEL_DIR" \
 && curl -fL --retry 5 --retry-delay 2 -o "$MODEL_DIR/$MODEL_FILE" \
      "https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_FILE"

COPY . .

EXPOSE 7860
CMD ["bash", "start.sh"]
