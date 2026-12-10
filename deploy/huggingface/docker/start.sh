#!/usr/bin/env bash
# Boot the demo: model server first, then the Flask page on port 7860.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/app/models}"
MODEL_FILE="${MODEL_FILE:-qwen2.5-0.5b-instruct-q4_k_m.gguf}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen2.5-0.5B-Instruct-GGUF}"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"

mkdir -p "$MODEL_DIR"
if [ ! -s "$MODEL_PATH" ]; then
  echo "downloading $MODEL_REPO/$MODEL_FILE"
  curl -fL --retry 5 --retry-delay 2 -o "$MODEL_PATH" \
    "https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_FILE"
fi

echo "starting llama.cpp server"
python -m llama_cpp.server \
  --model "$MODEL_PATH" \
  --host 127.0.0.1 --port 8000 \
  --n_ctx 2048 --n_batch 512 \
  > /tmp/llama-server.log 2>&1 &
LLAMA_PID=$!

for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models > /dev/null; then
    echo "model server ready after ${i}s"
    break
  fi
  if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
    echo "model server died; last log lines:" >&2
    tail -n 50 /tmp/llama-server.log >&2
    exit 1
  fi
  sleep 1
done

export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-sk-local-no-key}"
export LLM_MODEL="${LLM_MODEL:-qwen2.5-0.5b-instruct}"
export LLM_BACKEND="${LLM_BACKEND:-openai}"
export DEMO_SCENARIO="${DEMO_SCENARIO:-clean}"
export SENTRY_KEEP_SPANS="${SENTRY_KEEP_SPANS:-0}"
export PORT="${PORT:-7860}"

exec python web.py
