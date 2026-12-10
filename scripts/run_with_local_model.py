"""Run the demo against a local open-weight model with one command.

Starts an OpenAI-compatible llama.cpp server as a child process, waits for it,
runs run_demo.py with the arguments after `--`, then shuts the server down.

    python scripts/run_with_local_model.py -- --profile v2

Set LLM_MODEL_PATH if the GGUF lives somewhere else (download command is in the
README, one file, ~470 MB).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODEL_PATH = os.environ.get(
    "LLM_MODEL_PATH", os.path.join(ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
)
HOST = "127.0.0.1"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def wait_ready(url: str, timeout: float = 180.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]

    if not os.path.exists(MODEL_PATH):
        print(f"model not found: {MODEL_PATH}\nSee README.md for the download command.", file=sys.stderr)
        return 2

    port = int(os.environ.get("LLM_PORT") or free_port())
    cmd = [
        sys.executable,
        "-m",
        "llama_cpp.server",
        "--model",
        MODEL_PATH,
        "--host",
        HOST,
        "--port",
        str(port),
        "--n_ctx",
        os.environ.get("LLM_CTX", "2048"),
        "--n_batch",
        os.environ.get("LLM_BATCH", "256"),
        "--n_threads",
        os.environ.get("LLM_THREADS", "4"),
    ]
    # A 0.5B model at 2048 context fits in ~1.5 GB of RAM; raise n_ctx on a bigger box.
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_ready(f"http://{HOST}:{port}/v1/models"):
            print("local model server did not come up", file=sys.stderr)
            return 3
        os.environ.setdefault("OPENAI_BASE_URL", f"http://{HOST}:{port}/v1")
        os.environ.setdefault("LLM_MODEL", "qwen2.5-0.5b-instruct")

        from run_demo import main as demo_main

        return demo_main(argv)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    sys.exit(main())
