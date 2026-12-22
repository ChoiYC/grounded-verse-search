"""Thin client for a local Ollama server. No API keys, no network beyond localhost."""
from __future__ import annotations

import json
import os
import urllib.request

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
CHAT_MODEL = os.environ.get("VERSE_CHAT_MODEL", "gemma4:e4b")
EMBED_MODEL = os.environ.get("VERSE_EMBED_MODEL", "embeddinggemma-local")
SEED = 7


def _post(path: str, body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        f"{OLLAMA}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def embed(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    return _post("/api/embed", {"model": model, "input": texts})["embeddings"]


def chat(messages: list[dict], schema: dict | None = None, model: str = CHAT_MODEL) -> str:
    """One deterministic chat turn (temperature 0, fixed seed). schema = JSON schema to constrain output."""
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": SEED, "num_ctx": 8192},
    }
    if schema is not None:
        body["format"] = schema
    return _post("/api/chat", body)["message"]["content"]
