"""Ollama chat call."""
import os

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")


def call_ollama(model: str, messages: list[dict], temperature: float) -> str:
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
        "model": model, "messages": messages, "stream": False,
        "options": {"temperature": temperature}})
    r.raise_for_status()
    return r.json()["message"]["content"]
