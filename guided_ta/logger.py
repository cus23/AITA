"""Append-only JSONL log with a SHA-256 hash chain.

FEATURE 2 (second half): `make_record` stores the full output-check trace, so the
blocked replies are saved next to the reply the student finally saw.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path


def make_record(*, session_id: str, stage: str, tier: int, event: str, question: str, reply: str,
                trace: list[dict], passages: list[dict], model: str, temperature: float,
                elapsed_s: float) -> dict:
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "session_id": session_id,
        "stage": stage,
        "tier": tier,
        "event": event,
        "question": question,
        "reply": reply,
        "output_check": trace,  # every attempt, including the text of blocked replies
        "retrieved": [{k: p[k] for k in ("source", "heading", "score")} for p in passages],
        "model": model,
        "temperature": temperature,
        "elapsed_s": round(elapsed_s, 2),
    }


def log_path(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"conversation_{datetime.now():%Y%m%d}.jsonl"


def _hash(record: dict) -> str:
    body = json.dumps(record, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def write_log(path: Path, record: dict) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    record = dict(record, prev_hash=json.loads(lines[-1])["hash"] if lines else "GENESIS")
    record["hash"] = _hash(record)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def verify_log(path: Path) -> tuple[bool, str]:
    """Detect edited, inserted, reordered or removed lines (except lines cut from the end)."""
    prev = "GENESIS"
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
            stored = record.pop("hash")
            if record["prev_hash"] != prev:
                return False, f"chain broken at line {n}"
        except (ValueError, KeyError):
            return False, f"line {n} is not a valid record"
        if _hash(record) != stored:
            return False, f"line {n} was edited"
        prev = stored
    return True, "log intact"
