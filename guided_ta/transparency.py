"""FEATURE 1: the info bar shown under every answer.

No Streamlit and no Ollama in this file, so you can copy it into another project.
"""
from __future__ import annotations


def count_blocked(trace: list[dict]) -> int:
    """How many attempts the output check blocked in this turn."""
    return sum(not attempt["passed"] for attempt in trace)


def format_sources(passages: list[dict]) -> str:
    """P1 file/heading (similarity), numbered like the [P1] citations in the answer."""
    return ", ".join(f"P{i} {p['source']}/{p['heading']} ({p['score']:.2f})"
                     for i, p in enumerate(passages, 1)) or "none"


def build_info_bar(tier_name: str, trace: list[dict], elapsed_s: float,
                   passages: list[dict]) -> str:
    """One line: hint tier | output check | response time | RAG sources."""
    return (f"{tier_name} | Output check blocked: {count_blocked(trace)} | "
            f"{elapsed_s:.1f}s | Sources: {format_sources(passages)}")
