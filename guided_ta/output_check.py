"""Rule-based output check, plus the generate -> check -> rewrite loop.

FEATURE 2 (first half): `answer_with_check` returns a `trace` that keeps the ORIGINAL TEXT
of every blocked reply and why it was blocked. Nothing is thrown away on a rewrite.
"""
from __future__ import annotations

import re
from typing import Callable

from .prompts import TIER_RULES

MAX_CODE_LINES = 10
TIER_CODE_LIMIT = {1: 0, 2: 2, 3: MAX_CODE_LINES}
MAX_RETRIES = 2
FALLBACK = ("(The AI TA's reply contained too much code and was blocked by the output check.)\n\n"
            "Tell me what you have tried so far, then ask about one small step.")

CODE_HINT = re.compile(
    r"^\s*(import |from \S+ import|def |class |for .+:\s*$|if .+:\s*$|while .+:\s*$|print\(|"
    r"[A-Za-z_][\w\.\[\]]*\s*=\s*\S|[A-Za-z_][\w\.]*\(.*\)\s*$)"
)
DEF_RE = re.compile(r"^(\s*)(async\s+def|def|class)\s+\w+.*:\s*$")


def extract_code_lines(reply: str) -> list[str]:
    """Code inside ``` fences, plus unfenced lines that look like Python."""
    in_fence, code = False, []
    for line in reply.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        elif in_fence:
            if line.strip():
                code.append(line)
        elif CODE_HINT.match(line):
            code.append(line)
    return code


def has_full_definition(code_lines: list[str]) -> bool:
    """True if a def/class header is followed by an indented body line."""
    for line, following in zip(code_lines, code_lines[1:]):
        m = DEF_RE.match(line)
        if m and len(following) - len(following.lstrip()) > len(m.group(1)):
            return True
    return False


def check_output(reply: str, tier: int) -> tuple[bool, str]:
    """Return (passed, reason)."""
    code = extract_code_lines(reply)
    if has_full_definition(code):
        return False, "contains a complete function/class definition"
    if len(code) > MAX_CODE_LINES:
        return False, f"{len(code)} code lines (> {MAX_CODE_LINES})"
    if len(code) > TIER_CODE_LIMIT[tier]:
        return False, f"{len(code)} code lines exceed tier {tier} limit ({TIER_CODE_LIMIT[tier]})"
    return True, f"ok ({len(code)} code lines)"


def answer_with_check(generate: Callable[[list[dict]], str], messages: list[dict], tier: int,
                      max_retries: int = MAX_RETRIES) -> tuple[str, list[dict]]:
    """Generate a reply, check it, and ask for a rewrite when it is blocked.

    `generate` is any function that maps chat messages to text, so this works with any LLM.
    Returns the reply to show and the trace of all attempts.
    """
    trace = []
    for attempt in range(1, max_retries + 2):
        reply = generate(messages)
        passed, reason = check_output(reply, tier)
        trace.append({"attempt": attempt, "passed": passed, "reason": reason,
                      # Keep the blocked text. A passing reply is already logged as `reply`.
                      "reply": None if passed else reply})
        if passed:
            return reply, trace
        messages = messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": (
                f"Your reply was blocked by the output check: {reason}. Answer again as a HINT only, "
                f"following {TIER_RULES[tier][0]}. Use at most {TIER_CODE_LIMIT[tier]} lines of code "
                "and no complete function or class.")},
        ]
    return FALLBACK, trace
