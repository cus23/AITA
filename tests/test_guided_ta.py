"""Tests that need neither Ollama nor Streamlit."""
import json
from pathlib import Path

from guided_ta.logger import make_record, verify_log, write_log
from guided_ta.output_check import FALLBACK, answer_with_check, check_output
from guided_ta.prompts import build_messages
from guided_ta.rag import chunk_text, load_knowledge, retrieve
from guided_ta.transparency import build_info_bar

ROOT = Path(__file__).parents[1]
FULL = "```python\ndef f(x):\n    return x + 1\n```"
PASSAGES = [{"source": "a.md", "heading": "Metric", "text": "t", "score": 0.4}]


def fenced(n):
    return "```python\n" + "\n".join(f"x{i} = {i}" for i in range(n)) + "\n```"


def save(path, trace, reply):
    write_log(path, make_record(
        session_id="s", stage="2. Data", tier=3, event="question", question="q", reply=reply,
        trace=trace, passages=PASSAGES, model="fake", temperature=0.3, elapsed_s=1.234))


def test_code_limits_per_tier():
    assert not check_output(fenced(1), 1)[0]
    assert check_output(fenced(2), 2)[0] and not check_output(fenced(3), 2)[0]
    assert check_output(fenced(10), 3)[0] and not check_output(fenced(11), 3)[0]


def test_full_definitions_are_blocked_with_or_without_fences():
    assert not check_output(FULL, 3)[0]
    assert not check_output("class A:\n    x = 1", 3)[0]


def test_plain_english_is_not_code():
    assert check_output("If you are unsure: check the labels first.\nWhat do you notice?", 1)[0]


def test_blocked_text_is_kept_then_rewritten():
    replies = iter([FULL, "Look at the labels first."])
    reply, trace = answer_with_check(lambda m: next(replies), [], 3)
    assert reply == "Look at the labels first."
    assert [a["passed"] for a in trace] == [False, True]
    assert trace[0]["reply"] == FULL and trace[1]["reply"] is None


def test_fallback_after_three_blocked_attempts():
    reply, trace = answer_with_check(lambda m: FULL, [], 3)
    assert reply == FALLBACK
    assert len(trace) == 3 and all(a["reply"] == FULL for a in trace)


def test_info_bar():
    trace = [{"passed": False}, {"passed": True}]
    assert build_info_bar("Tier 3 - Short example", trace, 12.34, PASSAGES) == (
        "Tier 3 - Short example | Output check blocked: 1 | 12.3s | Sources: P1 a.md/Metric (0.40)")
    assert build_info_bar("Tier 1", [], 1, []).endswith("Sources: none")


def test_log_saves_blocked_reply_and_detects_edits(tmp_path):
    path = tmp_path / "log.jsonl"
    _, trace = answer_with_check(lambda m: FULL, [], 3)
    save(path, trace, FALLBACK)
    save(path, [], "ok")
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["output_check"][0]["reply"] == FULL
    assert verify_log(path) == (True, "log intact")
    path.write_text(path.read_text(encoding="utf-8").replace("x + 1", "x + 2", 1), encoding="utf-8")
    assert verify_log(path) == (False, "line 1 was edited")


def test_log_detects_removed_line(tmp_path):
    path = tmp_path / "log.jsonl"
    for _ in range(3):
        save(path, [], "ok")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], lines[2]]), encoding="utf-8")
    assert not verify_log(path)[0]


def test_retrieval_on_the_bundled_knowledge():
    chunks = load_knowledge(ROOT / "knowledge")
    hit = retrieve("Why is F1_TEXT 0 after I removed some crack boxes?", chunks, 4)
    assert "Why F1_TEXT Can Be 0" in [p["heading"] for p in hit]
    assert retrieve("anything", [], 4) == []


def test_long_sections_overlap():
    parts = chunk_text("# H\n" + "abcdefghij" * 100, "x.md")
    assert len(parts) == 2 and parts[0]["text"][-100:] == parts[1]["text"][:100]


def test_passage_numbers_match_the_info_bar():
    assert "[P1] (a.md / Metric)" in build_messages([], "q", PASSAGES, 1, False)[-1]["content"]


def test_example_log_is_intact():
    path = ROOT / "examples" / "blocked_turn.jsonl"
    assert verify_log(path) == (True, "log intact")
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert any(a["reply"] for r in records for a in r["output_check"])
