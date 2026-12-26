"""AI CUP Guided AI TA - Streamlit interface.

question -> retrieve -> hint tier -> Qwen -> output check -> answer + info bar -> log

Run:  python -m streamlit run app.py
"""
import time
import uuid
from pathlib import Path

import requests
import streamlit as st

from guided_ta.llm import call_ollama
from guided_ta.logger import log_path, make_record, verify_log, write_log
from guided_ta.output_check import answer_with_check
from guided_ta.prompts import MAX_TIER, STAGES, TIER_RULES, build_messages
from guided_ta.rag import load_knowledge, retrieve
from guided_ta.transparency import build_info_bar

BASE = Path(__file__).parent
KNOWLEDGE_DIR = BASE / "knowledge"
LOG_DIR = BASE / "logs"
MODELS = ["qwen2.5:3b", "qwen2.5:1.5b", "qwen2.5:7b", "qwen2.5:0.5b"]

st.set_page_config(page_title="AI CUP Guided TA", page_icon=":material/school:", layout="wide")
ss = st.session_state
ss.setdefault("session_id", uuid.uuid4().hex[:8])
ss.setdefault("tier", 1)
ss.setdefault("history", [])   # messages sent to the model for the current question
ss.setdefault("chat", [])      # messages shown on screen
ss.setdefault("question", "")  # current question, reused by "More hints"

with st.sidebar:
    st.header("Settings")
    stage = st.selectbox("AI CUP stage", STAGES)
    model = st.selectbox("Ollama model", MODELS)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
    top_k = st.slider("RAG top-k", 1, 8, 4)
    st.divider()
    st.metric("Current hint tier", TIER_RULES[ss.tier][0])
    st.caption(f"Session: {ss.session_id}")
    today = log_path(LOG_DIR)
    if today.exists():
        ok, msg = verify_log(today)
        (st.success if ok else st.error)(f"Log: {msg}")
        st.download_button("Download today's log", today.read_bytes(), file_name=today.name)

st.title("AI CUP Guided AI TA")
st.caption("Share your idea, get a hint, and press More hints if you are still stuck. "
           "The TA does not give full solutions.")

chunks = load_knowledge(KNOWLEDGE_DIR)
if not chunks:
    st.warning(f"No knowledge files found in {KNOWLEDGE_DIR}")

for m in ss.chat:
    icon = ":material/person:" if m["role"] == "user" else ":material/school:"
    with st.chat_message(m["role"], avatar=icon):
        st.markdown(m["content"])
        if m.get("info"):
            st.caption(m["info"])  # FEATURE 1: info bar under every answer

left, right = st.columns(2)
more = left.button("More hints", disabled=not ss.question or ss.tier >= MAX_TIER)
if right.button("New question"):
    ss.tier, ss.history, ss.chat, ss.question = 1, [], [], ""
    st.rerun()

typed = st.chat_input("Your idea first, then your question...")
if not (typed or more):
    st.stop()

tier = ss.tier + 1 if more else ss.tier
first_question = ss.question or typed
question = first_question if more else typed
tier_name = TIER_RULES[tier][0]

passages = retrieve(f"{first_question}\n{question}", chunks, top_k)
messages = build_messages(ss.history, question, passages, tier, more)
start = time.perf_counter()
try:
    with st.spinner("The AI TA is thinking..."):
        reply, trace = answer_with_check(
            lambda msgs: call_ollama(model, msgs, temperature), messages, tier)
except requests.exceptions.ConnectionError:
    st.error("Cannot reach Ollama. Check that it is running.")
    st.stop()
except requests.exceptions.RequestException as exc:
    st.error(f"Ollama error: {exc}. Has the model been downloaded with `ollama pull {model}`?")
    st.stop()
elapsed = time.perf_counter() - start

# Save state only after a successful answer, so an error never skips a tier.
ss.tier, ss.question = tier, first_question
ss.chat += [
    {"role": "user", "content": f"(More hints: {tier_name})" if more else typed},
    {"role": "assistant", "content": reply,
     "info": build_info_bar(tier_name, trace, elapsed, passages)},  # FEATURE 1
]
ss.history += [{"role": "user", "content": "(More hints)" if more else typed},
               {"role": "assistant", "content": reply}]

write_log(log_path(LOG_DIR), make_record(  # FEATURE 2: trace includes blocked replies
    session_id=ss.session_id, stage=stage, tier=tier,
    event="more_hints" if more else "question", question=question, reply=reply,
    trace=trace, passages=passages, model=model, temperature=temperature, elapsed_s=elapsed))
st.rerun()
