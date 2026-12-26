# AI CUP Guided TA

A small AI TA for the AI CUP 2026 solar panel defect competition. It gives hints in three steps instead of the full answer.

Made with Streamlit, Ollama (Qwen2.5-3B) and TF-IDF RAG. Runs locally, no API key.

![screenshot](docs/screenshot.jpg)

## Run

Install [Ollama](https://ollama.com/download) first, then:

```bash
ollama pull qwen2.5:3b
pip install -r requirements.txt
python -m streamlit run app.py
```

## The two parts you may want to reuse

**1. Info bar under each answer** (`guided_ta/transparency.py`)

Shows the hint tier, how many replies were blocked, the time, and which RAG passages were used. Copy the file and call `build_info_bar()`. Save the result together with the message, otherwise old answers will show the new tier when Streamlit reruns.

**2. Blocked replies are kept in the log** (`guided_ta/output_check.py`, `guided_ta/logger.py`)

If a reply has too much code, the TA rewrites it (up to 2 times). The blocked version is saved in the log with the reason, so you can check what the model tried to give away.

To see an example:

```bash
python show_blocked.py examples/blocked_turn.jsonl
```

In the code, search for `FEATURE 1` and `FEATURE 2`.

## Hint tiers

1. Direction: no code
2. Specific hint: up to 2 lines
3. Short example: up to 10 lines

## Known problems

- The 3B model still gets things wrong sometimes, even with the right passage.
- The output check only looks at code. It can't tell if the answer is correct.

To use it for another topic, change the files in `knowledge/` and the prompt in `guided_ta/prompts.py`.

Course project, translated from my Chinese version. Built with help from Claude.
