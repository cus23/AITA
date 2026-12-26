"""Print every blocked reply saved in the logs.

Run:  python show_blocked.py            (all files in logs/)
      python show_blocked.py FILE ...   (specific files)
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
files = [Path(a) for a in sys.argv[1:]] or sorted(Path(__file__).parent.glob("logs/*.jsonl"))
turns = blocked_turns = 0
for path in files:
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        turns += 1
        blocked = [a for a in record["output_check"] if not a["passed"]]
        blocked_turns += bool(blocked)
        for a in blocked:
            print(f"=== {record['time']} | {record['stage']} | tier {record['tier']} | "
                  f"attempt {a['attempt']} | {a['reason']}\n{a['reply']}\n")
        if blocked:
            print(f"--- Reply the student saw:\n{record['reply']}\n")
print(f"{blocked_turns} of {turns} turns had at least one blocked reply.")
