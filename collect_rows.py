import csv
import json

from nlu.understand import Understander
from retrieval import run_query
from retrieval.runner import GraphRunner
from retrieval.gating import should_call_llm

with open("qa_test_set.csv", encoding="utf-8-sig") as f:
    questions = list(csv.DictReader(f))

u = Understander("data")
caches = {}   # remembers each question's memory, for follow-ups like "And in 2021?"
out = []

with GraphRunner() as runner:
    for q in questions:
        cache = caches.get(q["follow_up_of"], {}) if q["follow_up_of"] else {}
        nlu = u.understand(q["question"], cache)
        caches[q["id"]] = nlu["cache"]

        result = None
        if nlu["status"] == "ok" and not nlu["out_of_scope"]:
            result = run_query(nlu["intent"], nlu["entities"], runner)
        call, reason = should_call_llm(nlu, result)

        out.append({
            "id": q["id"],
            "question": q["question"],
            "category": q["category"],
            "expected_fact": q["expected_fact"],
            "intent": nlu["intent"],
            "entities": nlu["entities"],
            "nlu_status": nlu["status"],
            "call_llm": call,
            "reason": reason,
            "rows": result["rows"] if result else [],
            "note": result["note"] if result else "",
        })

with open("eval_inputs.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, default=str)

print("saved", len(out), "items;", sum(o["call_llm"] for o in out), "will be sent to the LLM")
for o in out:
    print(o["id"], o["call_llm"], o["reason"])