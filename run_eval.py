import json
import os
import sys
import time

from llm.prompt import build_prompt
from llm.client import ask, MODELS

V2 = "--v2" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
LIMIT = int(args[0]) if args else None
OUT = "llm_results_v2.jsonl" if V2 else "llm_results.jsonl"

items = [i for i in json.load(open("eval_inputs.json", encoding="utf-8"))
         if i["call_llm"] and i["intent"] != "podium_prediction"]
if LIMIT:
    items = items[:LIMIT]

done = set()
if os.path.exists(OUT):
    for line in open(OUT, encoding="utf-8"):
        r = json.loads(line)
        done.add((r["id"], r["model"], r["few_shot"]))

with open(OUT, "a", encoding="utf-8") as f:
    for item in items:
        for model in MODELS:
            for few in (False, True):
                if (item["id"], model, few) in done:
                    continue
                prompt = build_prompt(item["question"], item["intent"], item["entities"],
                                      item["rows"], item["note"], few_shot=few,
                                      version=2 if V2 else 1)
                r = ask(model, prompt, item["rows"])
                if r["error"]:
                    time.sleep(20)
                    r = ask(model, prompt, item["rows"])
                if r["error"]:
                    print("FAILED", item["id"], model, few)
                    continue
                r.update(id=item["id"], few_shot=few, question=item["question"],
                         expected_fact=item["expected_fact"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                print(item["id"], model, "few" if few else "zero", r["latency"], "s")
                time.sleep(1)