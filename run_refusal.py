import json
import time

from llm.prompt import build_prompt
from llm.client import ask, MODELS

items = [i for i in json.load(open("eval_inputs.json", encoding="utf-8"))
         if i["reason"] in ("out of scope", "query returned no rows")]

PHRASES = ["don't have", "do not have", "not enough information", "no information",
           "cannot", "can't", "unable", "insufficient", "not available",
           "does not contain", "doesn't contain", "not provided", "no data", "not contain"]

stats = {}
for item in items:
    for model in MODELS:
        for few in (False, True):
            prompt = build_prompt(item["question"], item["intent"] or "out_of_scope",
                                  item["entities"], [], "", few_shot=few, version=2)
            r = ask(model, prompt, [])
            text = r["answer"].lower().replace("’", "'")
            refused = r["error"] is None and any(p in text for p in PHRASES)
            stats.setdefault((model, few), []).append(refused)
            print(item["id"], model, "few" if few else "zero",
                  "REFUSED" if refused else "ANSWERED", "|", r["answer"][:160])
            time.sleep(1)

print("\nSUMMARY (how often the model said it doesn't have the information)")
for (model, few), res in sorted(stats.items()):
    print(f"{model:22} {'few' if few else 'zero':5} {sum(res)}/{len(res)}")