import csv, json, os, random, time

from nlu.understand import Understander
from retrieval import run_query
from retrieval.runner import GraphRunner
from retrieval.gating import should_call_llm
from llm.prompt import build_prompt
from llm.client import ask, MODELS

SHEETS = ("rating_rater1.csv", "rating_rater2.csv")
for name in SHEETS:   # never overwrite filled ratings
    if os.path.exists(name):
        with open(name, encoding="utf-8-sig", newline="") as f:
            if any((r.get("fluency_1_to_5") or "").strip() for r in csv.DictReader(f)):
                raise SystemExit(name + " already has ratings, stopping.")

NEW_H2H = "Who finished ahead more often, Leclerc or Sainz at Ferrari?"
NEW_OOS = "What is the best pizza place in Cairo?"

def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]

items = json.load(open("eval_inputs.json", encoding="utf-8"))

# 1. get the missing answers (saved, so a rerun does not call again)
extra = load_jsonl("rating_extra.jsonl") if os.path.exists("rating_extra.jsonl") else []
done = {(r["id"], r["model"]) for r in extra}

nlu = Understander("data").understand(NEW_H2H, {})
with GraphRunner() as runner:
    result = run_query(nlu["intent"], nlu["entities"], runner) if nlu["status"] == "ok" else None
call, reason = should_call_llm(nlu, result)
if nlu["intent"] != "head_to_head" or not call:
    raise SystemExit(f"New head-to-head question failed: {nlu['intent']} {nlu['status']} {reason}")

todo = [("new_h2h", NEW_H2H, "head_to_head", nlu["entities"], result["rows"], result["note"])]
oos = [i for i in items if i["intent"] == "out_of_scope"][:3]
todo += [(i["id"], i["question"], "out_of_scope", i["entities"], [], "") for i in oos]
todo += [("new_oos", NEW_OOS, "out_of_scope", {}, [], "")]

with open("rating_extra.jsonl", "a", encoding="utf-8") as f:
    for qid, question, intent, entities, rows, note in todo:
        for model in MODELS:
            if (qid, model) in done:
                continue
            prompt = build_prompt(question, intent, entities, rows, note, few_shot=True, version=2)
            r = ask(model, prompt, rows)
            if r["error"]:
                time.sleep(20)
                r = ask(model, prompt, rows)
            if r["error"]:
                raise SystemExit(f"API failed on {qid} {model}. Run again.")
            r.update(id=qid, question=question, intent=intent)
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            f.flush()
            extra.append(r)
            time.sleep(1)

# 2. pick 4 questions per intent, all 3 models
main = [a for a in load_jsonl("llm_results_v2.jsonl") if a["few_shot"]]
intent_of = {i["id"]: i["intent"] for i in items}
for a in main:
    a["intent"] = intent_of[a["id"]]

chosen, rows = {}, []
for a in extra + main:   # new questions first, so they are included
    ids = chosen.setdefault(a["intent"], [])
    if a["id"] not in ids and len(ids) < 4:
        ids.append(a["id"])
    if a["id"] in ids:
        rows.append((a["id"], a["model"], a["question"], a["answer"]))

expl = json.load(open("explanation_results.json", encoding="utf-8"))
cases = list(dict.fromkeys(e["case"] for e in expl))[:4]
chosen["podium_prediction"] = cases
rows += [(e["case"], e["model"], "Explain prediction: " + e["case"], e["answer"])
         for e in expl if e["case"] in cases]

# 3. write the sheets
random.seed(42)
random.shuffle(rows)
for name in SHEETS:
    with open(name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "question", "answer", "fluency_1_to_5", "causal_yes_no"])
        w.writerows([n, r[2], r[3], "", ""] for n, r in enumerate(rows, 1))
with open("rating_key.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["item", "id", "model"])
    w.writerows([n, r[0], r[1]] for n, r in enumerate(rows, 1))

counts = {k: len(v) for k, v in chosen.items()}
print("Questions per intent:", counts)
print("Intents:", len(counts), "| questions:", sum(counts.values()), "| answers:", len(rows))