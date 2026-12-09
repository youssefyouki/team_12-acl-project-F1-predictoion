"""pipeline.py - connects NLU, retrieval, LLM and logging (Member 4).

handle_turn() returns a dict whose "kind" is one of:
  clarify | refusal | no_data | prediction | answer
"""
import json
import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nlu.understand import Understander
from retrieval import run_query
from retrieval.gating import should_call_llm
from llm.client import ask
from llm.prompt import build_prompt

LOG_PATH = Path("logs/turns.jsonl")
REFUSAL = ("I don't have the knowledge to answer that. I can answer Formula 1 "
           "questions that the knowledge graph covers.")


class Session:
    """One chat session: NLU, Neo4j runner, entity cache, pending clarification."""

    def __init__(self, data_dir="data"):
        self.u = Understander(data_dir)
        self.cache, self.pending, self.last_labels = {}, None, {}
        self.pending_q = None
        self.runner, self.runner_error = None, None
        try:
            from retrieval.runner import GraphRunner
            self.runner = GraphRunner()
        except Exception as e:                      # database down
            self.runner_error = str(e)


def log_turn(rec: dict) -> None:
    LOG_PATH.parent.mkdir(exist_ok=True)
    rec["ts"] = datetime.datetime.now().isoformat(timespec="seconds")
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")


def _understand(s: Session, q: str) -> dict:
    original = None
    if s.pending:
        original = s.pending_q            # the question that caused the clarification
        r = s.u.answer(q, s.pending)
        if "Sorry, I did not catch that" in (r["clarification"] or "") and len(q.split()) > 3:
            r = s.u.understand(q, s.cache)
            original = None               # the user typed a new question instead
    else:
        r = s.u.understand(q, s.cache)
    s.cache = r["cache"]
    if r["status"] == "ambiguous":
        s.pending, s.pending_q = r, (original or q)
    else:
        s.pending, s.pending_q = None, None
    r["asked"] = original or q            # the question the models should answer
    s.last_labels = r["labels"]
    return r


def handle_turn(s: Session, question: str, models: list) -> dict:
    r = _understand(s, question)
    base = {"intent": r["intent"], "labels": r["labels"], "entities": r["entities"]}
    log = {"message": question, "intent": r["intent"], "entities": r["entities"],
           "status": r["status"], "follow_up": r["follow_up"]}

    def finish(kind, text, **extra):
        log_turn({**log, "kind": kind, "answer": text})
        return {"kind": kind, "text": text, **base, **extra}

    if r["status"] != "ok":                                   # missing / ambiguous / rephrase
        return finish("clarify", r["clarification"] or "Could you rephrase that?")
    if r["out_of_scope"] or r["intent"] == "out_of_scope":
        return finish("refusal", REFUSAL)
    if r["intent"] == "podium_prediction":
        return finish("prediction", "Opening the prediction view with the details I found.")
    if s.runner is None:
        return finish("no_data", "The knowledge graph is not reachable (Neo4j is down).")

    result = run_query(r["intent"], r["entities"], s.runner)
    log.update(template=result.get("description"), cypher=result.get("cypher"),
               params=result.get("params"), results=result.get("rows"))
    # Safety net: if the question named a year but no year reached the query,
    # tell the model the figures are NOT limited to those years.
    ents = r["entities"]
    asked = [ents.get(k) for k in ("year", "year_from", "year_to") if ents.get(k)]
    used = {str(v) for v in (result.get("params") or {}).values()}
    if asked and "raceId" not in (result.get("params") or {}) and not any(str(y) in used for y in asked):
        result["note"] = ((result.get("note") or "") +
                          " The year filter in the question was not applied: these figures "
                          "cover all seasons in the graph, not only the years asked about.").strip()
    call, reason = should_call_llm(r, result)
    if not call:
        return finish("no_data", result.get("message") or reason)

    prompt = build_prompt(r.get("asked", question), r["intent"], r["entities"], result["rows"], result["note"])
    with ThreadPoolExecutor(max_workers=len(models)) as ex:
        answers = list(ex.map(lambda m: ask(m, prompt, result["rows"]), models))
    for a in answers:
        log_turn({**log, "kind": "answer", "prompt": prompt, "model": a["model"],
                  "answer": a["answer"], "latency": a["latency"],
                  "input_tokens": a["input_tokens"], "output_tokens": a["output_tokens"],
                  "error": a["error"]})
    return {"kind": "answer", "answers": answers, "result": result,
            "text": "", **base}