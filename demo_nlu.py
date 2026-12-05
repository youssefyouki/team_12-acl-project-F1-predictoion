"""
demo_nlu.py - type questions and see intent + entities together.
Run from the project folder:   python demo_nlu.py
Type 'quit' to stop. Follow-ups work ("And in 2020?") because the previous
intent and entities are remembered between lines, like the session cache.
"""
import sys
from nlu.entities import EntityExtractor
from nlu.rule_classifier import classify
from nlu.intents import INTENTS, OUT_OF_SCOPE, allowed_slots

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
ex = EntityExtractor(DATA)


def understand_rules(message, cache=None, previous_intent=None):
    # 1) a first pass of entities (no intent yet) gives the classifier a hint
    first = ex.resolve(message, intent=None, cache=None)
    new = first["new_entities"]
    hints = {"driver": "driver" in new or "driver_b" in new,
             "constructor": "constructor" in new}
    c = classify(message, previous_intent=previous_intent, hints=hints)
    if c["status"] == "rephrase":
        return {"intent": None, "status": "rephrase", "entities": cache or {},
                "clarification": "I am not sure what you mean. Could you rephrase?"}
    # A follow-up reuses the whole cache. A NEW question only keeps who it is
    # about (driver / team, for "How many wins did he get?") and only the
    # slots this intent can use, so old years and circuits do not leak in.
    if c["follow_up"]:
        use_cache = cache
    else:
        ok = allowed_slots(c["intent"])
        use_cache = {k: v for k, v in (cache or {}).items()
                     if k in ("driver", "constructor") and k in ok}
    r = ex.resolve(message, intent=c["intent"], cache=use_cache)
    return {"intent": c["intent"], "follow_up": c["follow_up"],
            "status": r["status"], "entities": r["entities"],
            "labels": r["labels"], "clarification": r["clarification"]}


if __name__ == "__main__":
    cache, prev = {}, None
    while True:
        msg = input("\nYou: ").strip()
        if msg.lower() in ("quit", "exit", ""):
            break
        out = understand_rules(msg, cache, prev)
        print(out)
        if out["intent"] and out["intent"] != OUT_OF_SCOPE:
            prev = out["intent"]            # never remember out_of_scope
            if out["status"] != "ambiguous":
                cache = out["entities"]
