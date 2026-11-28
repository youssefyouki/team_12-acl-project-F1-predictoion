"""
understand.py - the ONE function the rest of the team calls (Milestone 3, Member 1).

    from nlu.understand import Understander
    u = Understander("data")                 # loads the CSVs and the embedding model once
    result = u.understand("How many podiums did Leclerc get in 2022?", cache)
    cache = result["cache"]                  # store it in the session, pass it next time

INPUT
  message  the user's text
  cache    what the session remembers: {"intent": ..., "entities": {...}} (or None)

OUTPUT  (a dict)
  intent         one of the intent names in intents.py, or None
  status         "ok"         the intent and everything it needs are known -> run the Cypher template
                 "missing"    a required entity is absent -> show `clarification`
                 "ambiguous"  a name matches several things -> show `clarification`, keep `ambiguous`
                 "rephrase"   the classifiers are not sure -> show `clarification`
  entities       the entity IDs to use now (cache + this message), e.g. {"driver": 1, "year": 2021}
  new_entities   what this message itself named
  labels         the entities in words (to show the cache in the UI)
  clarification  the question to ask the user (or None)
  ambiguous      candidates for the ambiguous name(s), see EntityExtractor.resolve
  missing        the unmet requirement groups
  out_of_scope   True when the question must be refused (status is "ok", intent "out_of_scope")
  follow_up      True when the message kept the previous intent ("And in 2020?")
  source         which classifier decided: "embedding", "rules" or None
  confidence     embedding similarity of the winning intent (None if the rules decided)
  cache          the updated cache to store for the next message

HOW THE INTENT IS CHOSEN (the deployed design, chosen with evaluate_intents.py)
  1. embedding classifier on the MASKED message (names hidden)
  2. if it says "rephrase", the rule-based classifier gets a turn
  3. if both are unsure, status "rephrase": we ask the user, we never guess
"""
from . import rule_classifier
from .entities import EntityExtractor, merge_entities
from .intents import OUT_OF_SCOPE, allowed_slots, unmet_groups, question_for_group

REPHRASE_TEXT = ("I am not sure what you mean. Could you rephrase your question? "
                 "For example: \"How many wins did Hamilton have at Silverstone?\"")
CARRY_OVER = ("driver", "constructor")   # a NEW question keeps only who it is about


def _options(amb):
    return ", ".join(f"{i}) {c['label']}" for i, c in enumerate(amb["candidates"], 1))


class Understander:
    def __init__(self, data_dir="data", embedding="auto", extractor=None):
        """embedding: "auto" loads sentence-transformers, False uses rules only,
        or pass any object with .classify(message, previous_intent=None)."""
        self.ex = extractor or EntityExtractor(data_dir)
        if embedding == "auto":
            from .embedding_classifier import EmbeddingClassifier
            embedding = EmbeddingClassifier(masker=self.ex.mask)
        self.emb = embedding or None

    # ------------------------------------------------------------------ main
    def understand(self, message, cache=None):
        cache = cache or {}
        prev_intent = cache.get("intent")
        prev_entities = dict(cache.get("entities") or {})
        message = (message or "").strip()
        keep = {"intent": prev_intent, "entities": prev_entities}
        base = {"message": message, "intent": None, "status": "rephrase",
                "entities": prev_entities, "new_entities": {},
                "labels": self.ex.describe(prev_entities), "clarification": REPHRASE_TEXT,
                "ambiguous": [], "missing": [], "out_of_scope": False,
                "follow_up": False, "source": None, "confidence": None,
                "cache": keep}
        if not message:
            return base

        # 1) which intent?
        first = self.ex.resolve(message, intent=None)["new_entities"]
        hints = {"driver": "driver" in first or "driver_b" in first,
                 "constructor": "constructor" in first}
        intent = follow_up = source = confidence = None
        if self.emb is not None:
            c = self.emb.classify(message, previous_intent=prev_intent)
            if c["status"] == "ok":
                intent, follow_up, source, confidence = (
                    c["intent"], c["follow_up"], "embedding", c["best"])
        if intent is None:
            c = rule_classifier.classify(message, prev_intent, hints)
            if c["status"] == "ok":
                intent, follow_up, source = c["intent"], c["follow_up"], "rules"
        if intent is None:
            return base
        base.update(intent=intent, follow_up=bool(follow_up), source=source,
                    confidence=confidence)

        # 2) refuse out-of-scope (and do not let it replace the remembered intent)
        if intent == OUT_OF_SCOPE:
            base.update(status="ok", out_of_scope=True, clarification=None,
                        entities={}, labels={})
            return base

        # 3) which entities? a follow-up reuses the cache; a new question only
        #    keeps the driver/team, and only if its intent can use them
        if follow_up:
            use = prev_entities
        else:
            ok = allowed_slots(intent)
            use = {k: v for k, v in prev_entities.items() if k in CARRY_OVER and k in ok}
        r = self.ex.resolve(message, intent=intent, cache=use)
        base.update(status=r["status"], entities=r["entities"],
                    new_entities=r["new_entities"], labels=r["labels"],
                    clarification=r["clarification"], ambiguous=r["ambiguous"],
                    missing=r["missing"],
                    cache={"intent": intent, "entities": r["entities"]})
        return base

    # --------------------------------------------- answering "which one?"
    def answer(self, reply, pending):
        """
        The user replied ("Michael", "2") to an ambiguous result. Returns a new
        result: ok / missing, or still ambiguous (next name, or unclear reply).
        """
        amb_list = pending.get("ambiguous") or []
        if pending.get("status") != "ambiguous" or not amb_list:
            return pending
        amb = amb_list[0]
        choice = self.ex.pick_candidate(amb, reply)
        if choice is None:
            out = dict(pending)
            out["clarification"] = ("Sorry, I did not catch that. "
                                    f"Which one do you mean: {_options(amb)}?")
            return out

        intent = pending["intent"]
        entities = self.ex.apply_choice(pending["entities"], amb, choice)
        self.ex._derive_race(entities, intent)
        rest = amb_list[1:]
        out = dict(pending)
        out.update(entities=entities, labels=self.ex.describe(entities),
                   new_entities={**pending.get("new_entities", {}), amb["slot"]: choice["id"]},
                   ambiguous=rest, missing=[], clarification=None, status="ok")
        if rest:
            out["status"] = "ambiguous"
            out["clarification"] = (f"I found more than one match for \"{rest[0]['mention']}\". "
                                    f"Which one do you mean: {_options(rest[0])}?")
        else:
            missing = unmet_groups(intent, entities)
            if missing:
                out["status"], out["missing"] = "missing", missing
                out["clarification"] = question_for_group(missing[0])
        out["cache"] = {"intent": intent, "entities": entities}
        return out
