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
import re

from . import out_of_scope_guard, rule_classifier
from .entities import EntityExtractor, merge_entities
from .intents import OUT_OF_SCOPE, allowed_slots, unmet_groups, question_for_group

REPHRASE_TEXT = ("I am not sure what you mean. Could you rephrase your question? "
                 "For example: \"How many wins did Hamilton have at Silverstone?\"")
CARRY_OVER = ("driver", "constructor")   # a NEW question keeps only who it is about


def detect_variant(intent, message, entities):
    """Pick the sub-template ("variant") from general wording; None = default query."""
    m = message.lower()
    if intent == "head_to_head" and re.search(r"\bteam-?mates?\b", m):
        return "teammates"
    if intent == "race_circuit_facts" and "circuit" in entities:
        if (re.search(r"\bhow many\b.*\b(races|grands? prix|gps)\b", m)
                and re.search(r"\b(held|hosted|taken place|run)\b", m)):
            return "race_count"
        if re.search(r"\b(where is|located|location|which (country|city)|what (country|city))\b", m):
            return "location"
        if (re.search(r"\b(most|all[- ]time|leader|winningest)\b", m)
                and re.search(r"\b(wins?|won|victor\w+)\b", m) and "year" not in entities):
            return "most_wins"
    if (intent == "qualifying_grid" and "driver" in entities
            and re.search(r"\b(gap|difference)\b", m) and re.search(r"\bqualif\w*", m)
            and re.search(r"\b(grid|starting)\b", m)):
        return "quali_gap"
    if intent == "qualifying_grid" and re.search(r"\bpoles?\b|\bpole position", m):
        if "driver" in entities:
            return "poles"
        if "circuit" in entities and "year" in entities:
            return "pole_sitter"
    if intent == "season_history":
        if re.search(r"\b(how many|number of) drivers\b", m):
            return "driver_count"
        if re.search(r"\b(which|what) (constructor|team)s?\b.*\b(won|wins|victor\w+)\b", m):
            return "constructor_wins"
    if intent == "driver_profile" and re.search(r"\bteams?\b", m):
        return "teams"
    return None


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

        # 0) questions the graph cannot answer are refused before any classifier runs
        reason = out_of_scope_guard.check(message)
        if reason:
            base.update(intent=OUT_OF_SCOPE, status="ok", out_of_scope=True,
                        clarification=None, entities={}, labels={}, source="guard",
                        out_of_scope_reason=reason)
            return base

        # 1) which intent?
        res_first = self.ex.resolve(message, intent=None)
        first = res_first["new_entities"]
        # a name that is still ambiguous counts too, when all its candidates are one type
        amb = res_first["ambiguous"]
        amb_driver = [a for a in amb if {c["type"] for c in a["candidates"]} == {"driver"}]
        amb_team = [a for a in amb if {c["type"] for c in a["candidates"]} == {"constructor"}]
        driver_mentions = ({k for k in ("driver", "driver_b") if k in first}
                           | {a["slot"] for a in amb_driver if a["slot"] in ("driver", "driver_b")})
        hints = {"driver": bool(driver_mentions),
                 "constructor": "constructor" in first or bool(amb_team)}
        intent = follow_up = source = confidence = None
        if self.emb is not None:
            c = self.emb.classify(message, previous_intent=prev_intent)
            if c["status"] == "ok":
                intent, follow_up, source, confidence = (
                    c["intent"], c["follow_up"], "embedding", c["best"])
        # A strong, unambiguous rule match beats the embedding (embeddings blur
        # near-identical intents such as season_history vs race_circuit_facts).
        strong = rule_classifier.strong_intent(message)
        if strong and strong != intent and not (intent == OUT_OF_SCOPE and not follow_up):
            intent, follow_up, source, confidence = strong, False, "rules", None
        if intent is None:
            c = rule_classifier.classify(message, prev_intent, hints)
            if c["status"] == "ok":
                intent, follow_up, source = c["intent"], c["follow_up"], "rules"
        # Two driver names joined by and / or / vs / against ("Hamilton and Rosberg in
        # 2015") are a comparison, whatever else the classifier thought
        if (len(driver_mentions) >= 2 and intent in (None, "driver_performance")
                and re.search(r"\b(and|or|vs\.?|versus|against|with|than)\b", message.lower())):
            intent, follow_up, source, confidence = "head_to_head", False, "rules", None
        # The kind of name decides between the two "how did X do" intents:
        # a driver name is never a constructor question and vice versa
        if intent in ("driver_performance", "constructor_performance") \
                and hints["driver"] != hints["constructor"]:
            intent = "driver_performance" if hints["driver"] else "constructor_performance"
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
        names_driver = bool(driver_mentions)
        names_team = "constructor" in first or bool(amb_team)
        use = dict(use)
        if names_driver and not names_team:
            use.pop("constructor", None)
        elif names_team and not names_driver:
            use.pop("driver", None)
         
        r = self.ex.resolve(message, intent=intent, cache=use)
        variant = detect_variant(intent, message, r["entities"])
        if variant:
            r["entities"] = {**r["entities"], "variant": variant}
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
