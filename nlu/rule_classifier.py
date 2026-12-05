"""
rule_classifier.py - the RULE-BASED intent classifier (Milestone 3, Member 1).

How it works, in simple words:
  Every intent has a list of (regular expression, weight) rules. The message
  is lower-cased and each rule that matches adds its weight to that intent.
  The intent with the highest total wins. Several patterns per intent give
  paraphrase coverage ("how many wins", "number of victories", "X's wins").

  If nothing matches strongly, or two intents are almost tied, the answer is
  "rephrase" (we ask the user instead of guessing). A short message with no
  intent words ("And in 2020?") is a FOLLOW-UP: it keeps the previous intent.

Out of scope is NOT "nothing matched". It has its own rules (weather, lap
times, tyres, other topics), so a message is out of scope because it LOOKS
like something we cannot answer. A message with no clue at all is "rephrase".
"""

import re

from .intents import INTENTS, OUT_OF_SCOPE

MIN_SCORE = 2        # the best intent needs at least this much evidence
MIN_MARGIN = 1       # ... and must beat the second best by at least this
FOLLOW_UP_MAX_WORDS = 7

# (pattern, weight). Patterns run on the lower-cased message.
RULES = {
    "driver_performance": [
        (r"\bhow many (wins|victories|podiums?|points|races)\b", 3),
        (r"\bhow many times\b", 1),
        (r"\bnumber of (wins|victories|podiums?|points)\b", 3),
        (r"\b(wins?|won|victor(y|ies))\b", 1),
        (r"\bpodiums?\b", 2),
        (r"\bpoints\b", 1),
        (r"\baverage (finish|finishing|position)", 3),
        (r"\bcareer\b", 1),
        (r"\bresults?\b", 1),
        (r"\bfinish(ed)? (in )?(the )?(top|p\d|first|second|third)", 1),
    ],
    "constructor_performance": [
        (r"\breliab", 4),
        (r"\b(dnfs?|retire[ds]?|retirements?|breakdowns?|mechanical)\b", 3),
        (r"\bfinish(ing)? rate\b", 3),
        (r"\bfail(ed)? to finish\b", 3),
        (r"\b(constructors?|team|teams)\b", 1),
        (r"\bteam (wins|points)\b", 3),
        (r"\b(wins?|won|points)\b", 1),
    ],
    "head_to_head": [
        (r"\bhead[- ]?to[- ]?head\b", 5),
        (r"\b(ahead|behind)\b", 3),
        (r"\b(vs\.?|versus)\b", 4),
        (r"\b(better|faster|stronger) than\b", 3),
        (r"\b(beat|beats|outperform\w*|outqualif\w*)\b", 3),
        (r"\bteammates?\b", 2),
        (r"\bcompar(e|ed|ing|ison)\b", 3),
        (r"\bmore often\b", 1),
        (r"\bwhich of the two\b", 3),
    ],
    "race_circuit_facts": [
        (r"\b(most|all[- ]time) (wins|victories|races won)\b.*\b(at|in|of)\b", 3),
        (r"\bwho (has )?won the most (races )?(at|in)\b", 4),
        (r"\ball[- ]time (wins )?leader\b", 3),
        (r"\bwho won the .*(grand prix|gp)\b", 4),
        (r"\bwho won\b", 2),
        (r"\bwinners? of\b", 3),
        (r"\bwho was on the podium\b", 4),
        (r"\bpodium (at|of|in) the\b", 3),
        (r"\bgrand(s)? prix? (have been )?(held|hosted)\b", 4),
        (r"\b(host|hosts|hosted|held)\b", 2),
        (r"\b(circuit|track)\b", 1),
        (r"\b(located|location|where is|which country|what country)\b", 2),
        (r"\btell me about the .*(circuit|track)", 3),
        (r"\b(grand prix|gp)\b", 1),
    ],
    "qualifying_grid": [
        (r"\bqualif\w*", 4),
        (r"\bpoles?\b", 4),
        (r"\bpole positions?\b", 4),
        (r"\b(starting )?grid\b", 3),
        (r"\bstarting (position|slot|grid)\b", 3),
        (r"\bfront row\b", 3),
        (r"\bq[123]\b", 4),
        (r"\b(places|positions) gained\b", 4),
        (r"\bgain(ed|s)? (the )?(most )?(places|positions)\b", 4),
        (r"\bstarted (from|on|in)\b", 2),
    ],
    "pitstops_strategy": [
        (r"\bpit[- ]?stops?\b", 5),
        (r"\bpit(s|ted|ting)?\b", 4),
        (r"\bstops? per\b", 3),
        (r"\bnumber of stops\b", 3),
        (r"\bstrateg(y|ies)\b", 3),
        (r"\b(quickest|slowest|fastest) (pit|stop)", 3),
    ],
    "season_history": [
        (r"\b(which|what) (constructor|team)s?\b.*\b(most|won|wins|victor\w+)\b.*\b(season|year|(19|20)\d{2})\b", 6),
        (r"\b(changed|switched|swapped|moved)( to| teams)?\b.*\b(teams?|to \w+)\b", 3),
        (r"\bchanged teams\b", 4),
        (r"\b(move|moved|moves|switch\w*|chang\w*)\b.*\bto\b", 3),
        (r"\b(world )?champions?\b", 3),
        (r"\b(championship|title)\b", 2),
        (r"\bpoints (leader|table|standings?)\b", 4),
        (r"\b(top of|led|leader of) the (points|championship|table)\b", 4),
        (r"\bhow many drivers\b", 3),
        (r"\b(list|which) (the )?drivers (who )?(raced|took part|competed|drove)\b", 4),
        (r"\b(took part|competed|raced) in the \d{4} season\b", 3),
        (r"\b\w+ season\b", 1),
        (r"\bstandings\b", 3),
    ],
    "driver_profile": [
        (r"\bnationality\b", 5),
        (r"\b(born|birth|birthday|date of birth|how old)\b", 5),
        (r"\b(driver|racing|car) number\b", 4),
        (r"\bwhat number\b", 4),
        (r"\bwhich teams? (has|did|have)\b.*\b(driven|drive|raced) for\b", 5),
        (r"\b(debut|first season|last season|final season)\b", 4),
        (r"\bwhere is .* from\b", 5),
        (r"\bwhich country is .* from\b", 5),
    ],
    "podium_prediction": [
        (r"\bpredict\w*", 5),
        (r"\bpodium (chances?|probability|odds|model)", 5),
        (r"\b(chances?|probability|odds|likely|likelihood)\b.*\bpodium", 5),
        (r"\bwill .{1,40}(finish|get|be|make|reach).{0,15}(on )?(the )?(podium|top (three|3))", 5),
        (r"\b(who|which drivers?)\b.{0,15}\b(will|would|is likely to|are likely to)\b.{0,25}\bpodium\b", 6),
        (r"\bhow likely\b", 3),
        (r"\bstarting (from )?(p|grid )?\d+(st|nd|rd|th)?\b.*\b(podium|chance)", 3),
        (r"\brun the (podium )?model\b", 5),
    ],
    OUT_OF_SCOPE: [
        (r"\b(weather|rain|raining|temperature|forecast)\b", 5),
        (r"\blap ?times?\b", 5),
        (r"\bfastest laps?\b", 5),
        (r"\b(tyres?|tires?|compound)\b", 5),
        (r"\b(news|rumou?rs?|latest)\b", 4),
        (r"\b(salary|earn|net worth|money|contract|sponsors?)\b", 5),
        (r"\b(top speed|how fast|horsepower|engine (spec|size)|aerodynamic)", 5),
        (r"\b(this year|next year|tomorrow|next season)\b.*\b(win|champion)", 4),
        (r"\bwho (will|would|is going to) win\b", 5),
        (r"\b(president|capital of|prime minister|recipe|cook\w*|joke|movie|film|song|music)\b", 6),
        (r"\b(football|soccer|basketball|tennis|bitcoin|stock market)\b", 6),
        (r"\b(who are you|your name|how are you)\b", 5),
        (r"^(hi|hello|hey|thanks|thank you)\b", 5),
    ],
}

COMPILED = {intent: [(re.compile(p), w) for p, w in rules]
            for intent, rules in RULES.items()}

FOLLOW_UP_LEAD = re.compile(r"^\s*(and|what about|how about|also|then|same for|what of)\b")


def score(message):
    """Total weight per intent for one message."""
    text = message.lower()
    scores = {}
    for intent, rules in COMPILED.items():
        scores[intent] = sum(w for rx, w in rules if rx.search(text))
    return scores


STRONG_SCORE = 6     # a rule match this heavy ...
STRONG_MARGIN = 3    # ... and this far ahead of the runner-up overrides the embedding


def strong_intent(message):
    """The intent when the rules are very sure of it, else None."""
    ranked = sorted(score(message).items(), key=lambda kv: kv[1], reverse=True)
    (best, b), (_, second) = ranked[0], ranked[1]
    return best if b >= STRONG_SCORE and b - second >= STRONG_MARGIN else None


def classify(message, previous_intent=None, hints=None):
    """
    Returns {"intent", "status", "follow_up", "scores"}.
      status "ok"        confident
      status "rephrase"  not sure, ask the user to rephrase

    hints (optional) = what the entity extractor found, e.g.
      {"driver": True, "constructor": False}. Words like "wins" or "points"
      fit both a driver and a team, so the entity type breaks the tie.
    """
    scores = score(message)
    h = hints or {}
    both = scores["driver_performance"] or scores["constructor_performance"]
    if both and h.get("constructor") and not h.get("driver"):
        scores["constructor_performance"] += 3          # a team was named
        scores["driver_performance"] = max(0, scores["driver_performance"] - 2)
    elif both and h.get("driver") and not h.get("constructor"):
        scores["driver_performance"] += 2               # a driver was named
        scores["constructor_performance"] = max(0, scores["constructor_performance"] - 2)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, best_s), (_, second_s) = ranked[0], ranked[1]
    words = len(message.split())

    weak = best_s < MIN_SCORE + 1               # no real intent words
    if previous_intent and (
            best_s == 0
            or (FOLLOW_UP_LEAD.match(message.lower()) and weak)
            or (words <= FOLLOW_UP_MAX_WORDS and best_s <= 1)):
        return {"intent": previous_intent, "status": "ok",
                "follow_up": True, "scores": scores}

    if best_s < MIN_SCORE or (best_s - second_s) < MIN_MARGIN:
        return {"intent": None, "status": "rephrase",
                "follow_up": False, "scores": scores}
    return {"intent": best, "status": "ok", "follow_up": False, "scores": scores}
