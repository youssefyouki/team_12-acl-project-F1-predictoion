"""
embedding_classifier.py - the EMBEDDING-SIMILARITY intent classifier
(Milestone 3, Member 1).

How it works, in simple words:
  1. Every example sentence of every intent (intent_examples.py) is turned
     into a vector (an embedding) by a sentence model. Done once, at start.
  2. A new message is embedded the same way and compared with every example
     using cosine similarity (1 = same meaning, 0 = unrelated).
  3. An intent's score is its BEST example (or the mean of its top-k).
  4. Two safety checks, both tuned on the labelled set:
       MIN_SCORE  the best intent must be at least this similar, else we do
                  not guess and ask the user to rephrase.
       MARGIN     the best intent must beat the second best by this much,
                  else the question is ambiguous ("Hamilton at Monza" could
                  be results or qualifying) and we ask to rephrase.
  5. out_of_scope is an intent with its OWN examples. A message is refused
     only when it is closest to those, never just because the score is low
     (low score = "rephrase").
  6. A short message that is not clearly any intent ("And in 2020?") is a
     follow-up and keeps the previous intent.
"""

import re

import numpy as np

from .intent_examples import EXAMPLES

MODEL_NAME = "all-MiniLM-L6-v2"
MIN_SCORE = 0.40       # chosen with evaluate_intents.py (threshold_sweep.csv); explain in the report
MARGIN = 0.03          # tune with evaluate_intents.py, then explain in the report
TOP_K = 1              # 1 = best example; 2-3 = mean of the best k examples
FOLLOW_UP_MAX_WORDS = 3    # an UNSURE message this short ("Norris?") is a follow-up
FOLLOW_UP_CEILING = 0.65   # a follow-up opener only counts if no intent is this clear

# "And in 2020?", "What about Norris?", "2021?"
FOLLOW_UP_LEAD = re.compile(r"^\s*(and|what about|how about|also|then|same for|what of)\b", re.I)
BARE_YEAR = re.compile(r"^\W*(in\s+)?(19|20)\d\d\W*$")


class SentenceEncoder:
    """Wraps sentence-transformers. Replaceable in tests by any object with
    an encode(list_of_str) -> 2D array method."""

    def __init__(self, model_name=MODEL_NAME):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), convert_to_numpy=True,
                                            normalize_embeddings=True,
                                            show_progress_bar=False))


def _unit(a):
    a = np.asarray(a, dtype=float)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(n == 0, 1, n)


class EmbeddingClassifier:
    def __init__(self, encoder=None, examples=None, min_score=MIN_SCORE,
                 margin=MARGIN, top_k=TOP_K, masker=None):
        # masker: text -> text, e.g. EntityExtractor.mask. It hides names so
        # the model compares the wording of the question, not who it is about.
        self.masker = masker or (lambda t: t)
        self.encoder = encoder or SentenceEncoder()
        self.min_score, self.margin, self.top_k = min_score, margin, top_k
        examples = examples or EXAMPLES
        self.intents, texts, owner = [], [], []
        for intent, sents in examples.items():
            self.intents.append(intent)
            for s in sents:
                texts.append(self.masker(s))
                owner.append(intent)
        self.owner = np.array(owner)
        self.matrix = _unit(self.encoder.encode(texts))      # examples x dims

    def scores(self, message):
        """Similarity per intent for one message."""
        v = _unit(self.encoder.encode([self.masker(message)]))[0]
        sims = self.matrix @ v
        out = {}
        for intent in self.intents:
            s = np.sort(sims[self.owner == intent])[::-1][: self.top_k]
            out[intent] = float(s.mean())
        return out

    def classify(self, message, previous_intent=None, min_score=None, margin=None):
        """Returns {"intent", "status", "follow_up", "scores", "best", "margin"}.
        status "ok" or "rephrase"."""
        return self.decide(self.scores(message), message, previous_intent,
                           min_score, margin)

    def decide(self, sc, message, previous_intent=None, min_score=None, margin=None):
        """Apply the thresholds to ready-made scores (used by the threshold sweep)."""
        min_score = self.min_score if min_score is None else min_score
        margin = self.margin if margin is None else margin
        ranked = sorted(sc.items(), key=lambda kv: kv[1], reverse=True)
        (best, b), (_, second) = ranked[0], ranked[1]
        gap = b - second
        info = {"scores": sc, "best": b, "margin": gap}

        unsure = b < min_score or gap < margin
        words = len(message.split())
        opener = bool(FOLLOW_UP_LEAD.match(message)) or bool(BARE_YEAR.match(message))
        # follow-up: an opener ("And in 2020?") with no clear intent, or a tiny
        # unsure message. A full unsure question ("Where was X born?") is NOT one.
        if previous_intent and (
                (opener and words <= 7 and b < FOLLOW_UP_CEILING)
                or (unsure and words <= FOLLOW_UP_MAX_WORDS)):
            return {"intent": previous_intent, "status": "ok",
                    "follow_up": True, **info}
        if unsure:
            return {"intent": None, "status": "rephrase",
                    "follow_up": False, **info}
        return {"intent": best, "status": "ok", "follow_up": False, **info}