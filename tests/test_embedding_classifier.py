"""Tests the LOGIC of the embedding classifier with a tiny fake encoder (a
bag-of-words vector), so they run without downloading the real model.
Run: python -m unittest tests.test_embedding_classifier -v
The real model is checked with check_embedding.py."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nlu.embedding_classifier import EmbeddingClassifier

EX = {
    "wins": ["how many wins", "number of victories"],
    "pit": ["fastest pit stop", "how many pit stops"],
    "out_of_scope": ["weather today", "tell me a joke"],
}
VOCAB = sorted({w for v in EX.values() for s in v for w in s.split()})


class BowEncoder:
    def encode(self, texts):
        return np.array([[1.0 if w in t.lower().split() else 0.0 for w in VOCAB]
                         + [0.01] for t in texts])


class EmbTests(unittest.TestCase):
    def setUp(self):
        self.c = EmbeddingClassifier(BowEncoder(), EX, min_score=0.5, margin=0.1)

    def test_closest_intent_wins(self):
        self.assertEqual(self.c.classify("how many wins")["intent"], "wins")
        self.assertEqual(self.c.classify("fastest pit stop")["intent"], "pit")

    def test_out_of_scope_needs_its_own_examples(self):
        r = self.c.classify("tell me a joke")
        self.assertEqual((r["intent"], r["status"]), ("out_of_scope", "ok"))

    def test_low_score_is_rephrase_not_out_of_scope(self):
        r = self.c.classify("zzz qqq xxx")
        self.assertEqual(r["status"], "rephrase")
        self.assertIsNone(r["intent"])

    def test_margin_tie_is_rephrase(self):
        # "wins pit" is equally close to a wins example and a pit example.
        # The score is above the minimum, so only the margin can reject it.
        r = self.c.classify("wins pit", min_score=0.3)
        self.assertLess(r["margin"], 0.1)
        self.assertEqual(r["status"], "rephrase")

    def test_follow_up_keeps_previous_intent(self):
        r = self.c.classify("and in 2020", previous_intent="wins")
        self.assertEqual((r["intent"], r["follow_up"]), ("wins", True))

    def test_follow_up_opener_beats_a_moderate_score(self):
        # "and in 2020?" can look a bit like some intent; the opener decides
        r = self.c.classify("and wins", previous_intent="pit")
        self.assertEqual((r["intent"], r["follow_up"]), ("pit", True))
        r = self.c.classify("2021?", previous_intent="pit")
        self.assertEqual((r["intent"], r["follow_up"]), ("pit", True))

    def test_long_unsure_question_is_not_a_follow_up(self):
        r = self.c.classify("zzz qqq xxx yyy www", previous_intent="pit")
        self.assertEqual(r["status"], "rephrase")
        self.assertFalse(r["follow_up"])

    def test_masker_is_applied_to_examples_and_messages(self):
        mask = lambda t: t.lower().replace("hamilton", "driver")
        c = EmbeddingClassifier(BowEncoder(), {"wins": ["how many wins driver"],
                                               "out_of_scope": ["tell me a joke"]},
                                min_score=0.5, margin=0.1, masker=mask)
        self.assertEqual(c.classify("how many wins Hamilton")["intent"], "wins")

    def test_confident_message_is_not_a_follow_up(self):
        r = self.c.classify("fastest pit stop", previous_intent="wins")
        self.assertEqual((r["intent"], r["follow_up"]), ("pit", False))

    def test_thresholds_can_be_overridden(self):
        r = self.c.classify("how many wins", min_score=1.1)
        self.assertEqual(r["status"], "rephrase")


if __name__ == "__main__":
    unittest.main(verbosity=2)