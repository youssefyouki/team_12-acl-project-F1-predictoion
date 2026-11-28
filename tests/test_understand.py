"""Tests the hand-off function on the fake dataset with a stand-in embedding
classifier (so no model download). Run: python -m unittest tests.test_understand -v"""
import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nlu.understand import Understander
from tests.test_entities import build_fake_data


class FakeEmb:
    """Pretends to be the embedding classifier with a few keyword behaviours."""
    def classify(self, message, previous_intent=None):
        low = message.lower()
        if low.startswith(("and ", "what about")):
            if previous_intent:
                return {"intent": previous_intent, "status": "ok", "follow_up": True, "best": 0.5}
            return {"intent": None, "status": "rephrase", "follow_up": False, "best": 0.3}
        for key, intent in (("weather", "out_of_scope"), ("born", "driver_profile"),
                            ("podiums", "driver_performance"), ("wins", "driver_performance")):
            if key in low:
                return {"intent": intent, "status": "ok", "follow_up": False, "best": 0.8}
        return {"intent": None, "status": "rephrase", "follow_up": False, "best": 0.3}


class UnderstandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        build_fake_data(cls.tmp.name)
        cls.u = Understander(cls.tmp.name, embedding=FakeEmb())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ok(self):
        r = self.u.understand("How many podiums did Hamilton get in 2021?")
        self.assertEqual((r["intent"], r["status"], r["source"]), ("driver_performance", "ok", "embedding"))
        self.assertEqual(r["entities"], {"driver": 1, "year": 2021})
        self.assertIsNone(r["clarification"])
        self.assertEqual(r["cache"], {"intent": "driver_performance", "entities": {"driver": 1, "year": 2021}})

    def test_rules_take_over_when_embedding_refuses(self):
        r = self.u.understand("Hamilton vs Norris")
        self.assertEqual((r["intent"], r["source"], r["status"]), ("head_to_head", "rules", "ok"))
        self.assertEqual((r["entities"]["driver"], r["entities"]["driver_b"]), (1, 8))

    def test_both_unsure_asks_to_rephrase(self):
        r = self.u.understand("asdf qwer")
        self.assertEqual((r["status"], r["intent"]), ("rephrase", None))
        self.assertIn("rephrase", r["clarification"])

    def test_empty_message(self):
        self.assertEqual(self.u.understand("   ")["status"], "rephrase")

    def test_out_of_scope_is_refused_and_not_remembered(self):
        first = self.u.understand("How many wins did Hamilton have in 2021?")
        r = self.u.understand("What is the weather in Cairo?", first["cache"])
        self.assertTrue(r["out_of_scope"])
        self.assertEqual((r["intent"], r["status"]), ("out_of_scope", "ok"))
        self.assertEqual(r["cache"], first["cache"])          # cache untouched

    def test_follow_up_keeps_intent_and_changes_one_slot(self):
        first = self.u.understand("How many podiums did Hamilton get in 2021?")
        r = self.u.understand("And in 2020?", first["cache"])
        self.assertTrue(r["follow_up"])
        self.assertEqual((r["intent"], r["entities"]), ("driver_performance", {"driver": 1, "year": 2020}))
        r = self.u.understand("What about Norris?", r["cache"])
        self.assertEqual(r["entities"], {"driver": 8, "year": 2020})

    def test_new_question_does_not_inherit_old_year(self):
        first = self.u.understand("How many podiums did Hamilton get in 2021?")
        r = self.u.understand("Where was Hamilton born?", first["cache"])
        self.assertEqual((r["intent"], r["follow_up"]), ("driver_profile", False))
        self.assertEqual(r["entities"], {"driver": 1})

    def test_missing_then_answered_by_a_name(self):
        r1 = self.u.understand("How many wins did he get?")
        self.assertEqual((r1["status"], r1["clarification"]), ("missing", "Which driver do you mean?"))
        r2 = self.u.understand("Hamilton", r1["cache"])
        self.assertEqual((r2["status"], r2["intent"]), ("ok", "driver_performance"))
        self.assertEqual(r2["entities"]["driver"], 1)

    def test_pronoun_uses_cached_driver(self):
        first = self.u.understand("How many wins did Hamilton have in 2021?")
        r = self.u.understand("How many wins did he get?", first["cache"])
        self.assertEqual((r["status"], r["entities"]["driver"]), ("ok", 1))

    def test_ambiguous_then_answered(self):
        r = self.u.understand("How many wins did Schumacher have?")
        self.assertEqual(r["status"], "ambiguous")
        self.assertIn("Michael Schumacher", r["clarification"])
        unclear = self.u.answer("schumacher", r)
        self.assertEqual(unclear["status"], "ambiguous")
        self.assertIn("Sorry", unclear["clarification"])
        done = self.u.answer("Michael", r)
        self.assertEqual((done["status"], done["entities"]["driver"]), ("ok", 3))
        self.assertEqual(done["cache"]["entities"]["driver"], 3)
        self.assertEqual(self.u.answer("2", r)["entities"]["driver"], r["ambiguous"][0]["candidates"][1]["id"])

    def test_rules_only_mode(self):
        u = Understander(self.tmp.name, embedding=False)
        r = u.understand("What nationality is Norris?")
        self.assertEqual((r["intent"], r["source"]), ("driver_profile", "rules"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
