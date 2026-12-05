"""Sanity tests for the rule-based classifier (run: python -m unittest tests.test_rule_classifier -v).
These use the brief's example questions plus follow-ups. The real evaluation
uses the separate labelled set (intent_test_set.csv)."""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nlu.rule_classifier import classify
from nlu.intents import INTENTS
from nlu.intent_examples import EXAMPLES


class RuleTests(unittest.TestCase):
    def test_every_intent_has_examples_and_rules(self):
        self.assertEqual(set(EXAMPLES), set(INTENTS))
        for intent, ex in EXAMPLES.items():
            self.assertGreaterEqual(len(ex), 6, intent)

    def test_brief_examples(self):
        cases = {
            "How many wins did Hamilton have at Silverstone before 2020?": "driver_performance",
            "How many podiums did Leclerc get in 2022?": "driver_performance",
            "How reliable was Williams between 2014 and 2021?": "constructor_performance",
            "Who finished ahead more often, Norris or Ricciardo at McLaren?": "head_to_head",
            "Who won the 2019 German Grand Prix?": "race_circuit_facts",
            "Which driver gained the most places from the grid at Monza in 2021?": "qualifying_grid",
            "What was the fastest pit stop at the 2023 Qatar Grand Prix?": "pitstops_strategy",
            "Which drivers changed teams between 2020 and 2021?": "season_history",
            "What nationality is Lando Norris?": "driver_profile",
            "Predict Norris at the 2024 Miami Grand Prix": "podium_prediction",
            "What is the weather like in Cairo today?": "out_of_scope",
        }
        for q, want in cases.items():
            r = classify(q)
            self.assertEqual((r["intent"], r["status"]), (want, "ok"), q)

    def test_entity_hint_separates_team_from_driver(self):
        q = "How many races did Ferrari win in 2004?"
        self.assertEqual(classify(q, hints={"constructor": True})["intent"], "constructor_performance")
        q = "How many races did Alonso win in 2004?"
        self.assertEqual(classify(q, hints={"driver": True})["intent"], "driver_performance")

    def test_follow_ups_keep_previous_intent(self):
        for q in ("And in 2020?", "What about Norris?", "2021?", "And at Monza?"):
            r = classify(q, previous_intent="driver_performance")
            self.assertEqual(r["intent"], "driver_performance", q)
            self.assertTrue(r["follow_up"], q)

    def test_follow_up_without_previous_asks_to_rephrase(self):
        self.assertEqual(classify("And in 2020?")["status"], "rephrase")

    def test_new_intent_overrides_previous(self):
        r = classify("What nationality is Norris?", previous_intent="driver_performance")
        self.assertEqual(r["intent"], "driver_profile")
        self.assertFalse(r["follow_up"])

    def test_gibberish_is_rephrase_not_out_of_scope(self):
        r = classify("Hamilton at Monza")
        self.assertEqual(r["status"], "rephrase")
        self.assertIsNone(r["intent"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
