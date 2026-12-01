"""Out-of-scope guard: one test group per rule group, plus negatives and routing."""
from __future__ import annotations

import pytest

from nlu import out_of_scope_guard as g
from nlu.understand import Understander

CASES = {
    "nonf1_task": [
        "Compose a haiku about autumn leaves",
        "Please translate good morning into Italian",
        "Write some code that sorts a list of numbers",
        "What is the capital of Norway?",
    ],
    "price_money": [
        "What is the price of a grandstand seat?",
        "Where can I buy team merchandise?",
        "How much prize money does the winner receive?",
        "Show me cheap flights to Monza",
    ],
    "weather": [
        "Is it going to snow at the Canadian track?",
        "What was the humidity during qualifying?",
        "How windy is it in Baku?",
        "Did it storm during the Sunday race?",
    ],
    "staff_or_contract": [
        "Who owns the Williams team?",
        "Which engineers work for Alpine?",
        "When does Sainz's contract end?",
        "Any transfer news about Norris?",
    ],
    "telemetry_or_laps": [
        "Show the sector times from qualifying",
        "What was the speed trap reading at Monza?",
        "How fast is the DRS zone at Baku?",
        "Which tyre strategy did Hamilton use?",
    ],
    "speculation": [
        "Will Alonso quit racing next season?",
        "Who is going to be champion?",
        "Which team will dominate in 2026?",
        "Will Norris join Ferrari one day?",
    ],
}

ANSWERABLE = [
    "How many wins does Hamilton have?",
    "Who won the 2012 Belgian Grand Prix?",
    "What was the fastest pit stop at Spa in 2019?",
    "Which constructor won the most races in 2016?",
    "How did Red Bull perform at Silverstone?",
    "Which drivers moved teams between 2019 and 2020?",
]

PREDICTION = [
    "Who will be on the podium at Silverstone?",
    "Predict Alonso at Zandvoort",
    "What are Gasly's podium chances in Japan?",
    "Will Leclerc finish top three in 2025?",
    "Forecast Russell's result at Spa, podium or not?",
]


@pytest.mark.parametrize("group", list(CASES))
def test_each_group_catches_its_paraphrases(group):
    for q in CASES[group]:
        assert g.check(q) == group, "%r -> %r (expected %r)" % (q, g.check(q), group)


@pytest.mark.parametrize("q", ANSWERABLE)
def test_ordinary_questions_are_not_captured(q):
    assert g.check(q) is None


@pytest.mark.parametrize("q", PREDICTION)
def test_prediction_questions_are_not_captured_by_speculation(q):
    assert g.check(q) is None


def test_year_after_the_data_is_speculation_unless_it_is_a_prediction():
    assert g.check("Who won the 2031 Monaco Grand Prix?") == "speculation"
    assert g.check("Who won the 2023 Monaco Grand Prix?") is None
    assert g.check("Predict Norris at the 2026 Monaco Grand Prix") is None


@pytest.fixture(scope="module")
def rules_only():
    return Understander("data", embedding=False)


@pytest.mark.parametrize("q", [q for qs in CASES.values() for q in qs])
def test_guard_routes_to_out_of_scope(rules_only, q):
    r = rules_only.understand(q, None)
    assert r["intent"] == "out_of_scope" and r["out_of_scope"] is True and r["status"] == "ok"
    assert r["entities"] == {} and r["source"] == "guard" and r["out_of_scope_reason"]


@pytest.mark.parametrize("q", ["Who will be on the podium at Silverstone?",
                               "Predict Alonso at Zandvoort"])
def test_prediction_questions_still_route_to_podium_prediction(rules_only, q):
    assert rules_only.understand(q, None)["intent"] == "podium_prediction"


def test_guard_does_not_overwrite_the_remembered_intent(rules_only):
    first = rules_only.understand("How many wins does Hamilton have?", None)
    refused = rules_only.understand("Will Alonso quit racing next season?", first["cache"])
    assert refused["out_of_scope"] and refused["cache"] == first["cache"]
