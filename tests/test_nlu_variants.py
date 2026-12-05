"""Offline tests: variant detection, the strong-rule override and the points note."""
from __future__ import annotations

import pytest

from nlu.understand import detect_variant
from nlu import rule_classifier
from retrieval import _note_for, POINTS_NOTE


@pytest.mark.parametrize("intent,message,entities,expected", [
    ("head_to_head", "Compare Hamilton and Rosberg as teammates", {"driver": 1}, "teammates"),
    ("head_to_head", "Hamilton vs Verstappen", {"driver": 1}, None),
    ("race_circuit_facts", "Where is the Suzuka circuit located?", {"circuit": 22}, "location"),
    ("race_circuit_facts", "Who has the most wins at Monza?", {"circuit": 14}, "most_wins"),
    ("race_circuit_facts", "How many Formula 1 races have been held at Monza?", {"circuit": 14}, "race_count"),
    ("race_circuit_facts", "How many races has Monza hosted?", {"circuit": 14}, "race_count"),
    ("race_circuit_facts", "Who won the most races at Monza in 2019?", {"circuit": 14, "year": 2019}, None),
    ("qualifying_grid", "Average gap between qualifying and grid for Alonso at Spa", {"driver": 4, "circuit": 13}, "quali_gap"),
    ("qualifying_grid", "How many poles does Hamilton have?", {"driver": 1}, "poles"),
    ("qualifying_grid", "Who took pole at Silverstone in 2020?", {"circuit": 9, "year": 2020}, "pole_sitter"),
    ("season_history", "How many drivers competed in 2010?", {"year": 2010}, "driver_count"),
    ("season_history", "Which constructor won the most races in 2019?", {"year": 2019}, "constructor_wins"),
    ("driver_profile", "Which teams has Alonso driven for?", {"driver": 4}, "teams"),
    ("driver_profile", "What nationality is Norris?", {"driver": 846}, None),
])
def test_detect_variant(intent, message, entities, expected):
    assert detect_variant(intent, message, entities) == expected


@pytest.mark.parametrize("message", [
    "Which constructor won the most races in the 2019 season?",
    "Which team took the most victories in 2011?",
])
def test_strong_rule_routes_constructor_season_wins_to_season_history(message):
    assert rule_classifier.strong_intent(message) == "season_history"


@pytest.mark.parametrize("message", [
    "How many wins did Hamilton get in 2020?",      # ordinary question: no strong override
    "And what about in 2021?",
    "Hello",
])
def test_ordinary_questions_are_not_overridden(message):
    assert rule_classifier.strong_intent(message) in (None, "driver_performance", "out_of_scope")


def test_points_note_only_on_results_with_points():
    assert _note_for([{"season_points": 347.0}]) == POINTS_NOTE
    assert _note_for([{"a_points": 1, "b_points": 2}]) == POINTS_NOTE
    assert _note_for([{"wins": 3}]) == ""
    assert _note_for([]) == ""
