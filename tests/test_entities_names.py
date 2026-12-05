"""Name ambiguity: driver-vs-team by year, shared surnames, and two-driver comparisons."""
from __future__ import annotations

import os

import pytest

from nlu.entities import EntityExtractor
from nlu.understand import Understander

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def ex():
    return EntityExtractor(os.path.join(ROOT, "data"))


@pytest.fixture(scope="module")
def nlu():
    return Understander(os.path.join(ROOT, "data"), embedding=False)


def _name(ex, r, slot):
    etype = "constructor" if slot == "constructor" else "driver"
    return ex.names.get((etype, r["entities"].get(slot)))


# -- (a) a name that is both a driver and a team: the year decides ---------------------------

@pytest.mark.parametrize("text,slot,expected", [
    ("Brabham results in 1985", "constructor", "Brabham"),             # no driver Brabham raced in 1985
    ("Brabham results in 1960", "driver", "Jack Brabham"),             # the team did not exist yet
    ("McLaren results in 1962", "driver", "Bruce McLaren"),            # the team started in 1966
    ("Williams results in 1967", "driver", "Jonathan Williams"),       # the team started in the 1970s
])
def test_year_chooses_between_driver_and_team(ex, text, slot, expected):
    r = ex.resolve(text)
    assert r["status"] == "ok", r
    assert _name(ex, r, slot) == expected
    assert ("driver" in r["entities"]) != ("constructor" in r["entities"])


@pytest.mark.parametrize("text", [
    "Brabham results in 1990",       # Gary and David Brabham raced for the Brabham team
    "Fittipaldi results in 1976",     # Emerson Fittipaldi drove for his own team
    "McLaren results in 1968",       # Bruce McLaren drove for the McLaren team
])
def test_both_existed_that_year_asks(ex, text):
    r = ex.resolve(text)
    assert r["status"] == "ambiguous"
    labels = [c["label"] for c in r["ambiguous"][0]["candidates"]]
    assert any(l.endswith("(team)") for l in labels) and any(l.endswith("(driver)") for l in labels)


def test_answering_the_team_or_driver_question_sets_the_right_slot(ex):
    r = ex.resolve("Brabham results in 1990")
    amb = r["ambiguous"][0]
    team = next(c for c in amb["candidates"] if c["type"] == "constructor")
    out = ex.apply_choice(r["entities"], amb, team)
    assert "constructor" in out and "driver" not in out


def test_intent_follows_the_kind_of_name(nlu):
    d = nlu.understand("How many wins did McLaren have in 1962?", None)
    c = nlu.understand("How many wins did Brabham have in 1985?", None)
    assert d["intent"] == "driver_performance" and "driver" in d["entities"]
    assert c["intent"] == "constructor_performance" and "constructor" in c["entities"]


# -- (b) shared surnames ask unless the year or a first name resolves them --------------------

@pytest.mark.parametrize("text", [
    "How many starts has Andretti made?",
    "Show Rosberg's podium count",
    "Which circuits did Hill win at?",
    "List Schumacher's wins",
    "Did Verstappen ever win?",
])
def test_shared_surname_asks(ex, text):
    r = ex.resolve(text, intent="driver_performance")
    assert r["status"] == "ambiguous" and "driver" not in r["entities"], r


@pytest.mark.parametrize("text,expected", [
    ("Andretti results in 1993", "Michael Andretti"),
    ("Hill results in 1996", "Damon Hill"),
    ("Verstappen results in 1996", "Jos Verstappen"),
    ("Rosberg results in 2013", "Nico Rosberg"),
])
def test_year_resolves_a_shared_surname(ex, text, expected):
    r = ex.resolve(text, intent="driver_performance")
    assert r["status"] == "ok" and _name(ex, r, "driver") == expected, r


@pytest.mark.parametrize("text,expected", [
    ("Mario Andretti's wins", "Mario Andretti"),
    ("Michael Andretti's starts", "Michael Andretti"),
    ("Ralf Schumacher podiums", "Ralf Schumacher"),
    ("Keke Rosberg titles", "Keke Rosberg"),
])
def test_first_name_resolves_a_shared_surname(ex, text, expected):
    r = ex.resolve(text, intent="driver_performance")
    assert r["status"] == "ok" and _name(ex, r, "driver") == expected, r


def test_a_famous_driver_is_not_blocked_by_a_one_off_namesake(ex):
    r = ex.resolve("Hamilton wins", intent="driver_performance")      # Duncan Hamilton: 5 starts
    assert r["status"] == "ok" and _name(ex, r, "driver") == "Lewis Hamilton"


# -- (c) two driver names -> head_to_head ---------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Hamilton and Rosberg in 2015",
    "Alonso and Vettel in 2012",
    "Raikkonen or Massa in 2008",
    "Prost versus Senna 1989",
])
def test_two_driver_names_route_to_head_to_head(nlu, text):
    r = nlu.understand(text, None)
    assert r["intent"] == "head_to_head", r
    assert "driver" in r["entities"] and "driver_b" in r["entities"]


def test_two_names_with_an_ambiguous_one_still_route_to_head_to_head(nlu):
    r = nlu.understand("Schumacher and Hamilton in 2012", None)     # 2012: only Michael raced
    assert r["intent"] == "head_to_head"
    r2 = nlu.understand("Schumacher and Alonso in 2006", None)      # Michael and Ralf both raced
    assert r2["intent"] == "head_to_head" and r2["status"] == "ambiguous"


@pytest.mark.parametrize("text,intent", [
    ("Which teams did Alonso and Vettel drive for?", "driver_profile"),
    ("How many wins does Hamilton have?", "driver_performance"),
])
def test_other_questions_are_not_turned_into_head_to_head(nlu, text, intent):
    assert nlu.understand(text, None)["intent"] == intent
