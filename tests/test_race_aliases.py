"""Race-name aliases generated from the data: demonyms, city names, USA/US, dropped "Grand Prix"."""
from __future__ import annotations

import os

import pytest

from nlu.entities import EntityExtractor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def ex():
    return EntityExtractor(os.path.join(ROOT, "data"))


def _race(ex, text):
    r = ex.resolve(text, intent="race_circuit_facts")
    info = ex.race_info.get(r["entities"].get("race"))
    return r, (info[0], info[1]) if info else None


ALIASES = [
    ("Who won the Mexican Grand Prix 2021?", (2021, "Mexico City Grand Prix")),        # renamed
    ("Who won the Brazilian Grand Prix 2021?", (2021, "São Paulo Grand Prix")),        # renamed
    ("Who won the Sao Paulo Grand Prix 2019?", (2019, "Brazilian Grand Prix")),        # accent + old name
    ("Who won the USA Grand Prix 2022?", (2022, "United States Grand Prix")),
    ("Who won the US Grand Prix 2019?", (2019, "United States Grand Prix")),
    ("Who won the United States GP 2018?", (2018, "United States Grand Prix")),
    ("Imola 2020 winner?", (2020, "Emilia Romagna Grand Prix")),                       # circuit name
    ("Who won Spanish 2019?", (2019, "Spanish Grand Prix")),                           # "Grand Prix" dropped
    ("Who won the Great Britain Grand Prix 2022?", (2022, "British Grand Prix")),
    ("Who won in Mexico City in 2021?", (2021, "Mexico City Grand Prix")),             # city
    ("Who won the Dutch GP 2022?", (2022, "Dutch Grand Prix")),
    ("Who won Brazilian 2018?", (2018, "Brazilian Grand Prix")),                       # dropped + demonym
]


@pytest.mark.parametrize("text,expected", ALIASES, ids=[a[0] for a in ALIASES])
def test_alias_finds_the_race(ex, text, expected):
    r, race = _race(ex, text)
    assert r["status"] == "ok" and race == expected, (race, r["entities"])


def test_every_country_in_the_graph_has_alias_words(ex):
    assert ex.unresolved_aliases == []


def test_every_race_resolves_from_its_name_and_year(ex):
    """Generated check over all races in the data: '<race name> <year>' -> that race."""
    bad = []
    for rid, (year, name, _) in ex.race_info.items():
        r = ex.resolve("Who won the %s %d?" % (name, year), intent="race_circuit_facts")
        if r["entities"].get("race") != rid:
            bad.append((year, name))
    assert not bad, bad[:10]


def test_bare_race_stem_with_a_year_resolves_for_most_races(ex):
    """'<name without Grand Prix> <year>' (e.g. 'Spanish 2019'). The failures are real name
    collisions: 'South' is a driver, 'Pacific' a constructor, 'United States' a circuit key."""
    total = ok = 0
    for rid, (year, name, _) in ex.race_info.items():
        total += 1
        stem = name.replace("Grand Prix", "").strip()
        r = ex.resolve("Who won %s %d?" % (stem, year), intent="race_circuit_facts")
        ok += r["entities"].get("race") == rid
    assert ok / total >= 0.90, "%d/%d" % (ok, total)


@pytest.mark.parametrize("text", [
    "Is Hamilton British?",                       # nationality, not the British Grand Prix
    "What nationality is Alonso, Spanish or Italian?",
    "Which American drivers won the most?",
])
def test_nationality_words_are_not_races(ex, text):
    r = ex.resolve(text)
    assert "gp_name" not in r["entities"] and "race" not in r["entities"]


def test_a_race_that_never_existed_is_not_invented(ex):
    r, race = _race(ex, "Who won the European Grand Prix 2020?")      # last European GP was 2016
    assert race is None and r["status"] == "missing"
