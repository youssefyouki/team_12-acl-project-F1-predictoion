"""Misspelled driver / constructor names, and the safeguard that asks when two names are close."""
from __future__ import annotations

import os

import pytest

pytest.importorskip("rapidfuzz")
from nlu.entities import EntityExtractor            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def ex():
    return EntityExtractor(os.path.join(ROOT, "data"))


# (misspelling kind, text, intent, slot, expected id)
TYPOS = [
    ("transposition", "Hamiltno wins in 2019", "driver_performance", "driver", 1),
    ("missing letter", "How many points did Verstapen score in 2023?", "driver_performance", "driver", 830),
    ("doubled letter", "Hammilton wins in 2019", "driver_performance", "driver", 1),
    ("wrong ending", "Norris versus Piastre in 2023", "head_to_head", "driver_b", 857),
    ("missing letter (team)", "How many wins did Ferari have in 2022?", "constructor_performance", "constructor", 6),
    ("wrong ending (team)", "How did Mclaran perform in 2021?", "constructor_performance", "constructor", 1),
]


@pytest.mark.parametrize("kind,text,intent,slot,expected", TYPOS, ids=[t[0] for t in TYPOS])
def test_misspelling_resolves_to_the_right_entity(ex, kind, text, intent, slot, expected):
    r = ex.resolve(text, intent=intent)
    assert r["entities"].get(slot) == expected, (r["status"], r["entities"])


def test_typo_of_an_ambiguous_surname_still_asks(ex):
    r = ex.resolve("How many wins does Schummacher have?", intent="driver_performance")
    assert r["status"] == "ambiguous" and "driver" not in r["entities"]


@pytest.mark.parametrize("text", [
    "Compare their results across the standings",
    "Which constructor won the most races in the 2019 season?",
    "What was the average gap between qualifying and grid position?",
])
def test_ordinary_words_are_not_turned_into_names(ex, text):
    r = ex.resolve(text, intent="season_history")
    assert not ({"driver", "driver_b", "constructor"} & set(r["entities"]))


# -- ambiguity safeguard on a tiny synthetic dataset -------------------------

def _tiny_data(tmp_path):
    def w(name, header, rows):
        (tmp_path / name).write_text(",".join(header) + "\n" +
                                     "\n".join(",".join(map(str, r)) for r in rows) + "\n",
                                     encoding="utf-8")
    w("drivers.csv", ["driverId", "driverRef", "number", "code", "forename", "surname", "dob",
                      "nationality"],
      [(1, "johnson", 1, "JOH", "Alan", "Johnson", "1980-01-01", "British"),
       (2, "johnsen", 2, "JSN", "Ben", "Johnsen", "1981-01-01", "Danish")])
    w("constructors.csv", ["constructorId", "constructorRef", "name", "nationality"],
      [(1, "alpha", "Alpha", "British")])
    w("circuits.csv", ["circuitId", "circuitRef", "name", "location", "country", "lat", "lng", "alt"],
      [(1, "monza", "Monza Circuit", "Monza", "Italy", 0, 0, 0)])
    w("races.csv", ["raceId", "year", "round", "circuitId", "name", "date", "time"],
      [(1, 2020, 1, 1, "Italian Grand Prix", "2020-01-01", "")])
    w("results.csv", ["raceId", "driverId", "constructorId"], [(1, 1, 1), (1, 2, 1)])
    return str(tmp_path)


def test_two_equally_close_names_are_ambiguous_not_guessed(tmp_path):
    ex = EntityExtractor(_tiny_data(tmp_path))
    r = ex.resolve("Johnsin wins in 2020", intent="driver_performance")   # between Johnson and Johnsen
    assert r["status"] == "ambiguous", r
    ids = {c["id"] for c in r["ambiguous"][0]["candidates"]}
    assert ids == {1, 2}


def test_a_clearly_closer_name_still_wins(tmp_path):
    ex = EntityExtractor(_tiny_data(tmp_path))
    r = ex.resolve("Johnsoon wins in 2020", intent="driver_performance")  # doubled letter -> Johnson
    assert r["status"] == "ok" and r["entities"]["driver"] == 1, r
