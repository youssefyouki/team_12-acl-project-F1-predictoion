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


def _who(ex, r, slot="driver"):
    etype = "constructor" if slot == "constructor" else "driver"
    return ex.names.get((etype, r["entities"].get(slot)))


# (kind, text, intent, slot, expected name)
TYPOS = [
    ("transposition", "Hamiltno wins in 2019", "driver_performance", "driver", "Lewis Hamilton"),
    ("missing letter", "How many points did Verstapen score in 2023?", "driver_performance", "driver", "Max Verstappen"),
    ("doubled letter", "Hammilton wins in 2019", "driver_performance", "driver", "Lewis Hamilton"),
    ("wrong ending", "Norris versus Piastre in 2023", "head_to_head", "driver_b", "Oscar Piastri"),
    ("missing letter (team)", "How many wins did Ferari have in 2022?", "constructor_performance", "constructor", "Ferrari"),
    ("wrong ending (team)", "How did Mclaran perform in 2021?", "constructor_performance", "constructor", "McLaren"),
    # 6-letter names, one substituted / swapped letter
    ("6-letter substitution", "How many races did Alonzo win in 2012?", "driver_performance", "driver", "Fernando Alonso"),
    ("6-letter swap", "How many titles did Vettle win?", "driver_performance", "driver", "Sebastian Vettel"),
    ("6-letter substitution 2", "Gaslu results in 2020", "driver_performance", "driver", "Pierre Gasly"),
    # 5-letter short names
    ("5-letter wrong ending", "How many podiums did Masas get in 2008?", "driver_performance", "driver", "Felipe Massa"),
    ("5-letter substitution", "Wins for Sains in 2022", "driver_performance", "driver", "Carlos Sainz"),
    ("5-letter doubled", "How many races did Laudda win in 1977?", "driver_performance", "driver", "Niki Lauda"),
]


@pytest.mark.parametrize("kind,text,intent,slot,expected", TYPOS, ids=[t[0] for t in TYPOS])
def test_misspelling_resolves_to_the_right_entity(ex, kind, text, intent, slot, expected):
    r = ex.resolve(text, intent=intent)
    assert _who(ex, r, slot) == expected, (r["status"], r["entities"])


@pytest.mark.parametrize("text,names", [
    ("How many wins did Mussa have?", {"Felipe Massa", "Luigi Musso"}),       # one edit from both
    ("How many wins did Larifi have?", {"Nicola Larini", "Nicholas Latifi"}),
])
def test_a_typo_equally_close_to_two_drivers_asks(ex, text, names):
    r = ex.resolve(text, intent="driver_performance")
    assert r["status"] == "ambiguous" and "driver" not in r["entities"], r
    assert names <= {c["name"] for c in r["ambiguous"][0]["candidates"]}


def test_typo_of_an_ambiguous_surname_still_asks(ex):
    r = ex.resolve("How many wins does Schummacher have?", intent="driver_performance")
    assert r["status"] == "ambiguous" and "driver" not in r["entities"]


@pytest.mark.parametrize("text", [
    "Compare their results across the standings",
    "Which constructor won the most races in the 2019 season?",
    "What was the average gap between qualifying and grid position?",
    "How many career podiums does he have, taken over the whole period?",
    "Which drivers have started more races than they finished?",
])
def test_ordinary_words_are_not_turned_into_names(ex, text):
    r = ex.resolve(text, intent="season_history")
    assert not ({"driver", "driver_b", "constructor"} & set(r["entities"]))


# -- ambiguity safeguard on a tiny synthetic dataset -------------------------

def _tiny_data(tmp_path, names=(("Johnson", "Alan"), ("Johnsen", "Ben"))):
    def w(name, header, rows):
        (tmp_path / name).write_text(",".join(header) + "\n" +
                                     "\n".join(",".join(map(str, r)) for r in rows) + "\n",
                                     encoding="utf-8")
    w("drivers.csv", ["driverId", "driverRef", "number", "code", "forename", "surname", "dob",
                      "nationality"],
      [(i + 1, sur.lower(), i + 1, sur[:3].upper(), fore, sur, "1980-01-01", "British")
       for i, (sur, fore) in enumerate(names)])
    w("constructors.csv", ["constructorId", "constructorRef", "name", "nationality"],
      [(1, "alpha", "Alpha", "British")])
    w("circuits.csv", ["circuitId", "circuitRef", "name", "location", "country", "lat", "lng", "alt"],
      [(1, "monza", "Monza Circuit", "Monza", "Italy", 0, 0, 0)])
    races = [(r, 2000 + r, 1, 1, "Italian Grand Prix", "2000-01-01", "") for r in range(1, 21)]
    w("races.csv", ["raceId", "year", "round", "circuitId", "name", "date", "time"], races)
    w("results.csv", ["raceId", "driverId", "constructorId"],
      [(r[0], d + 1, 1) for r in races for d in range(len(names))])      # 20 starts each
    return str(tmp_path)


def test_two_equally_close_names_are_ambiguous_not_guessed(tmp_path):
    ex = EntityExtractor(_tiny_data(tmp_path))
    r = ex.resolve("Johnsin wins in 2005", intent="driver_performance")    # between Johnson and Johnsen
    assert r["status"] == "ambiguous", r
    assert {c["id"] for c in r["ambiguous"][0]["candidates"]} == {1, 2}


def test_five_letter_names_two_close_candidates_ask(tmp_path):
    ex = EntityExtractor(_tiny_data(tmp_path, names=(("Wolfe", "Al"), ("Wolff", "Bo"))))
    r = ex.resolve("Wolfa wins in 2005", intent="driver_performance")     # one edit from both
    assert r["status"] == "ambiguous", r


def test_a_clearly_closer_name_still_wins(tmp_path):
    ex = EntityExtractor(_tiny_data(tmp_path))
    r = ex.resolve("Johnsoon wins in 2005", intent="driver_performance")   # doubled letter -> Johnson
    assert r["status"] == "ok" and r["entities"]["driver"] == 1, r


def test_a_name_with_too_few_starts_is_not_matched_by_a_typo(tmp_path):
    """Obscure one-race drivers must not capture ordinary words ('career' ~ Carter)."""
    ex = EntityExtractor(_tiny_data(tmp_path, names=(("Carter", "Duane"),)))
    # shrink to 3 starts
    res = (tmp_path / "results.csv").read_text().splitlines()
    (tmp_path / "results.csv").write_text("\n".join(res[:4]) + "\n")
    ex = EntityExtractor(str(tmp_path))
    r = ex.resolve("How many career wins in 2005?", intent="driver_performance")
    assert "driver" not in r["entities"]
