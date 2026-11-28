"""
Tests for the entity extractor (Member 1).

They run on a SMALL FAKE dataset that is built automatically in a temporary
folder, so you do not need the real CSV files to run them.
The fake data is designed to contain the tricky cases:
  - two Hamiltons (Lewis is far more prominent than Duncan)
  - three Schumachers (really ambiguous)
  - two Verstappens (ambiguous)
  - "Williams" is a team AND a driver, "Stewart" is a team AND a driver
  - names with accents (Raikkonen)

Run from the project folder (cmd.exe):
    python -m unittest tests.test_entities -v
"""

import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nlu.entities import EntityExtractor, merge_entities, normalize, compact, parse_years  # noqa: E402

try:
    import rapidfuzz  # noqa: F401
    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False


# --------------------------------------------------------------------------
# Fake dataset
# --------------------------------------------------------------------------
DRIVERS = [
    # id, ref, forename, surname, first season, last season, constructor id
    (1, "hamilton", "Lewis", "Hamilton", 2007, 2022),
    (2, "duncan_hamilton", "Duncan", "Hamilton", 1951, 1958),
    (3, "michael_schumacher", "Michael", "Schumacher", 1991, 2012),
    (4, "ralf_schumacher", "Ralf", "Schumacher", 1997, 2007),
    (5, "mick_schumacher", "Mick", "Schumacher", 2021, 2022),
    (6, "max_verstappen", "Max", "Verstappen", 2015, 2022),
    (7, "jos_verstappen", "Jos", "Verstappen", 1994, 2003),
    (8, "norris", "Lando", "Norris", 2019, 2022),
    (9, "ricciardo", "Daniel", "Ricciardo", 2011, 2022),
    (10, "raikkonen", "Kimi", "R\u00e4ikk\u00f6nen", 2001, 2021),
    (11, "jonathan_williams", "Jonathan", "Williams", 1967, 1967),
    (12, "stewart", "Jackie", "Stewart", 1965, 1973),
    (13, "leclerc", "Charles", "Leclerc", 2018, 2022),
    (14, "driver", "Paddy", "Driver", 1959, 1963),
]
# driver id -> constructor id (a simple fixed team per driver)
DRIVER_TEAM = {1: 3, 2: 5, 3: 5, 4: 4, 5: 6, 6: 1, 7: 4, 8: 3, 9: 1, 10: 5,
               11: 4, 12: 5, 13: 5, 14: 4}
CONSTRUCTORS = [
    (1, "red_bull", "Red Bull"),
    (2, "mercedes", "Mercedes"),
    (3, "mclaren", "McLaren"),
    (4, "williams", "Williams"),
    (5, "ferrari", "Ferrari"),
    (6, "haas", "Haas F1 Team"),
    (7, "stewart", "Stewart"),
    (8, "alpine", "Alpine F1 Team"),
]
CIRCUITS = [
    (1, "silverstone", "Silverstone Circuit", "Silverstone", "UK"),
    (2, "monza", "Autodromo Nazionale di Monza", "Monza", "Italy"),
    (3, "monaco", "Circuit de Monaco", "Monte-Carlo", "Monaco"),
    (4, "red_bull_ring", "Red Bull Ring", "Spielberg", "Austria"),
    (5, "americas", "Circuit of the Americas", "Austin", "USA"),
    (6, "hockenheimring", "Hockenheimring", "Hockenheim", "Germany"),
]
GRANDS_PRIX = [  # name, circuit id
    ("British Grand Prix", 1),
    ("Italian Grand Prix", 2),
    ("Monaco Grand Prix", 3),
    ("German Grand Prix", 6),
]


def build_fake_data(folder):
    pd.DataFrame(
        [(i, ref, "\\N", "\\N", fn, sn, "1980-01-01", "x", "u")
         for i, ref, fn, sn, _, _ in DRIVERS],
        columns=["driverId", "driverRef", "number", "code", "forename",
                 "surname", "dob", "nationality", "url"],
    ).to_csv(os.path.join(folder, "drivers.csv"), index=False, encoding="utf-8")

    pd.DataFrame(
        [(i, ref, name, "x", "u") for i, ref, name in CONSTRUCTORS],
        columns=["constructorId", "constructorRef", "name", "nationality", "url"],
    ).to_csv(os.path.join(folder, "constructors.csv"), index=False, encoding="utf-8")

    pd.DataFrame(
        [(i, ref, name, loc, country, 0.0, 0.0, "\\N", "u")
         for i, ref, name, loc, country in CIRCUITS],
        columns=["circuitId", "circuitRef", "name", "location", "country",
                 "lat", "lng", "alt", "url"],
    ).to_csv(os.path.join(folder, "circuits.csv"), index=False, encoding="utf-8")

    races, rid = [], 1
    for year in range(1950, 2023):
        for name, cid in GRANDS_PRIX:
            races.append((rid, year, 1, cid, name, f"{year}-06-01", "\\N", "u"))
            rid += 1
        if year >= 2014:
            races.append((rid, year, 1, 4, "Austrian Grand Prix", f"{year}-07-01", "\\N", "u"))
            rid += 1
    races_df = pd.DataFrame(races, columns=["raceId", "year", "round", "circuitId",
                                            "name", "date", "time", "url"])
    races_df.to_csv(os.path.join(folder, "races.csv"), index=False, encoding="utf-8")

    rows, res_id = [], 1
    for r in races.__iter__():
        race_id, year, _, _, name, *_ = r
        for did, _, _, _, lo, hi in DRIVERS:
            if lo <= year <= hi:
                if did == 2 and name != "British Grand Prix":     # Duncan: British GP only
                    continue
                rows.append((res_id, race_id, did, DRIVER_TEAM[did]))
                res_id += 1
        if 1978 <= year <= 2022:                                  # Williams (team) is big
            for filler in (101, 102):
                rows.append((res_id, race_id, filler, 4))
                res_id += 1
        if 1997 <= year <= 1999:                                  # Stewart (team) is smaller
            for filler in (103, 104):
                rows.append((res_id, race_id, filler, 7))
                res_id += 1
    pd.DataFrame(rows, columns=["resultId", "raceId", "driverId", "constructorId"]
                 ).to_csv(os.path.join(folder, "results.csv"), index=False)


# --------------------------------------------------------------------------
class EntityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        build_fake_data(cls.tmp.name)
        cls.ex = EntityExtractor(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def race_id(self, gp, year):
        return self.ex.gp_races[(gp, year)]

    # ---------------------------------------------------------- normalisation
    def test_normalize_and_compact(self):
        self.assertEqual(normalize("R\u00e4ikk\u00f6nen"), "raikkonen")
        self.assertEqual(compact("Red-Bull"), "redbull")

    # ----------------------------------------------------------- years
    def test_parse_years(self):
        cases = {
            "in 2021": {"year": 2021},
            "between 2014 and 2021": {"year_from": 2014, "year_to": 2021},
            "from 2014 to 2021": {"year_from": 2014, "year_to": 2021},
            "2014-2021": {"year_from": 2014, "year_to": 2021},
            "before 2020": {"year_to": 2019},
            "after 2015": {"year_from": 2016},
            "since 2015": {"year_from": 2015},
            "up to 2019": {"year_to": 2019},
            "2020 and 2021": {"year_from": 2020, "year_to": 2021},
            "no year here": {},
            "top 5 finishers": {},
        }
        for text, expected in cases.items():
            self.assertEqual(parse_years(text), expected, text)

    # ----------------------------------------------------------- drivers
    def test_hamilton_resolves_to_lewis(self):
        r = self.ex.resolve("How many wins did Hamilton have at Silverstone before 2020?",
                            intent="driver_performance")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["entities"]["driver"], 1)
        self.assertEqual(r["entities"]["circuit"], 1)
        self.assertEqual(r["entities"]["year_to"], 2019)

    def test_schumacher_is_ambiguous(self):
        r = self.ex.resolve("How many wins did Schumacher have?", intent="driver_performance")
        self.assertEqual(r["status"], "ambiguous")
        amb = r["ambiguous"][0]
        self.assertEqual(amb["slot"], "driver")
        self.assertEqual({c["id"] for c in amb["candidates"]}, {3, 4, 5})
        self.assertIn("Michael Schumacher", r["clarification"])
        self.assertNotIn("driver", r["entities"])        # nothing guessed

    def test_season_in_message_resolves_schumacher(self):
        r = self.ex.resolve("How many points did Schumacher score in 2021?",
                            intent="driver_performance")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["entities"]["driver"], 5)     # only Mick raced in 2021

    def test_verstappen_is_ambiguous(self):
        r = self.ex.resolve("Verstappen wins in 2005", intent="driver_performance")
        # only Jos raced in 2005? he stopped in 2003 -> filter keeps all -> ambiguous
        self.assertEqual(r["status"], "ambiguous")

    def test_full_name(self):
        r = self.ex.resolve("Michael Schumacher at Monza", intent="driver_performance")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["entities"]["driver"], 3)
        self.assertEqual(r["entities"]["circuit"], 2)

    def test_accents(self):
        for text in ("Raikkonen wins in 2005", "R\u00e4ikk\u00f6nen wins in 2005"):
            r = self.ex.resolve(text, intent="driver_performance")
            self.assertEqual(r["entities"]["driver"], 10, text)

    @unittest.skipUnless(HAS_RAPIDFUZZ, "rapidfuzz not installed")
    def test_typo(self):
        r = self.ex.resolve("Hamiltn wins in 2019", intent="driver_performance")
        self.assertEqual(r["entities"]["driver"], 1)

    def test_pick_candidate_and_apply_choice(self):
        r = self.ex.resolve("Schumacher wins", intent="driver_performance")
        amb = r["ambiguous"][0]
        self.assertEqual(self.ex.pick_candidate(amb, "Michael")["id"], 3)
        self.assertEqual(self.ex.pick_candidate(amb, "ralf")["id"], 4)
        self.assertEqual(self.ex.pick_candidate(amb, "2")["id"], amb["candidates"][1]["id"])
        self.assertIsNone(self.ex.pick_candidate(amb, "schumacher"))   # still unclear
        chosen = self.ex.pick_candidate(amb, "Mick")
        entities = self.ex.apply_choice(r["entities"], amb, chosen)
        self.assertEqual(entities["driver"], 5)

    # ----------------------------------------------------------- teams
    def test_constructor_with_intent(self):
        r = self.ex.resolve("How reliable was Williams between 2014 and 2021?",
                            intent="constructor_performance")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["entities"]["constructor"], 4)
        self.assertEqual((r["entities"]["year_from"], r["entities"]["year_to"]), (2014, 2021))
        self.assertNotIn("driver", r["entities"])

    def test_constructor_aliases(self):
        r = self.ex.resolve("redbull wins in 2021", intent="constructor_performance")
        self.assertEqual(r["entities"]["constructor"], 1)
        r = self.ex.resolve("Mercedes AMG points in 2020", intent="constructor_performance")
        self.assertEqual(r["entities"]["constructor"], 2)
        r = self.ex.resolve("Haas results in 2022", intent="constructor_performance")
        self.assertEqual(r["entities"]["constructor"], 6)        # "Haas F1 Team"

    def test_team_vs_driver_same_name(self):
        # Stewart is a driver (36 races) and a team (24): too close, so ask
        r = self.ex.resolve("Stewart results")
        self.assertEqual(r["status"], "ambiguous")
        kinds = {c["type"] for c in r["ambiguous"][0]["candidates"]}
        self.assertEqual(kinds, {"driver", "constructor"})
        # ...but a team question settles it
        r = self.ex.resolve("How reliable was Stewart?", intent="constructor_performance")
        self.assertEqual(r["entities"]["constructor"], 7)

    # ----------------------------------------------------------- circuits
    def test_longest_name_wins(self):
        r = self.ex.resolve("Who won at the Red Bull Ring in 2019?", intent="race_circuit_facts")
        self.assertEqual(r["entities"]["circuit"], 4)
        self.assertNotIn("constructor", r["entities"])           # not the team

    def test_circuit_by_city(self):
        r = self.ex.resolve("pole positions at Monte Carlo in 2019", intent="qualifying_grid")
        self.assertEqual(r["entities"]["circuit"], 3)

    def test_circuit_alias(self):
        r = self.ex.resolve("winners at COTA", intent="race_circuit_facts")
        self.assertEqual(r["entities"]["circuit"], 5)

    # ----------------------------------------------------------- races
    def test_race_from_name_and_year(self):
        r = self.ex.resolve("Who won the 2019 German Grand Prix?", intent="race_circuit_facts")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["entities"]["race"], self.race_id("German Grand Prix", 2019))
        self.assertEqual(r["entities"]["circuit"], 6)
        self.assertEqual(r["entities"]["year"], 2019)

    def test_grand_prix_without_year_asks_for_year(self):
        r = self.ex.resolve("Who won the German Grand Prix?", intent="race_circuit_facts")
        self.assertEqual(r["status"], "missing")
        self.assertIn("Which year", r["clarification"])

    def test_word_driver_is_not_the_surname_driver(self):
        # real-data bug: "driver" matched Paddy Driver
        r = self.ex.resolve("Which driver gained the most places at Monza in 2021?",
                            intent="qualifying_grid")
        self.assertNotIn("driver", r["new_entities"])
        self.assertEqual(r["new_entities"]["circuit"], 2)

    def test_race_derived_from_circuit_and_year(self):
        r = self.ex.resolve("Which driver gained the most places at Monza in 2021?",
                            intent="qualifying_grid")
        self.assertEqual(r["entities"]["race"], self.ex.circuit_year_races[(2, 2021)][0])

    # ----------------------------------------------------------- required
    def test_missing_driver(self):
        r = self.ex.resolve("How many wins did he get?", intent="driver_performance")
        self.assertEqual(r["status"], "missing")
        self.assertEqual(r["clarification"], "Which driver do you mean?")
        # the same message is fine when the cache holds a driver
        r = self.ex.resolve("How many wins did he get?", intent="driver_performance",
                            cache={"driver": 1})
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["entities"]["driver"], 1)

    def test_head_to_head(self):
        r = self.ex.resolve("Who finished ahead more often, Norris or Ricciardo at McLaren?",
                            intent="head_to_head")
        self.assertEqual(r["status"], "ok")
        self.assertEqual((r["entities"]["driver"], r["entities"]["driver_b"]), (8, 9))
        self.assertEqual(r["entities"]["constructor"], 3)

    def test_head_to_head_missing_second_driver(self):
        r = self.ex.resolve("Compare Hamilton", intent="head_to_head")
        self.assertEqual(r["status"], "missing")
        self.assertEqual(r["clarification"], "Which second driver do you mean?")

    def test_out_of_scope_has_no_entities(self):
        r = self.ex.resolve("What is the weather in Cairo today?", intent="out_of_scope")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["new_entities"], {})

    def test_plain_sentence_finds_nothing(self):
        r = self.ex.resolve("How many points were scored in total?")
        self.assertEqual(r["new_entities"], {})

    # ----------------------------------------------------------- follow-ups
    def test_follow_up_replaces_only_the_season(self):
        cache = {"driver": 1, "year": 2021}
        r = self.ex.resolve("And in 2020?", intent="driver_performance", cache=cache)
        self.assertEqual(r["entities"], {"driver": 1, "year": 2020})

    def test_follow_up_replaces_only_the_driver(self):
        cache = {"driver": 1, "year": 2021}
        r = self.ex.resolve("What about Norris?", intent="driver_performance", cache=cache)
        self.assertEqual(r["entities"], {"driver": 8, "year": 2021})

    def test_follow_up_bare_year(self):
        r = self.ex.resolve("2021?", intent="driver_performance",
                            cache={"driver": 1, "year": 2019})
        self.assertEqual(r["entities"], {"driver": 1, "year": 2021})

    def test_year_replaces_a_range(self):
        cache = {"constructor": 4, "year_from": 2014, "year_to": 2021}
        r = self.ex.resolve("And in 2019?", intent="constructor_performance", cache=cache)
        self.assertEqual(r["entities"], {"constructor": 4, "year": 2019})

    def test_follow_up_year_changes_the_race(self):
        first = self.ex.resolve("Who won the 2019 German Grand Prix?", intent="race_circuit_facts")
        second = self.ex.resolve("And in 2020?", intent="race_circuit_facts",
                                 cache=first["entities"])
        self.assertEqual(second["entities"]["race"], self.race_id("German Grand Prix", 2020))
        self.assertEqual(second["entities"]["year"], 2020)

    def test_new_circuit_drops_the_old_race(self):
        first = self.ex.resolve("Who won the 2019 German Grand Prix?", intent="race_circuit_facts")
        second = self.ex.resolve("And at Monza?", intent="race_circuit_facts",
                                 cache=first["entities"])
        self.assertEqual(second["entities"]["circuit"], 2)
        self.assertNotEqual(second["entities"].get("gp_name"), "German Grand Prix")

    def test_merge_entities_directly(self):
        self.assertEqual(merge_entities({"driver": 1, "year": 2021}, {"year_from": 2015}),
                         {"driver": 1, "year_from": 2015})

    def test_out_of_domain_does_not_clear_cache(self):
        cache = {"driver": 1, "year": 2021}
        r = self.ex.resolve("What is the capital of France?", intent="out_of_scope", cache=cache)
        self.assertEqual(r["entities"], cache)

    # ----------------------------------------------------------- masking
    def test_mask_hides_names_but_keeps_the_sentence(self):
        m = self.ex.mask("How many wins did Hamilton have at Silverstone before 2020?")
        self.assertEqual(m, "How many wins did driver have at circuit before 2020?")
        self.assertEqual(self.ex.mask("Where was Max Verstappen born?"),
                         "Where was driver born?")
        self.assertEqual(self.ex.mask("Hamilton at Monza"), "driver at circuit")
        self.assertEqual(self.ex.mask("How reliable was Redbull in 2019?"),
                         "How reliable was team in 2019?")
        self.assertEqual(self.ex.mask("Who won the 2019 German Grand Prix?"),
                         "Who won the 2019 race?")
        self.assertEqual(self.ex.mask("Hamilton's lap time record"),
                         "driver's lap time record")
        self.assertEqual(self.ex.mask("R\u00e4ikk\u00f6nen wins in 2005"),
                         "driver wins in 2005")
        # nothing to mask -> unchanged, punctuation included
        self.assertEqual(self.ex.mask("What is the capital of Egypt?"),
                         "What is the capital of Egypt?")

    # ----------------------------------------------------------- the cache view
    def test_labels_for_the_ui(self):
        r = self.ex.resolve("Who won the 2019 German Grand Prix?", intent="race_circuit_facts")
        self.assertEqual(r["labels"]["race"], "2019 German Grand Prix")
        self.assertEqual(r["labels"]["circuit"], "Hockenheimring")


if __name__ == "__main__":
    unittest.main(verbosity=2)