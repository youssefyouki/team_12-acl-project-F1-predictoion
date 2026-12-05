"""
tests/test_error_analysis.py — verify the three Item-9 fixes in run_error_analysis.py.

Uses a monkey-patched Understander and runner so the test runs without
  - F1 CSV data files (data/drivers.csv etc.)
  - a live Neo4j instance

Fixes verified:
  F1  Correct clarification (nlu_status == expected_status) counts as pass, not entity failure.
  F2  Entity mismatch (extracted entity != CSV expected value) counts as entity-stage failure.
  F3  With runner=None (--no-neo4j), rows that need a query are "not_evaluated", not "passed".
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_error_analysis as ea


# ── Minimal stubs ─────────────────────────────────────────────────────────────

class _StubUnderstander:
    """Understander that returns whatever you preload per question text."""
    def __init__(self, responses: dict):
        self._resp = responses  # {question: nlu_dict}

    def understand(self, question: str, cache=None):
        return self._resp[question]


class _StubRunner:
    """Runner that returns whatever you preload per intent."""
    def __init__(self, results: dict):
        self._results = results  # {intent: result_dict}

    def run(self, cypher: str, params: dict):
        return []

    def close(self):
        pass


def _make_args(csv_path: str, no_neo4j: bool = False):
    return argparse.Namespace(
        csv=csv_path, data="data", out=os.devnull, no_neo4j=no_neo4j
    )


def _write_csv(path: str, rows: list[dict]) -> None:
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ── Fixtures ──────────────────────────────────────────────────────────────────

REQUIRED_FIELDS = {
    "id": "1",
    "question": "Who won Monaco 2019?",
    "expected_intent": "race_circuit_facts",
    "expected_driver": "",
    "expected_constructor": "",
    "expected_circuit": "6",
    "expected_year_from": "2019",
    "expected_year_to": "2019",
    "expect_empty": "false",
    "expected_status": "ok",
    "category": "race_circuit_facts",
    "expected_variant": "",
    "notes": "",
}


# ── F1: correct clarification counts as pass ─────────────────────────────────

def test_f1_correct_clarification_is_pass(tmp_path):
    """
    When nlu_status == expected_status == 'ambiguous', the row must be a pass,
    not an entity-stage failure.
    """
    q = "How many wins does Schumacher have?"
    row = dict(REQUIRED_FIELDS, id="1", question=q,
               expected_intent="driver_performance",
               expected_status="ambiguous", category="ambiguous",
               expected_circuit="", expected_year_from="", expected_year_to="")

    csv_path = str(tmp_path / "qa.csv")
    _write_csv(csv_path, [row])

    nlu_response = {
        q: {
            "intent": "driver_performance",
            "status": "ambiguous",
            "entities": {},
            "clarification": "Did you mean Michael or Ralf Schumacher?",
            "cache": None,
        }
    }

    args = _make_args(csv_path, no_neo4j=True)
    orig_understander = ea.Understander
    orig_graphrunner  = ea.GraphRunner
    try:
        ea.Understander = lambda data_dir: _StubUnderstander(nlu_response)
        ea.GraphRunner  = lambda: (_ for _ in ()).throw(RuntimeError("no neo4j"))
        results = ea.evaluate(args)
    finally:
        ea.Understander = orig_understander
        ea.GraphRunner  = orig_graphrunner

    assert len(results) == 1
    r = results[0]
    # Must NOT be an entity-stage failure
    assert not r.get("entity_stage_failed"), (
        "F1 FAIL: correct clarification was wrongly flagged as entity-stage failure"
    )
    # Must be counted as a pass via clarification_ok
    assert r.get("clarification_ok"), (
        "F1 FAIL: clarification_ok flag not set for a correct clarification"
    )
    assert ea._stage(r) == "ok", f"F1 FAIL: stage is {ea._stage(r)!r}, expected 'ok'"


# ── F2: entity mismatch is an entity-stage failure ───────────────────────────

def test_f2_entity_mismatch_is_entity_failure(tmp_path):
    """
    When the NLU resolves a different circuit ID than expected, the row must
    fail at the entity stage.
    """
    q = "What happened at Monaco in 2019?"
    row = dict(REQUIRED_FIELDS, id="1", question=q,
               expected_intent="race_circuit_facts",
               expected_circuit="6",   # Monaco circuitId=6
               expected_year_from="2019", expected_year_to="2019",
               expected_status="ok")

    csv_path = str(tmp_path / "qa.csv")
    _write_csv(csv_path, [row])

    nlu_response = {
        q: {
            "intent": "race_circuit_facts",
            "status": "ok",
            "entities": {"circuit": 999, "year_from": 2019, "year_to": 2019},  # 999 ≠ 6
            "cache": None,
        }
    }

    args = _make_args(csv_path, no_neo4j=True)
    orig_understander = ea.Understander
    orig_graphrunner  = ea.GraphRunner
    try:
        ea.Understander = lambda data_dir: _StubUnderstander(nlu_response)
        ea.GraphRunner  = lambda: (_ for _ in ()).throw(RuntimeError("no neo4j"))
        results = ea.evaluate(args)
    finally:
        ea.Understander = orig_understander
        ea.GraphRunner  = orig_graphrunner

    assert len(results) == 1
    r = results[0]
    assert r.get("entity_stage_failed"), (
        "F2 FAIL: entity mismatch was not flagged as entity-stage failure"
    )
    assert "circuit" in r.get("error", ""), (
        f"F2 FAIL: 'circuit' not in error message: {r.get('error')!r}"
    )
    assert ea._stage(r) == "entity", f"F2 FAIL: stage is {ea._stage(r)!r}, expected 'entity'"


def test_f2_entity_match_passes(tmp_path):
    """When extracted entities match the CSV values exactly, no entity-stage failure."""
    q = "What happened at Monaco in 2019?"
    row = dict(REQUIRED_FIELDS, id="1", question=q,
               expected_intent="race_circuit_facts",
               expected_circuit="6",
               expected_year_from="2019", expected_year_to="2019",
               expected_status="ok")

    csv_path = str(tmp_path / "qa.csv")
    _write_csv(csv_path, [row])

    nlu_response = {
        q: {
            "intent": "race_circuit_facts",
            "status": "ok",
            "entities": {"circuit": 6, "year_from": 2019, "year_to": 2019},  # correct
            "cache": None,
        }
    }

    args = _make_args(csv_path, no_neo4j=True)
    orig_understander = ea.Understander
    orig_graphrunner  = ea.GraphRunner
    try:
        ea.Understander = lambda data_dir: _StubUnderstander(nlu_response)
        ea.GraphRunner  = lambda: (_ for _ in ()).throw(RuntimeError("no neo4j"))
        results = ea.evaluate(args)
    finally:
        ea.Understander = orig_understander
        ea.GraphRunner  = orig_graphrunner

    assert len(results) == 1
    r = results[0]
    assert not r.get("entity_stage_failed"), (
        f"F2 FAIL: entity match was flagged as failure: {r.get('error')!r}"
    )
    # row gets not_evaluated because runner=None and intent is queryable
    assert r.get("not_evaluated"), "row should be not_evaluated (no runner)"


# ── F3: --no-neo4j rows are not_evaluated, not passed ────────────────────────

def test_f3_no_neo4j_queryable_row_is_not_evaluated(tmp_path):
    """
    With runner=None (--no-neo4j), queryable intents must be marked
    not_evaluated, NOT counted as passed.
    """
    q = "What happened at Monaco in 2019?"
    row = dict(REQUIRED_FIELDS, id="1", question=q,
               expected_intent="race_circuit_facts",
               expected_circuit="", expected_year_from="", expected_year_to="",
               expected_status="ok")

    csv_path = str(tmp_path / "qa.csv")
    _write_csv(csv_path, [row])

    nlu_response = {
        q: {
            "intent": "race_circuit_facts",
            "status": "ok",
            "entities": {"circuit": 6},
            "cache": None,
        }
    }

    args = _make_args(csv_path, no_neo4j=True)
    orig_understander = ea.Understander
    orig_graphrunner  = ea.GraphRunner
    try:
        ea.Understander = lambda data_dir: _StubUnderstander(nlu_response)
        ea.GraphRunner  = lambda: (_ for _ in ()).throw(RuntimeError("no neo4j"))
        results = ea.evaluate(args)
    finally:
        ea.Understander = orig_understander
        ea.GraphRunner  = orig_graphrunner

    assert len(results) == 1
    r = results[0]
    # Must be not_evaluated, NOT skipped_query (which counts as passed)
    assert r.get("not_evaluated"), (
        "F3 FAIL: queryable row with --no-neo4j not marked as not_evaluated"
    )
    assert not r.get("skipped_query"), (
        "F3 FAIL: queryable row with --no-neo4j incorrectly marked as skipped_query"
    )
    # Stage must be "not_evaluated", not "ok"
    assert ea._stage(r) == "not_evaluated", (
        f"F3 FAIL: stage is {ea._stage(r)!r}, expected 'not_evaluated'"
    )


def test_f3_out_of_scope_still_skipped_not_not_evaluated(tmp_path):
    """
    out_of_scope rows should still be 'skipped_query' (intentionally no Cypher),
    even with --no-neo4j.  They must NOT be not_evaluated.
    """
    q = "What is the weather on Mars?"
    row = dict(REQUIRED_FIELDS, id="1", question=q,
               expected_intent="out_of_scope",
               expected_circuit="", expected_year_from="", expected_year_to="",
               expected_status="ok", category="out_of_scope")

    csv_path = str(tmp_path / "qa.csv")
    _write_csv(csv_path, [row])

    nlu_response = {
        q: {
            "intent": "out_of_scope",
            "status": "ok",
            "entities": {},
            "cache": None,
        }
    }

    args = _make_args(csv_path, no_neo4j=True)
    orig_understander = ea.Understander
    orig_graphrunner  = ea.GraphRunner
    try:
        ea.Understander = lambda data_dir: _StubUnderstander(nlu_response)
        ea.GraphRunner  = lambda: (_ for _ in ()).throw(RuntimeError("no neo4j"))
        results = ea.evaluate(args)
    finally:
        ea.Understander = orig_understander
        ea.GraphRunner  = orig_graphrunner

    assert len(results) == 1
    r = results[0]
    assert r.get("skipped_query"), "F3 FAIL: out_of_scope row not marked skipped_query"
    assert not r.get("not_evaluated"), "F3 FAIL: out_of_scope row wrongly marked not_evaluated"


# ── follow_up_of: a follow-up reuses the cache of the question it names ──────

def test_follow_up_of_uses_named_parent_cache(tmp_path):
    q1, q2, q3 = "First question", "Unrelated question", "And in 2021?"
    base = dict(REQUIRED_FIELDS, expected_circuit="", expected_year_from="",
                expected_year_to="", follow_up_of="")
    rows = [dict(base, id="1", question=q1, expected_intent="driver_performance"),
            dict(base, id="2", question=q2, expected_intent="qualifying_grid"),
            dict(base, id="3", question=q3, expected_intent="driver_performance",
                 category="follow_up", follow_up_of="1")]
    csv_path = str(tmp_path / "qa.csv")
    _write_csv(csv_path, rows)

    seen = {}

    class _U:
        def understand(self, question, cache=None):
            seen[question] = cache
            intent = {q1: "driver_performance", q2: "qualifying_grid", q3: "driver_performance"}[question]
            return {"intent": intent, "status": "ok", "entities": {}, "cache": {"from": question}}

    orig_u, orig_g = ea.Understander, ea.GraphRunner
    try:
        ea.Understander = lambda data_dir: _U()
        ea.GraphRunner = lambda: (_ for _ in ()).throw(RuntimeError("no neo4j"))
        ea.evaluate(_make_args(csv_path, no_neo4j=True))
    finally:
        ea.Understander, ea.GraphRunner = orig_u, orig_g

    assert seen[q3] == {"from": q1}, "follow-up must reuse the cache of row 1, not the previous row"


# ═══════════════════════════════════════════════════════════════════════════════
# Third pass: items 5 and 6
# ═══════════════════════════════════════════════════════════════════════════════

def _run(tmp_path, rows, nlu_by_question, runner_result=None, no_neo4j=True):
    """Evaluate a tiny fixture CSV with a stub NLU (and stub run_query when given)."""
    csv_path = str(tmp_path / "qa.csv")
    _write_csv(csv_path, rows)

    class _U:
        def understand(self, question, cache=None):
            resp = nlu_by_question[question]
            if isinstance(resp, Exception):
                raise resp
            return dict(resp, cache={"from": question})

    saved = (ea.Understander, ea.GraphRunner, ea.run_query)
    try:
        ea.Understander = lambda data_dir: _U()
        if no_neo4j:
            ea.GraphRunner = lambda: (_ for _ in ()).throw(RuntimeError("no neo4j"))
        else:
            ea.GraphRunner = lambda: _StubRunner({})
            ea.run_query = lambda intent, ents, r: runner_result
        return ea.evaluate(_make_args(csv_path, no_neo4j=no_neo4j))
    finally:
        ea.Understander, ea.GraphRunner, ea.run_query = saved


def _row(**kw):
    base = dict(REQUIRED_FIELDS, expected_circuit="", expected_year_from="", expected_year_to="",
                follow_up_of="", accepted_intents="", expected_fact="")
    base.update(kw)
    return base


def test_i5_nlu_answers_when_clarification_expected_is_entity_failure(tmp_path):
    q = "How many wins does Schumacher have?"
    rows = [_row(id="1", question=q, expected_intent="driver_performance",
                 expected_status="ambiguous", category="ambiguous")]
    res = _run(tmp_path, rows, {q: {"intent": "driver_performance", "status": "ok",
                                    "entities": {"driver": 30}}})
    r = res[0]
    assert r.get("entity_stage_failed") and "should have asked for clarification" in r["error"]
    assert ea._stage(r) == "entity"


def test_i5_wrong_kind_of_clarification_is_entity_failure(tmp_path):
    q = "Q"
    rows = [_row(id="1", question=q, expected_intent="driver_performance",
                 expected_status="ambiguous", category="ambiguous")]
    res = _run(tmp_path, rows, {q: {"intent": "driver_performance", "status": "missing",
                                    "entities": {}, "clarification": "which driver?"}})
    assert ea._stage(res[0]) == "entity"       # asked, but the wrong question


def test_i5_follow_up_with_missing_parent_cache_warns(tmp_path, capsys):
    q1, q2 = "Parent", "Child"
    rows = [_row(id="1", question=q1, expected_intent="driver_performance"),
            _row(id="2", question=q2, expected_intent="driver_performance",
                 category="follow_up", follow_up_of="99")]
    nlu = {q: {"intent": "driver_performance", "status": "ok", "entities": {}} for q in (q1, q2)}
    _run(tmp_path, rows, nlu)
    assert "follow_up_of=99" in capsys.readouterr().out


def test_i5_nlu_crash_counts_in_intent_denominator(tmp_path, capsys):
    q = "boom"
    rows = [_row(id="1", question=q, expected_intent="driver_performance")]
    res = _run(tmp_path, rows, {q: RuntimeError("kaboom")})
    out = capsys.readouterr().out
    assert res[0]["intent_ok"] is False
    line = [l for l in out.splitlines() if l.strip().startswith("driver_performance")][0]
    assert line.split()[-3:] == ["0", "1", "0%"]      # correct=0, total=1


def test_i5_accepted_intents_counts_as_correct_and_is_reported(tmp_path, capsys):
    q = "How many races has Vettel started?"
    rows = [_row(id="1", question=q, expected_intent="driver_profile",
                 accepted_intents="driver_performance|driver_profile",
                 notes="both return career_races")]
    res = _run(tmp_path, rows, {q: {"intent": "driver_performance", "status": "ok",
                                    "entities": {"driver": 20}}})
    out = capsys.readouterr().out
    assert res[0]["intent_ok"] and res[0]["intent_accepted_alternative"]
    assert "Accepted alternative intents" in out and "both return career_races" in out


def test_i5_not_accepted_intent_still_fails(tmp_path):
    q = "x"
    rows = [_row(id="1", question=q, expected_intent="driver_profile",
                 accepted_intents="driver_performance")]
    res = _run(tmp_path, rows, {q: {"intent": "qualifying_grid", "status": "ok", "entities": {}}})
    assert res[0]["intent_ok"] is False


def test_i5_qa_csv_rosberg_row_expects_ambiguous():
    import csv as _csv
    rows = {r["id"]: r for r in _csv.DictReader(open(os.path.join(ROOT, "qa_test_set.csv"),
                                                     encoding="utf-8"))}
    assert rows["9"]["expected_status"] == "ambiguous"
    assert rows["32"]["accepted_intents"] == "driver_performance"


# ── Item 6: facts ─────────────────────────────────────────────────────────────

def test_i6_check_facts_unit():
    rows = [{"driver": "Max Verstappen", "wins": 44, "avg": 4.589, "teams": ["Mercedes", "McLaren"]},
            {"driver": "Lewis Hamilton", "wins": 8}]
    assert ea.check_facts("driver=Max Verstappen;wins=44;avg=4.59;teams=McLaren", rows) == []
    assert ea.check_facts("wins=45", rows) == ["wins=45"]
    assert ea.check_facts("first:driver=Lewis Hamilton", rows) == ["first:driver=Lewis Hamilton"]
    assert ea.check_facts("driver=Lewis Hamilton", rows) == []           # any row
    assert ea.check_facts("nope=1", rows) == ["nope=1"]                  # missing key
    assert ea.check_facts("avg=4.7", rows) == ["avg=4.7"]                # tolerance is small


def test_i6_fact_mismatch_is_reported_under_fact_stage(tmp_path, capsys):
    q = "How many wins?"
    rows = [_row(id="1", question=q, expected_intent="driver_performance",
                 expected_driver="1", expected_fact="wins=44")]
    nlu = {q: {"intent": "driver_performance", "status": "ok", "entities": {"driver": 1}}}
    good = {"rows": [{"wins": 44}], "empty": False, "error": False, "message": "", "cypher": ""}
    bad = {"rows": [{"wins": 43}], "empty": False, "error": False, "message": "", "cypher": ""}
    ok = _run(tmp_path, rows, nlu, runner_result=good, no_neo4j=False)
    assert ea._stage(ok[0]) == "ok" and ok[0]["fact_checked"]
    res = _run(tmp_path, rows, nlu, runner_result=bad, no_neo4j=False)
    out = capsys.readouterr().out
    assert ea._stage(res[0]) == "fact" and "wins=44" in res[0]["error"]
    assert "FACT (1 failures)" in out and "facts: 1 checked (0 correct)" in out


def test_i6_rows_without_expected_fact_are_counted_unchecked(tmp_path, capsys):
    q = "How many wins?"
    rows = [_row(id="1", question=q, expected_intent="driver_performance", expected_driver="1")]
    nlu = {q: {"intent": "driver_performance", "status": "ok", "entities": {"driver": 1}}}
    good = {"rows": [{"wins": 44}], "empty": False, "error": False, "message": "", "cypher": ""}
    res = _run(tmp_path, rows, nlu, runner_result=good, no_neo4j=False)
    assert res[0]["fact_unchecked"]
    assert "1 unchecked" in capsys.readouterr().out


def test_i6_qa_csv_has_at_least_30_gold_facts():
    import csv as _csv
    rows = list(_csv.DictReader(open(os.path.join(ROOT, "qa_test_set.csv"), encoding="utf-8")))
    assert sum(1 for r in rows if r["expected_fact"].strip()) >= 30


def test_unexpected_clarification_fails_for_podium_prediction_too(tmp_path):
    """A prediction question that asks 'which driver?' (typo not recognised) must not pass."""
    q = "Predict whether Alonzo will make the podium"
    rows = [_row(id="1", question=q, expected_intent="podium_prediction", expected_status="ok")]
    res = _run(tmp_path, rows, {q: {"intent": "podium_prediction", "status": "missing",
                                    "entities": {}, "clarification": "Which driver do you mean?"}})
    assert ea._stage(res[0]) == "entity" and "expected 'ok'" in res[0]["error"]
