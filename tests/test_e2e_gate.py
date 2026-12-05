"""End to end: real NLU -> run_query -> should_call_llm, one question per outcome."""
from __future__ import annotations

import os

import pytest

from nlu.understand import Understander
from retrieval import run_query
from retrieval.gating import (should_call_llm, REASON_OK, REASON_EMPTY, REASON_OUT_OF_SCOPE)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUT_OF_SCOPE_Q = "Who will win the 2027 championship?"
EMPTY_Q = "How many points did Hamilton score in the 2005 season?"      # debuted in 2007
NORMAL_Q = "How many points did Hamilton score in the 2020 season?"
AMBIGUOUS_Q = "How many wins does Rosberg have?"                        # Nico or Keke


@pytest.fixture(scope="module")
def nlu():
    return Understander(os.path.join(ROOT, "data"))          # real embedding classifier


def pipeline(nlu, runner, question):
    """The flow the app follows: NLU, retrieval only when allowed, then the gate."""
    n = nlu.understand(question, None)
    result = None
    if n["status"] == "ok" and not n["out_of_scope"]:
        result = run_query(n["intent"], n["entities"], runner)
    return n, result, should_call_llm(n, result)


class _Stub:
    def __init__(self, rows):
        self.rows = rows

    def run(self, cypher, params):
        return self.rows


# -- no database needed: the stub plays the graph ----------------------------------------------------

def test_out_of_scope_question_never_reaches_retrieval_or_the_llm(nlu):
    n, result, gate = pipeline(nlu, _Stub([{"x": 1}]), OUT_OF_SCOPE_Q)
    assert n["out_of_scope"] is True and n["intent"] == "out_of_scope"
    assert result is None
    assert gate == (False, REASON_OUT_OF_SCOPE)


def test_ambiguous_name_asks_instead_of_calling_the_llm(nlu):
    n, result, gate = pipeline(nlu, _Stub([{"x": 1}]), AMBIGUOUS_Q)
    assert n["status"] == "ambiguous" and result is None
    assert gate == (False, "nlu status is ambiguous")


def test_empty_result_blocks_the_llm_with_a_stub_graph(nlu):
    n, result, gate = pipeline(nlu, _Stub([]), EMPTY_Q)
    assert n["status"] == "ok" and result["empty"] is True and not result["error"]
    assert gate == (False, REASON_EMPTY)


def test_normal_question_calls_the_llm_with_a_stub_graph(nlu):
    n, result, gate = pipeline(nlu, _Stub([{"driver": "x", "season_points": 1.0}]), NORMAL_Q)
    assert n["intent"] == "driver_performance" and result["rows"]
    assert gate == (True, REASON_OK)


# -- live database ------------------------------------------------------------------------------------

@pytest.mark.neo4j
def test_live_empty_result_blocks_the_llm(nlu, runner):
    n, result, gate = pipeline(nlu, runner, EMPTY_Q)
    assert n["entities"] == {"driver": 1, "year": 2005}
    assert result["rows"] == [] and result["empty"] is True and result["error"] is False
    assert gate == (False, REASON_EMPTY)


@pytest.mark.neo4j
def test_live_normal_question_calls_the_llm_with_real_rows(nlu, runner):
    n, result, gate = pipeline(nlu, runner, NORMAL_Q)
    assert result["rows"][0]["season_points"] == 347.0
    assert result["rows"][0]["season_points_incl_sprint"] == 347     # no sprint races in 2020
    assert gate == (True, REASON_OK)


@pytest.mark.neo4j
def test_live_out_of_scope_stays_out_of_scope(nlu, runner):
    n, result, gate = pipeline(nlu, runner, OUT_OF_SCOPE_Q)
    assert result is None and gate == (False, REASON_OUT_OF_SCOPE)
