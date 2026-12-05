"""LLM gate: one test per refusal reason, plus the passing cases."""
from __future__ import annotations

import pytest

from retrieval import run_query
from retrieval.gating import (should_call_llm, REASON_OK, REASON_EMPTY, REASON_ERROR,
                              REASON_OUT_OF_SCOPE, REASON_NO_RESULT, REASON_NO_NLU)

OK_NLU = {"intent": "driver_performance", "status": "ok", "out_of_scope": False,
          "entities": {"driver": 1, "year": 2020}}
ROWS = {"rows": [{"driver": "x", "season_points": 1.0}], "empty": False, "error": False, "message": ""}
EMPTY = {"rows": [], "empty": True, "error": False, "message": "no data"}
ERROR = {"rows": [], "empty": True, "error": True, "message": "db down"}


def test_rows_and_ok_status_call_the_llm():
    assert should_call_llm(OK_NLU, ROWS) == (True, REASON_OK)


@pytest.mark.parametrize("status", ["missing", "ambiguous", "rephrase"])
def test_clarification_statuses_never_call_the_llm(status):
    ok, reason = should_call_llm(dict(OK_NLU, status=status), ROWS)
    assert ok is False and reason == "nlu status is %s" % status


def test_out_of_scope_never_calls_the_llm():
    nlu = {"intent": "out_of_scope", "status": "ok", "out_of_scope": True}
    assert should_call_llm(nlu, None) == (False, REASON_OUT_OF_SCOPE)
    assert should_call_llm(dict(OK_NLU, out_of_scope=True), ROWS) == (False, REASON_OUT_OF_SCOPE)


def test_empty_result_never_calls_the_llm():
    assert should_call_llm(OK_NLU, EMPTY) == (False, REASON_EMPTY)


def test_error_result_never_calls_the_llm_and_error_wins_over_empty():
    assert should_call_llm(OK_NLU, ERROR) == (False, REASON_ERROR)


def test_missing_inputs_are_refused():
    assert should_call_llm(None, ROWS) == (False, REASON_NO_NLU)
    assert should_call_llm(OK_NLU, None) == (False, REASON_NO_RESULT)


def test_podium_prediction_passes_without_rows():
    nlu = {"intent": "podium_prediction", "status": "ok", "out_of_scope": False}
    assert should_call_llm(nlu, None) == (True, REASON_OK)
    routed = run_query("podium_prediction", {"driver": 1}, runner=None)    # "routed to prediction module"
    assert should_call_llm(nlu, routed) == (True, REASON_OK)


def test_real_run_query_results_are_gated_correctly():
    class Boom:
        def run(self, c, p):
            raise RuntimeError("x")

    class Empty:
        def run(self, c, p):
            return []

    class One:
        def run(self, c, p):
            return [{"driver": "x", "season_points": 1.0}]

    assert should_call_llm(OK_NLU, run_query("driver_performance", {"driver": 1}, Boom()))[1] == REASON_ERROR
    assert should_call_llm(OK_NLU, run_query("driver_performance", {"driver": 1}, Empty()))[1] == REASON_EMPTY
    assert should_call_llm(OK_NLU, run_query("driver_performance", {"driver": 1}, One()))[0] is True
    assert should_call_llm(OK_NLU, run_query("out_of_scope", {}, None))[0] is False
