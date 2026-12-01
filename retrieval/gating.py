"""
gating.py - one place that decides whether the LLM may be called.

    from retrieval.gating import should_call_llm

    nlu = understander.understand(question, cache)          # Member 1
    result = run_query(nlu["intent"], nlu["entities"], runner)   # Member 2
    ok, reason = should_call_llm(nlu, result)
    if ok:
        ...build the LLM prompt from result["rows"]...        # Members 3 and 4
    else:
        ...show nlu["clarification"] / result["message"] / the refusal text...

The LLM must never be given a question that has no retrieved facts, because it
could then invent an answer. It is NOT called when:
    - nlu["status"] != "ok"   (missing / ambiguous / rephrase: the app asks the user)
    - nlu["out_of_scope"]     (refusal; no retrieval runs)
    - result["error"]         (database or template failure)
    - result["empty"]         (no rows; also true for errors)
    - there is no query result for an intent that needs one

podium_prediction is the one intent that has no rows to retrieve: run_query returns
empty=False for it ("routed to prediction module"), and the explanation prompt is
built by PodiumPredictor.explain(), so the gate lets it through.

Returns (bool, reason). The reason is a short machine-readable string for logs and
for tests; do not show it to users.
"""
from __future__ import annotations

REASON_OK = "ok"
REASON_NLU_STATUS = "nlu status is %s"
REASON_OUT_OF_SCOPE = "out of scope"
REASON_ERROR = "query error"
REASON_EMPTY = "query returned no rows"
REASON_NO_RESULT = "no query result"
REASON_NO_NLU = "no nlu result"

PREDICTION_INTENT = "podium_prediction"


def should_call_llm(nlu_result, query_result):
    """(call_llm, reason) for one question."""
    if not nlu_result:
        return False, REASON_NO_NLU
    status = nlu_result.get("status")
    if status != "ok":
        return False, REASON_NLU_STATUS % status
    if nlu_result.get("out_of_scope") or nlu_result.get("intent") == "out_of_scope":
        return False, REASON_OUT_OF_SCOPE
    if nlu_result.get("intent") == PREDICTION_INTENT and not query_result:
        return True, REASON_OK           # the prediction module builds its own prompt
    if not query_result:
        return False, REASON_NO_RESULT
    if query_result.get("error"):
        return False, REASON_ERROR
    if query_result.get("empty"):
        return False, REASON_EMPTY
    return True, REASON_OK
