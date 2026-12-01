"""The reliability scope note must describe what the query really counts."""
from __future__ import annotations

from prediction import explain as ex

REQUIRED = ['"Finished"', '"+N Laps"', "retirements of any cause count against it",
            "DNS/DNQ/withdrawn are excluded"]

PRED = {"podium_score": 0.5, "predicted_podium": False, "threshold": 0.7241, "filled_in": []}
SHAP = {"top_positive": [], "top_negative": [], "global_importance": [], "base_value": 0.0}


def _prompt(row):
    ctx = ex.build_explanation_context(PRED, SHAP, {"constructor_reliability": [row]})
    return ctx, ex.build_explanation_prompt(ctx)


def test_fallback_scope_note_says_what_is_counted():
    ctx, prompt = _prompt({"constructor": "X", "entries": 10, "reliability_pct": 80.0})
    for part in REQUIRED:
        assert part in ctx["constructor_reliability"]["scope_note"], part
    line = [l for l in prompt.splitlines() if l.startswith("Constructor finish rate")][0]
    print(line)
    for part in REQUIRED:
        assert part in line
    assert "classified finishes (including crashes)" not in prompt      # the old, wrong wording


def test_scope_note_from_the_query_row_is_used_verbatim():
    ctx, prompt = _prompt({"constructor": "X", "entries": 10, "reliability_pct": 80.0,
                           "scope_note": ex.RELIABILITY_SCOPE + " Races before the target date only."})
    assert ctx["constructor_reliability"]["scope_note"].endswith("Races before the target date only.")
    assert ex.RELIABILITY_SCOPE in prompt
