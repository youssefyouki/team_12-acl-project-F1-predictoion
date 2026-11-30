"""
prediction/explain.py — SHAP explanations + graph-grounded context.

Public functions:

    shap_explanation(model_loader, record)
        → {shap_values, feature_names, feature_values, base_value,
           top_positive, top_negative, waterfall_fig, bar_fig,
           global_importance}

    build_explanation_context(prediction_result, shap_result, graph_facts, ...)
        → dict ready to pass to the LLM explanation prompt

    build_explanation_prompt(ctx)
        → str (three-part prompt: Persona / Context / Task)

SCORE NOTE
----------
Scores are NOT calibrated probabilities. The model was trained with
scale_pos_weight = 6.39.  All UI text must say "model score", not "probability".

GLOBAL SHAP NOTE
----------------
Global importance is computed once per process from model/shap_background.npy
(200 training rows) and cached in _GLOBAL_IMPORTANCE.  It shows the model's
average reliance, not causation.
"""

from __future__ import annotations

import io
import logging
import os
from functools import lru_cache
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import shap
except ImportError as exc:
    raise ImportError("shap is required: pip install shap") from exc

from .model import ModelLoader, _LABELS

log = logging.getLogger(__name__)

# Cache: {model_dir: list[dict]}  — computed once per process
_GLOBAL_IMPORTANCE: dict = {}


def _label(feat: str) -> str:
    return _LABELS.get(feat, feat)


def _load_global_importance(loader: ModelLoader) -> list:
    """
    Compute mean |SHAP| over model/shap_background.npy and return the top-5
    features with their mean absolute SHAP values.

    Result is cached in _GLOBAL_IMPORTANCE keyed by the model's id() so it
    is computed at most once per process.
    """
    key = id(loader.model)
    if key in _GLOBAL_IMPORTANCE:
        return _GLOBAL_IMPORTANCE[key]

    # Locate shap_background.npy next to xgb_model.json
    # ModelLoader stores model_dir as the prefix of the model path
    # We infer it from the explainer's training data path heuristic.
    # Fall back to model/ if the file is not found.
    bg_path = os.path.join("model", "shap_background.npy")
    if not os.path.exists(bg_path):
        log.warning("shap_background.npy not found; global importance not available.")
        _GLOBAL_IMPORTANCE[key] = []
        return []

    try:
        bg = np.load(bg_path)
        explainer = loader.get_explainer()
        shap_obj  = explainer(bg)
        mean_abs  = np.mean(np.abs(shap_obj.values), axis=0)
        ranked    = np.argsort(mean_abs)[::-1]
        result = [
            {
                "feature": loader.tree_features[i],
                "label":   _label(loader.tree_features[i]),
                "mean_abs_shap": round(float(mean_abs[i]), 4),
            }
            for i in ranked[:5]
        ]
        _GLOBAL_IMPORTANCE[key] = result
        return result
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not compute global SHAP importance: %s", exc)
        _GLOBAL_IMPORTANCE[key] = []
        return []


# ── SHAP explanation ──────────────────────────────────────────────────────────

def shap_explanation(loader: ModelLoader, record: dict) -> dict:
    """
    Compute SHAP values for one record using TreeExplainer.

    Uses loader.feature_array() which shares _build_row() with predict(),
    so the SHAP row is always identical to what the model scored.

    Returns
    -------
    dict:
        shap_values      list[float]       (n_features,)
        feature_names    list[str]
        feature_values   list[float]       the imputed values used by predict()
        base_value       float             model's average output (log-odds)
        top_positive     list[dict]        top-3 pushing score UP
        top_negative     list[dict]        top-3 pushing score DOWN
        global_importance list[dict]       top-5 mean-|SHAP| features (cached)
        waterfall_fig    bytes             PNG bytes of the waterfall plot
        bar_fig          bytes             PNG bytes of the bar chart
    """
    X, feature_names = loader.feature_array(record)

    explainer  = loader.get_explainer()
    shap_obj   = explainer(X)
    sv         = shap_obj.values[0]
    base_value = float(shap_obj.base_values[0])
    feat_vals  = X[0].tolist()

    # Rank contributions
    ranked = sorted(enumerate(sv), key=lambda t: t[1], reverse=True)
    top_positive = [
        {
            "feature": feature_names[i],
            "label":   _label(feature_names[i]),
            "value":   float(feat_vals[i]),
            "shap":    round(float(sv[i]), 4),
        }
        for i, _ in ranked if sv[i] > 0
    ][:3]
    top_negative = [
        {
            "feature": feature_names[i],
            "label":   _label(feature_names[i]),
            "value":   float(feat_vals[i]),
            "shap":    round(float(sv[i]), 4),
        }
        for i, _ in reversed(ranked) if sv[i] < 0
    ][:3]

    global_imp = _load_global_importance(loader)

    return {
        "shap_values":        sv.tolist(),
        "feature_names":      feature_names,
        "feature_values":     feat_vals,
        "base_value":         round(base_value, 4),
        "top_positive":       top_positive,
        "top_negative":       top_negative,
        "global_importance":  global_imp,
        "waterfall_fig":      _waterfall_png(shap_obj),
        "bar_fig":            _bar_png(sv, feature_names),
    }


def _waterfall_png(shap_obj) -> bytes:
    """Render a SHAP waterfall plot and return PNG bytes."""
    shap.plots.waterfall(shap_obj[0], max_display=12, show=False)
    fig = plt.gcf()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _bar_png(sv: np.ndarray, feature_names: list) -> bytes:
    """Horizontal bar chart of |SHAP| values, coloured by direction."""
    abs_sv  = np.abs(sv)
    order   = np.argsort(abs_sv)[::-1][:12]
    labels  = [feature_names[i] for i in order]
    values  = [float(sv[i]) for i in order]
    colors  = ["#d73027" if v > 0 else "#4575b4" for v in values]

    fig, ax = plt.subplots(figsize=(8, max(4, len(labels) * 0.4)))
    ax.barh(range(len(labels)), [abs(v) for v in values], color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("SHAP value magnitude")
    ax.set_title("Feature contributions (red = toward podium, blue = away)")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ── Explanation context builder ───────────────────────────────────────────────

def build_explanation_context(
    prediction: dict,
    shap_result: dict,
    graph_facts: Optional[dict] = None,
    driver_name: str = "the driver",
    constructor_name: str = "the constructor",
    circuit_name: str = "this circuit",
    race_name: str = "this race",
    actual_finish: Optional[int] = None,
) -> dict:
    """
    Assemble everything the LLM explanation prompt needs.

    Parameters
    ----------
    prediction    output of ModelLoader.predict()
    shap_result   output of shap_explanation()
    graph_facts   optional dict:
                    driver_at_circuit   list[dict] from retrieval (may be [])
                    constructor_reliability list[dict] from retrieval
    actual_finish optional int: actual finish position if the race is in the past
    """
    ctx: dict = {
        "driver":           driver_name,
        "constructor":      constructor_name,
        "circuit":          circuit_name,
        "race":             race_name,
        "podium_score":     prediction["podium_score"],
        "predicted_podium": bool(prediction["predicted_podium"]),
        "threshold":        prediction["threshold"],
        # filled_in already uses plain-English labels (from _build_row)
        "filled_in":        prediction["filled_in"],
        "top_positive":     shap_result["top_positive"],   # each has {feature,label,value,shap}
        "top_negative":     shap_result["top_negative"],
        "global_importance": shap_result["global_importance"],
        "base_value":       shap_result["base_value"],
    }

    if actual_finish is not None:
        ctx["actual_finish"] = actual_finish

    # Graph facts
    if graph_facts is not None:
        drv_rows = graph_facts.get("driver_at_circuit", [])
        if drv_rows:
            r = drv_rows[0]
            ctx["driver_circuit_history"] = {
                "circuit":    r.get("circuit", circuit_name),
                "starts":     r.get("starts", 0),
                "avg_finish": r.get("avg_finish"),
                "wins":       r.get("wins", 0),
                "podiums":    r.get("podiums", 0),
                "note":       "restricted to races before this event",
            }
        else:
            ctx["driver_circuit_history"] = {
                "note": f"No earlier starts for {driver_name} at {circuit_name} in the graph."
            }

        con_rows = graph_facts.get("constructor_reliability", [])
        if con_rows:
            r = con_rows[0]
            ctx["constructor_reliability"] = {
                "constructor":     r.get("constructor", constructor_name),
                "entries":         r.get("entries"),
                "reliability_pct": r.get("reliability_pct"),
                "scope_note":      (
                    "Counts all classified finishes (including crashes) "
                    "excluding DNS/DNQ/DNP. Restricted to races before this event."
                ),
            }

    return ctx


# ── LLM explanation prompt builder ───────────────────────────────────────────

def build_explanation_prompt(ctx: dict) -> str:
    """
    Render the explanation context into the structured prompt string
    that is passed to the LLM (Member 3's layer).

    Three-part structure: Persona / Context / Task.
    """
    score_pct = round(ctx["podium_score"] * 100, 1)
    verdict   = "PODIUM" if ctx["predicted_podium"] else "NOT ON PODIUM"

    pos_lines = "\n".join(
        f"  • {c['label']} (value {c['value']}, SHAP {c['shap']:+.4f})"
        for c in ctx["top_positive"]
    )
    neg_lines = "\n".join(
        f"  • {c['label']} (value {c['value']}, SHAP {c['shap']:+.4f})"
        for c in ctx["top_negative"]
    )

    filled = (
        "No features were estimated."
        if not ctx.get("filled_in")
        else "Estimated features: " + "; ".join(ctx["filled_in"]) + "."
    )

    # Global importance block
    global_block = ""
    if ctx.get("global_importance"):
        gf_names = ", ".join(c["label"] for c in ctx["global_importance"])
        global_block = (
            f"\nAcross the training sample the model relied most on: {gf_names}. "
            "(This describes the model's reliance, not causation.)"
        )

    # Graph facts block
    graph_block = ""
    dch = ctx.get("driver_circuit_history")
    if dch:
        if "starts" in dch:
            graph_block += (
                f"\nDriver's record at {dch.get('circuit', ctx['circuit'])} "
                f"(before this race): {dch['starts']} starts, "
                f"avg finish {dch['avg_finish']}, "
                f"{dch['wins']} win(s), {dch['podiums']} podium(s)."
            )
        else:
            graph_block += f"\n{dch.get('note', '')}"

    cr = ctx.get("constructor_reliability")
    if cr:
        graph_block += (
            f"\nConstructor finish rate (before this race): "
            f"{cr['reliability_pct']}% from {cr['entries']} entries "
            f"({cr.get('scope_note', 'all causes of retirement counted')})."
        )

    actual_line = ""
    if "actual_finish" in ctx:
        actual_line = f"\nActual race finish: P{ctx['actual_finish']}."

    prompt = f"""You are an expert Formula 1 analyst explaining a podium-score model to a fan.

CONTEXT
-------
Driver      : {ctx['driver']}
Constructor : {ctx['constructor']}
Circuit     : {ctx['circuit']}
Race        : {ctx['race']}
Model score : {score_pct}%  (NOTE: this is a model score, not a calibrated probability;
              the model was trained with class weighting so scores are higher than
              the real ~13.5% podium rate)
Predicted result : {verdict}  (threshold {ctx['threshold']:.4f})
{filled}{actual_line}
{global_block}

FEATURES THAT PUSHED THE SCORE UP (model relied on these toward a podium):
{pos_lines or "  (none)"}

FEATURES THAT PUSHED THE SCORE DOWN (model relied on these away from a podium):
{neg_lines or "  (none)"}
{graph_block}

TASK
----
Write 3–4 sentences explaining this prediction to a non-technical Formula 1 fan.
Rules you must follow:
1. Name the top features and say whether they pushed the score up or down.
2. Describe magnitude in plain language ("strongly", "slightly", etc.) based on the
   SHAP values, but do NOT quote the raw SHAP numbers to the fan.
3. Do NOT say a feature "caused" the podium or miss — the model relied on that
   feature; it may not reflect what actually happened.
4. Do NOT say "probability" — say "model score" or "model prediction".
5. Use only the numbers and facts given in this context. Do not invent lap times,
   points totals, or other facts.
6. If features were estimated, say that some inputs were not available and
   default values were used.
"""
    return prompt.strip()
