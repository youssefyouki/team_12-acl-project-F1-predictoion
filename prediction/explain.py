"""
prediction/explain.py - SHAP explanations + graph-grounded context.

Public functions:

    shap_explanation(model_loader, record)
        -> {shap_values, feature_names, feature_values, base_value,
            top_positive, top_negative, waterfall_fig, bar_fig,
            global_importance, global_importance_source}

    build_explanation_context(prediction_result, shap_result, graph_facts, ...)
        -> dict ready to pass to the LLM explanation prompt

    build_explanation_prompt(ctx)
        -> str (three-part prompt: Persona / Context / Task)

SCORE NOTE
----------
Scores are NOT calibrated probabilities. The model was trained with
scale_pos_weight = 6.39. UI text must say "model score", not "probability".
The prompt prints the score on a 0-1 scale (0.724), never as a percentage.

GLOBAL IMPORTANCE
-----------------
Mean |SHAP| over model/shap_background.npy (200 pre-2020 training rows). The
result is cached in model/global_importance.json together with the SHA-256
prefix of xgb_model.json; a file written for a different model is ignored and
recomputed. global_importance_source is one of
    "background-sample (200 rows)"  computed now from the background sample
    "global_importance.json"        read from the (non-stale) cache file
    "unavailable"                   neither file exists
It describes the model's reliance, not causation.

FIGURES
-------
Built with matplotlib.figure.Figure (no pyplot state), so several Streamlit
threads can render at once. Labels are the plain-English names in model._LABELS.
"""

from __future__ import annotations

import io
import json
import logging
import os
from typing import Optional

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .model import ModelLoader, _LABELS

log = logging.getLogger(__name__)

SRC_BACKGROUND = "background-sample (200 rows)"
SRC_JSON = "global_importance.json"
SRC_NONE = "unavailable"

PIT_LANE_NOTE = ("Pit-lane starts are very rare in the training data (about 0.1% of starts), "
                 "so this prediction is an extrapolation.")

RELIABILITY_SCOPE = (
    'Counts races where the car "Finished" or was classified "+N Laps"; retirements of any '
    "cause count against it; DNS/DNQ/withdrawn are excluded."
)

# Cache: {id(model): (list[dict], source)}  - computed once per process
_GLOBAL_IMPORTANCE: dict = {}


def _label(feat: str) -> str:
    return _LABELS.get(feat, feat)


def _load_global_importance(loader: ModelLoader) -> tuple:
    """Return (top5 list, source). See the module docstring for the sources."""
    key = id(loader.model)
    if key in _GLOBAL_IMPORTANCE:
        return _GLOBAL_IMPORTANCE[key]

    model_dir = getattr(loader, "model_dir", "model")
    model_hash = getattr(loader, "model_hash", None)
    json_path = os.path.join(model_dir, "global_importance.json")

    if os.path.exists(json_path):
        try:
            with open(json_path, encoding="utf-8") as f:
                blob = json.load(f)
            if (isinstance(blob, dict) and blob.get("model_sha256") == model_hash
                    and isinstance(blob.get("features"), list)):
                _GLOBAL_IMPORTANCE[key] = (blob["features"], SRC_JSON)
                return _GLOBAL_IMPORTANCE[key]
            log.warning("global_importance.json does not match this model file; "
                        "ignoring it and recomputing.")
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not read global_importance.json: %s", exc)

    bg_path = os.path.join(model_dir, "shap_background.npy")
    if not os.path.exists(bg_path):
        log.warning("shap_background.npy not found in %s; global importance unavailable.",
                    model_dir)
        _GLOBAL_IMPORTANCE[key] = ([], SRC_NONE)
        return _GLOBAL_IMPORTANCE[key]

    try:
        bg = np.load(bg_path)
        shap_obj = loader.get_explainer()(bg)
        mean_abs = np.mean(np.abs(shap_obj.values), axis=0)
        ranked = np.argsort(mean_abs)[::-1]
        top = [
            {
                "feature": loader.tree_features[i],
                "label": _label(loader.tree_features[i]),
                "mean_abs_shap": round(float(mean_abs[i]), 4),
            }
            for i in ranked[:5]
        ]
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({"source": SRC_BACKGROUND, "model_sha256": model_hash,
                           "features": top}, f, indent=2)
        except OSError:
            pass
        _GLOBAL_IMPORTANCE[key] = (top, SRC_BACKGROUND)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not compute global SHAP importance: %s", exc)
        _GLOBAL_IMPORTANCE[key] = ([], SRC_NONE)
    return _GLOBAL_IMPORTANCE[key]


# -- SHAP explanation ---------------------------------------------------------

def shap_explanation(loader: ModelLoader, record: dict) -> dict:
    """
    SHAP values for one record (TreeExplainer).

    Uses loader.feature_array(), which shares _build_row() with predict(), so the
    SHAP row is identical to what the model scored.

    Returns a dict with: shap_values, feature_names, feature_values, base_value
    (log-odds), top_positive / top_negative (top 3, each {feature,label,value,shap}),
    global_importance (top 5), global_importance_source, waterfall_fig and bar_fig
    (PNG bytes).
    """
    X, feature_names = loader.feature_array(record)

    shap_obj = loader.get_explainer()(X)
    sv = shap_obj.values[0]
    base_value = float(shap_obj.base_values[0])
    feat_vals = X[0].tolist()

    ranked = sorted(enumerate(sv), key=lambda t: t[1], reverse=True)

    def _entry(i):
        return {"feature": feature_names[i], "label": _label(feature_names[i]),
                "value": float(feat_vals[i]), "shap": round(float(sv[i]), 4)}

    top_positive = [_entry(i) for i, _ in ranked if sv[i] > 0][:3]
    top_negative = [_entry(i) for i, _ in reversed(ranked) if sv[i] < 0][:3]

    global_imp, global_src = _load_global_importance(loader)

    return {
        "shap_values": sv.tolist(),
        "feature_names": feature_names,
        "feature_values": feat_vals,
        "base_value": round(base_value, 4),
        "top_positive": top_positive,
        "top_negative": top_negative,
        "global_importance": global_imp,
        "global_importance_source": global_src,
        "waterfall_fig": _waterfall_png(sv, base_value, feat_vals, feature_names),
        "bar_fig": _bar_png(sv, feature_names),
    }


def _png(fig: Figure) -> bytes:
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    return buf.getvalue()


def _waterfall_png(sv, base_value, feat_vals, feature_names, max_display: int = 12) -> bytes:
    """Waterfall from the base value to the model output, in plain-English labels."""
    order = np.argsort(np.abs(sv))[::-1]
    shown = list(order[: max_display - 1])
    rest = order[max_display - 1:]
    items = [(f"{_label(feature_names[i])} = {feat_vals[i]:.3g}", float(sv[i])) for i in shown]
    if len(rest):
        items.append((f"{len(rest)} other features", float(sum(sv[i] for i in rest))))
    items = items[::-1]                      # smallest at the bottom, largest on top

    fig = Figure(figsize=(8.5, 0.45 * len(items) + 1.8))
    ax = fig.add_subplot(111)
    cum = base_value
    for y, (label, v) in enumerate(items):
        ax.barh(y, v, left=cum, color="#d73027" if v > 0 else "#4575b4")
        ax.text(max(cum, cum + v), y, f" {v:+.2f}", va="center", ha="left", fontsize=8)
        cum += v
    ax.axvline(base_value, color="grey", linestyle=":", linewidth=1)
    ax.axvline(cum, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab for lab, _ in items], fontsize=8)
    ax.set_xlabel("model output (log-odds): from average %.2f to this prediction %.2f"
                  % (base_value, cum))
    ax.set_title("How each input moved the model score (red = toward podium)")
    fig.tight_layout()
    return _png(fig)


def _bar_png(sv, feature_names) -> bytes:
    """Horizontal bar chart of |SHAP| values, coloured by direction."""
    order = np.argsort(np.abs(sv))[::-1][:12]
    labels = [_label(feature_names[i]) for i in order]
    values = [float(sv[i]) for i in order]
    colors = ["#d73027" if v > 0 else "#4575b4" for v in values]

    fig = Figure(figsize=(8, max(4, len(labels) * 0.4)))
    ax = fig.add_subplot(111)
    ax.barh(range(len(labels)), [abs(v) for v in values], color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("SHAP value magnitude")
    ax.set_title("Feature contributions (red = toward podium, blue = away)")
    fig.tight_layout()
    return _png(fig)


# -- Explanation context builder ----------------------------------------------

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

    graph_facts (optional) keys: driver_at_circuit (rows), driver_at_circuit_ran
    (bool), constructor_reliability (rows).
    actual_finish: actual finish position when the race is in the past.
    """
    ctx: dict = {
        "driver": driver_name,
        "constructor": constructor_name,
        "circuit": circuit_name,
        "race": race_name,
        "podium_score": prediction["podium_score"],
        "predicted_podium": bool(prediction["predicted_podium"]),
        "threshold": prediction["threshold"],
        "filled_in": prediction["filled_in"],
        "top_positive": shap_result["top_positive"],
        "top_negative": shap_result["top_negative"],
        "global_importance": shap_result["global_importance"],
        "global_importance_source": shap_result.get("global_importance_source", SRC_NONE),
        "base_value": shap_result["base_value"],
    }

    # M1 numbers a pit-lane start last_slot+1 with grid_is_zero=1; only ~0.1% of the
    # training starts are pit-lane starts, so the model barely knows this situation.
    names, values = shap_result.get("feature_names", []), shap_result.get("feature_values", [])
    if "grid_is_zero" in names and values and values[names.index("grid_is_zero")] == 1:
        ctx["pit_lane_start"] = PIT_LANE_NOTE

    if actual_finish is not None:
        ctx["actual_finish"] = actual_finish
        actual_podium = actual_finish <= 3
        if actual_podium != ctx["predicted_podium"]:
            ctx["prediction_mismatch"] = (
                "The model's prediction did not match the actual result "
                "(predicted %s, actual finish P%d)."
                % ("a podium" if ctx["predicted_podium"] else "no podium", actual_finish)
            )

    # driver_at_circuit_ran: True -> query ran (rows may be []); False/absent -> skipped/failed
    if graph_facts is not None:
        drv_rows = graph_facts.get("driver_at_circuit", [])
        drv_ran = graph_facts.get("driver_at_circuit_ran", False)
        if drv_rows:
            r = drv_rows[0]
            ctx["driver_circuit_history"] = {
                "circuit": r.get("circuit", circuit_name),
                "starts": r.get("starts", 0),
                "avg_finish": r.get("avg_finish"),
                "wins": r.get("wins", 0),
                "podiums": r.get("podiums", 0),
                "note": "restricted to races before this event",
            }
        elif drv_ran:
            ctx["driver_circuit_history"] = {
                "note": "No earlier starts for %s at %s in the graph." % (driver_name, circuit_name)
            }

        con_rows = graph_facts.get("constructor_reliability", [])
        if con_rows:
            r = con_rows[0]
            ctx["constructor_reliability"] = {
                "constructor": r.get("constructor", constructor_name),
                "entries": r.get("entries"),
                "reliability_pct": r.get("reliability_pct"),
                "scope_note": r.get("scope_note") or (RELIABILITY_SCOPE + " Races before this event only."),
            }

    return ctx


# -- LLM explanation prompt builder -------------------------------------------

def _global_block(ctx: dict) -> str:
    imp = ctx.get("global_importance")
    src = ctx.get("global_importance_source", SRC_NONE)
    if not imp or src == SRC_NONE:
        return "\nGlobal feature importance is not available for this model."
    names = ", ".join(c["label"] for c in imp)
    if src == SRC_BACKGROUND:
        where = "On a 200-row sample of training races"
    else:
        where = "According to the saved global-importance file"
    return ("\n%s the model relied most on: %s. "
            "(This describes the model's reliance, not causation.)" % (where, names))


def build_explanation_prompt(ctx: dict) -> str:
    """Render the context into the three-part prompt (Persona / Context / Task)."""
    verdict = "PODIUM" if ctx["predicted_podium"] else "NOT ON PODIUM"

    pos_lines = "\n".join(
        "  * %s (value %s, SHAP %+.4f)" % (c["label"], c["value"], c["shap"])
        for c in ctx["top_positive"])
    neg_lines = "\n".join(
        "  * %s (value %s, SHAP %+.4f)" % (c["label"], c["value"], c["shap"])
        for c in ctx["top_negative"])

    filled = ("No features were estimated." if not ctx.get("filled_in")
              else "Estimated features: " + "; ".join(ctx["filled_in"]) + ".")

    graph_block = ""
    dch = ctx.get("driver_circuit_history")
    if dch:
        if "starts" in dch:
            graph_block += (
                "\nDriver's record at %s (before this race): %s starts, avg finish %s, "
                "%s win(s), %s podium(s)."
                % (dch.get("circuit", ctx["circuit"]), dch["starts"], dch["avg_finish"],
                   dch["wins"], dch["podiums"]))
        else:
            graph_block += "\n" + dch.get("note", "")
    elif "driver_circuit_history" not in ctx:
        graph_block += "\nGraph facts (driver circuit history) were not available for this prediction."

    cr = ctx.get("constructor_reliability")
    if cr:
        graph_block += (
            "\nConstructor finish rate (before this race): %s%% from %s entries (%s)."
            % (cr["reliability_pct"], cr["entries"],
               cr.get("scope_note", "all causes of retirement counted")))

    actual_line = ""
    if "actual_finish" in ctx:
        actual_line = "\nActual race finish: P%d." % ctx["actual_finish"]
    if ctx.get("pit_lane_start"):
        actual_line += "\n" + ctx["pit_lane_start"]
    mismatch_line = ""
    mismatch_rule = ""
    if ctx.get("prediction_mismatch"):
        mismatch_line = "\n" + ctx["prediction_mismatch"]
        mismatch_rule = (
            "\n7. The prediction did not match the actual result. Say so plainly in one "
            "sentence and do NOT invent reasons for the difference; only describe what the "
            "model relied on.")

    prompt = """You are an expert Formula 1 analyst explaining a podium-score model to a fan.

CONTEXT
-------
Driver      : %(driver)s
Constructor : %(constructor)s
Circuit     : %(circuit)s
Race        : %(race)s
Model score : %(score).3f  (scale 0 to 1; NOTE: this is a model score, not a calibrated
              probability. The model was trained with class weighting, so scores run
              higher than the real ~13.5%% podium rate)
Predicted result : %(verdict)s  (threshold %(thr).4f)
%(filled)s%(actual)s%(mismatch)s
%(global)s

FEATURES THAT PUSHED THE SCORE UP (model relied on these toward a podium):
%(pos)s

FEATURES THAT PUSHED THE SCORE DOWN (model relied on these away from a podium):
%(neg)s
%(graph)s

TASK
----
Write 3-4 sentences explaining this prediction to a non-technical Formula 1 fan.
Rules you must follow:
1. Name the top features and say whether they pushed the score up or down.
2. Describe magnitude in plain language ("strongly", "slightly", etc.) based on the
   SHAP values, but do NOT quote the raw SHAP numbers to the fan.
3. Do NOT say a feature "caused" the podium or miss - the model relied on that
   feature; it may not reflect what actually happened.
4. Do NOT say "probability" - say "model score" or "model prediction".
5. Use only the numbers and facts given in this context. Do not invent lap times,
   points totals, or other facts.
6. If features were estimated, say that some inputs were not available and
   default values were used.%(rule7)s
""" % {
        "driver": ctx["driver"], "constructor": ctx["constructor"],
        "circuit": ctx["circuit"], "race": ctx["race"],
        "score": ctx["podium_score"], "verdict": verdict, "thr": ctx["threshold"],
        "filled": filled, "actual": actual_line, "mismatch": mismatch_line,
        "global": _global_block(ctx),
        "pos": pos_lines or "  (none)", "neg": neg_lines or "  (none)",
        "graph": graph_block, "rule7": mismatch_rule,
    }
    return prompt.strip()
