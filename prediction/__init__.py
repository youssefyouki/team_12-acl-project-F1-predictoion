"""
prediction/__init__.py — public API for the podium-prediction module.

Usage (Member 4 / Streamlit app):

    from prediction import PodiumPredictor
    from retrieval.runner import GraphRunner

    predictor = PodiumPredictor()           # loads model once at startup

    # --- from chat intent (pre-filled fields) ---
    result = predictor.predict(record)
    # result = {podium_score, predicted_podium, threshold, filled_in}

    # --- full explanation with graph-grounded context ---
    with GraphRunner() as runner:
        exp = predictor.explain(
            record,
            driver_id=1, constructor_id=131, circuit_id=9,
            race_date="2024-07-07", race_name="2024 British Grand Prix",
            driver_name="Lewis Hamilton", constructor_name="Mercedes",
            circuit_name="Silverstone",
            runner=runner,
        )
    # exp = {prediction, shap, context, prompt, waterfall_fig, bar_fig}

FEATURE RANGES (for the Streamlit input form validation)
---------------------------------------------------------
Ranges are derived from shap_background.npy (200 training rows) with
small headroom added so valid competition values are never rejected.

grid_filled           int     0 – 28   (0 = pit-lane start, 1 = pole)
quali_pos             int     1 – 28
quali_grid_gap        int     -5 – 7   (positive = moved BACK due to grid penalty;
                                        gap = grid_filled - quali_pos)
has_quali             int     0 or 1
grid_is_zero          int     0 or 1   (1 = pit-lane start, inferred from grid_filled=0)
driver_podium_rate_5_filled     float   0.0 – 1.0
driver_points_avg_5_filled      float   0.0 – 25.0   (observed max 22.2)
is_first_race_driver            int     0 or 1
constructor_podium_rate_5_filled float  0.0 – 1.0
constructor_points_avg_5_filled  float  0.0 – 42.0   (observed max 38.0)
is_first_race_constructor       int     0 or 1
drv_pts_prev          float   0.0 – 350.0  (observed max 302.0)
drv_standing_prev     int     0 – 52   (0 before any standings exist, e.g. round 1;
                                        observed max 52)
con_pts_prev          float   0.0 – 550.0  (observed max 495.0)
con_standing_prev     int     0 – 16   (0 before standings; observed max 16)
driver_te             float   0.0 – 1.0  (auto-computed; not shown in form)
constructor_te        float   0.0 – 1.0  (auto-computed; not shown in form)
circuit_te            float   0.0 – 1.0  (auto-computed; not shown in form)

NOTES
-----
- Scores are NOT calibrated probabilities. The model was trained with
  scale_pos_weight = 6.39.  Call the output a "model score", not a probability.
- Target encodings come from training data up to 2019. Drivers who debuted after
  2019 (e.g. Leclerc, Norris, Verstappen in their first seasons) fall back to the
  global prior (~0.135).
"""

from __future__ import annotations

import math
import os
from typing import Optional

from retrieval import driver_at_circuit_before, constructor_reliability_before
from .explain import build_explanation_context, build_explanation_prompt, shap_explanation
from .model import ModelLoader, ModelNotFoundError

# ── Feature validation ranges ──────────────────────────────────────────────────
# (min, max, type)  — used by the Streamlit form for input validation.
# Ranges derived from shap_background.npy + domain knowledge (see module docstring).
# Target-encoded features (driver_te, constructor_te, circuit_te) are computed
# automatically and excluded from the manual form.
FEATURE_RANGES: dict = {
    # grid 1-28 for normal starts; 0 is a pit-lane start
    "grid_filled":                    (0, 28,    int),
    "quali_pos":                      (1, 28,    int),
    # positive = driver moved BACK (received grid penalty)
    # observed -3 to +5 in background; small headroom added
    "quali_grid_gap":                 (-5, 7,    int),
    "has_quali":                      (0, 1,     int),
    "grid_is_zero":                   (0, 1,     int),
    "driver_podium_rate_5_filled":    (0.0, 1.0, float),
    # observed max 22.2; cap at 25 for headroom
    "driver_points_avg_5_filled":     (0.0, 25.0, float),
    "is_first_race_driver":           (0, 1,     int),
    "constructor_podium_rate_5_filled": (0.0, 1.0, float),
    # observed max 38.0; cap at 42 for headroom
    "constructor_points_avg_5_filled":  (0.0, 42.0, float),
    "is_first_race_constructor":      (0, 1,     int),
    # observed max 302; cap at 350 for headroom
    "drv_pts_prev":                   (0.0, 350.0, float),
    # 0 when no standings yet (round 1); observed max 52
    "drv_standing_prev":              (0, 52,    int),
    # observed max 495; cap at 550
    "con_pts_prev":                   (0.0, 550.0, float),
    # 0 when no standings yet; observed max 16
    "con_standing_prev":              (0, 16,    int),
}

FEATURE_HELP: dict = {
    "grid_filled":                    "Starting grid position (1 = pole, 0 = pit-lane start).",
    "quali_pos":                      "Qualifying position (1 = fastest in qualifying).",
    "quali_grid_gap":                 "gap = grid_filled − quali_pos. POSITIVE means the driver moved BACK (grid penalty applied).",
    "has_quali":                      "1 if the driver participated in qualifying, 0 if no qualifying data exists.",
    "grid_is_zero":                   "1 if the driver started from the pit lane (grid = 0). Auto-inferred from grid_filled=0 if omitted.",
    "driver_podium_rate_5_filled":    "Fraction of the driver's last 5 races that ended P1–P3 (0–1).",
    "driver_points_avg_5_filled":     "Driver's average points per race over their last 5 starts.",
    "is_first_race_driver":           "1 if this is the driver's debut race.",
    "constructor_podium_rate_5_filled": "Fraction of the constructor's last 5 races that ended P1–P3.",
    "constructor_points_avg_5_filled":  "Constructor's average points per race over their last 5 starts.",
    "is_first_race_constructor":      "1 if this is the constructor's debut race.",
    "drv_pts_prev":                   "Driver's total championship points after the previous round.",
    "drv_standing_prev":              "Driver's championship position after the previous round (0 at round 1).",
    "con_pts_prev":                   "Constructor's total championship points after the previous round.",
    "con_standing_prev":              "Constructor's championship position after the previous round (0 at round 1).",
}

# Features required when strict=True (manual input mode)
_REQUIRED_STRICT = set(FEATURE_RANGES.keys()) - {"has_quali", "grid_is_zero", "quali_grid_gap"}


def validate_record(record: dict, strict: bool = False) -> list:
    """
    Return a list of validation error messages.  Empty list means valid.

    Parameters
    ----------
    record : dict
        Feature values as provided by the user or extracted from chat context.
    strict : bool
        If True (manual input mode), every field in FEATURE_RANGES (except
        auto-derived ones) is required, and at least one starting position
        (grid_filled or quali_pos) must be present. Missing required fields are
        reported as errors and no imputation happens.
        If False (chat-prefill mode), missing values are allowed and are imputed.

    Notes
    -----
    - Non-integral values for int fields (e.g. 3.7) are rejected.
    - Booleans are rejected (True/False are ints in Python but semantically wrong).
    - NaN and inf are rejected.
    """
    errors: list = []

    # Strict-mode: check required fields present
    if strict:
        for feat in _REQUIRED_STRICT:
            if record.get(feat) is None:
                errors.append(f"{feat}: required in manual mode (not provided)")
        # Need at least one starting position
        g = record.get("grid_filled")
        q = record.get("quali_pos")
        if (g is None) and (q is None):
            errors.append(
                "At least one starting position (grid_filled or quali_pos) is required."
            )

    for feat, (lo, hi, ftype) in FEATURE_RANGES.items():
        v = record.get(feat)
        if v is None:
            continue   # missing values handled above (strict) or imputed at prediction time

        # Reject booleans
        if isinstance(v, bool):
            errors.append(f"{feat}: must not be a boolean, got {v!r}")
            continue

        # Reject NaN / inf
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            errors.append(f"{feat}: must not be NaN or infinity, got {v!r}")
            continue

        # For int fields, reject non-integral floats (3.7 is not a valid int field)
        if ftype is int:
            if isinstance(v, float) and not v.is_integer():
                errors.append(
                    f"{feat}: must be an integer (got float {v}). "
                    "Provide a whole number."
                )
                continue
            try:
                v_typed = int(v)
            except (ValueError, TypeError):
                errors.append(f"{feat}: must be an integer, got {v!r}")
                continue
        else:
            try:
                v_typed = float(v)
            except (ValueError, TypeError):
                errors.append(f"{feat}: must be a number, got {v!r}")
                continue

        if not (lo <= v_typed <= hi):
            errors.append(
                f"{feat}: must be between {lo} and {hi}, got {v_typed}"
            )

    return errors


# ── PodiumPredictor ────────────────────────────────────────────────────────────

class PodiumPredictor:
    """
    High-level interface for the prediction tab.
    Instantiated once and reused across Streamlit reruns.
    """

    def __init__(self, model_dir: str = "model"):
        try:
            self._loader = ModelLoader(model_dir)
            self.ready   = True
            self.error   = None
        except ModelNotFoundError as exc:
            self._loader = None
            self.ready   = False
            self.error   = str(exc)

    # ------------------------------------------------------------------
    def predict(self, record: dict, strict: bool = False) -> dict:
        """
        Run the XGBoost model on one pre-race record.

        Parameters
        ----------
        strict : bool
            If True (manual form), validation refuses missing/out-of-range values.
            If False (chat-prefill), missing values are imputed.
        """
        if not self.ready:
            raise ModelNotFoundError(self.error)
        if strict:
            errs = validate_record(record, strict=True)
            if errs:
                raise ValueError(
                    "Manual input validation failed:\n" + "\n".join(f"  • {e}" for e in errs)
                )
        return self._loader.predict(record)

    # ------------------------------------------------------------------
    def explain(
        self,
        record: dict,
        *,
        driver_id: Optional[int] = None,
        constructor_id: Optional[int] = None,
        circuit_id: Optional[int] = None,
        race_date: Optional[str] = None,
        race_year: Optional[int] = None,
        driver_name: str = "the driver",
        constructor_name: str = "the constructor",
        circuit_name: str = "this circuit",
        race_name: str = "this race",
        actual_finish: Optional[int] = None,
        runner=None,
        strict: bool = False,
    ) -> dict:
        """
        Predict + compute SHAP + retrieve graph facts + build LLM prompt.

        Returns
        -------
        dict: prediction, shap, context, prompt, waterfall_fig, bar_fig
        """
        if not self.ready:
            raise ModelNotFoundError(self.error)
        if strict:
            errs = validate_record(record, strict=True)
            if errs:
                raise ValueError(
                    "Manual input validation failed:\n" + "\n".join(f"  • {e}" for e in errs)
                )

        # prediction and SHAP share one _build_row call (via predict + feature_array)
        prediction  = self._loader.predict(record)
        shap_result = shap_explanation(self._loader, record)

        # Graph facts (driver's circuit history + constructor reliability)
        graph_facts: dict = {}
        if runner is not None and circuit_id is not None and driver_id is not None and race_date:
            drv_rows = driver_at_circuit_before(driver_id, circuit_id, race_date, runner)
            graph_facts["driver_at_circuit"] = drv_rows  # may be []

        if runner is not None and constructor_id is not None and race_date:
            yr_from = (race_year - 3) if race_year else 2010
            con_rows = constructor_reliability_before(constructor_id, yr_from, race_date, runner)
            if con_rows:
                graph_facts["constructor_reliability"] = con_rows

        context = build_explanation_context(
            prediction, shap_result, graph_facts,
            driver_name=driver_name,
            constructor_name=constructor_name,
            circuit_name=circuit_name,
            race_name=race_name,
            actual_finish=actual_finish,
        )
        prompt = build_explanation_prompt(context)

        return {
            "prediction":    prediction,
            "shap":          shap_result,
            "context":       context,
            "prompt":        prompt,
            "waterfall_fig": shap_result["waterfall_fig"],
            "bar_fig":       shap_result["bar_fig"],
        }
