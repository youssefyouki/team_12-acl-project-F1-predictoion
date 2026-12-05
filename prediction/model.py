"""
prediction/model.py — load the saved M1 XGBoost model and preprocessing artifacts.

Expected files in the model/ directory (created by save_model.py run in Kaggle):
    model/xgb_model.json        — XGBoost model in native JSON format
    model/inference_params.pkl  — te_stats, prior_te, train_median, thr_xgb,
                                   TREE_FEATURES, ENCODE, M

pit-lane start convention (from M1 feature engineering):
    M1 sets grid_filled = last_slot + 1 (NEVER 0) and grid_is_zero = 1.
    grid_filled is therefore always >= 1; the FEATURE_RANGES lower bound is 1.
    At inference, if the caller sets grid_is_zero=1 and omits grid_filled,
    grid_filled is copied from quali_pos.  No background-sample rows have
    grid_is_zero=1, so the model's behaviour on pit-lane starts is extrapolation.

target encoding keys:
    te_stats is keyed by Python int. Numpy ints and numeric strings are coerced
    to int before lookup; truly unknown IDs fall back to the global prior (0.1353).

Scores are NOT calibrated probabilities. The model was trained with
scale_pos_weight = 6.39 to handle class imbalance. The mean score on the
background sample is ~0.34 versus a real podium rate of ~13.5%.
"""

from __future__ import annotations

import hashlib
import os
import threading

import joblib
import numpy as np
import pandas as pd

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError("xgboost is required: pip install xgboost") from exc


def strict_id(value) -> int:
    """Convert an entity ID to int without silent truncation.

    Accepts ints (incl. numpy ints), integral floats (3.0) and digit strings.
    Rejects bool, NaN, 3.7, "3.7" and anything else with ValueError.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"ID must not be a boolean: {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and float(value).is_integer():
            return int(value)
        raise ValueError(f"ID must be a whole number: {value!r}")
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    raise ValueError(f"ID must be a whole number: {value!r}")


class ModelNotFoundError(FileNotFoundError):
    """Raised when model artifacts are missing from disk."""


class ModelLoader:
    """
    Loads the saved XGBoost model + preprocessing pipeline once at startup.

    Usage:
        loader = ModelLoader()                      # default: model/ folder
        result = loader.predict(record_dict)
        # result = {podium_score, predicted_podium, threshold, filled_in}
    """

    def __init__(self, model_dir: str = "model"):
        # Store the absolute path so global importance can find background files
        # from any working directory.
        self.model_dir = os.path.abspath(model_dir)
        model_path  = os.path.join(self.model_dir, "xgb_model.json")
        params_path = os.path.join(self.model_dir, "inference_params.pkl")

        for path in (model_path, params_path):
            if not os.path.exists(path):
                raise ModelNotFoundError(
                    f"{path} not found. Run save_model.py inside the M1 Kaggle "
                    "notebook and place the output files in the model/ folder."
                )

        # XGBoost model
        self.model = XGBClassifier()
        self.model.load_model(model_path)

        # Preprocessing artifacts
        artifacts = joblib.load(params_path)
        self._te_stats_raw: dict = artifacts["te_stats"]
        self.prior_te:      float = float(artifacts["prior_te"])
        self.train_median:  dict  = artifacts["train_median"]   # {col: median}
        self.threshold:     float = float(artifacts["thr_xgb"])
        self.tree_features: list  = list(artifacts["TREE_FEATURES"])
        self.encode:        dict  = dict(artifacts["ENCODE"])   # {id_col: te_col}
        self.M:             int   = int(artifacts["M"])

        # Convert te_stats to plain Python dicts once
        self.te_stats: dict = {
            id_col: {"s": raw["s"], "n": raw["n"]}
            for id_col, raw in self._te_stats_raw.items()
        }

        # Cache for TreeExplainer (populated on first SHAP call; guarded for threads)
        self._explainer = None
        self._explainer_lock = threading.Lock()

        # Fingerprint of the model file; used to detect a stale global_importance.json
        with open(model_path, "rb") as fh:
            self.model_hash = hashlib.sha256(fh.read()).hexdigest()[:16]

    # ------------------------------------------------------------------
    def _is_missing(self, v) -> bool:
        """True when v is None, NaN, or numpy NaN."""
        if v is None:
            return True
        if isinstance(v, float) and np.isnan(v):
            return True
        try:
            if np.isnan(v):
                return True
        except (TypeError, ValueError):
            pass
        return False

    def _target_encode(self, id_col: str, entity_id) -> float:
        """Smoothed podium rate for entity_id from training statistics."""
        st = self.te_stats.get(id_col, {"s": {}, "n": {}})
        s = st["s"].get(entity_id, 0) if entity_id is not None else 0
        n = st["n"].get(entity_id, 0) if entity_id is not None else 0
        return (s + self.M * self.prior_te) / (n + self.M)

    def get_explainer(self):
        """Return a cached shap.TreeExplainer, building it once."""
        with self._explainer_lock:
            if self._explainer is None:
                import shap
                self._explainer = shap.TreeExplainer(self.model)
            return self._explainer

    # ------------------------------------------------------------------
    def _build_row(self, record: dict) -> tuple:
        """
        Apply all imputation and return (row_dict, filled_list).

        This is the single source of truth for feature engineering at inference.
        Both predict() and feature_array() call this method so SHAP always
        sees exactly the same values as predict().

        Returns
        -------
        row    dict[str, float]  — all 18 tree_features filled and ready
        filled list[str]         — plain-English description of each imputed field
        """
        # Normalize: treat NaN as None; never use truthiness tests on numbers
        rec = {k: (None if self._is_missing(v) else v) for k, v in record.items()}
        filled: list = []

        g = rec.get("grid_filled")
        q = rec.get("quali_pos")

        # Starting position is required; refuse if both are missing
        if self._is_missing(g) and self._is_missing(q):
            raise ValueError(
                "Both grid_filled and quali_pos are missing. "
                "Cannot predict without a starting position."
            )

        # has_quali: 1 when qualifying data is present
        has_quali = rec.get("has_quali")
        if self._is_missing(has_quali):
            # q was normalized: None means missing, a number means present
            has_quali = int(q is not None)

        if self._is_missing(g):
            g = q
            filled.append("starting grid position (copied from qualifying position)")
        if self._is_missing(q):
            q = g
            filled.append("qualifying position (copied from grid position)")

        g = float(g)
        q = float(q)

        # grid_is_zero: 1 when original grid slot was 0 (pit-lane start)
        giz = rec.get("grid_is_zero")
        if self._is_missing(giz):
            # M1 never produces grid_filled = 0 (pit-lane starts are last_slot+1 with
            # grid_is_zero=1), so it cannot be inferred from the grid; default to 0.
            giz = 0

        rec["grid_filled"]    = g
        rec["quali_pos"]      = q
        rec["has_quali"]      = int(has_quali)
        # positive gap = driver moved BACK (received a grid penalty)
        rec["quali_grid_gap"] = g - q
        rec["grid_is_zero"]   = int(giz)

        # Target encodings — coerce IDs to int to match te_stats keys
        for id_col, te_col in self.encode.items():
            if self._is_missing(rec.get(te_col)):
                raw_id = rec.get(id_col)
                entity_id = None
                if raw_id is not None:
                    try:
                        entity_id = strict_id(raw_id)
                    except ValueError:
                        filled.append(
                            f"{_label(te_col)} (invalid {id_col} {raw_id!r}: "
                            "overall podium rate used)"
                        )
                te_value = self._target_encode(id_col, entity_id)
                rec[te_col] = te_value
                if entity_id is not None:
                    n = self.te_stats.get(id_col, {}).get("n", {}).get(entity_id, 0)
                    if n == 0:
                        filled.append(
                            f"{_label(te_col)} (unknown {id_col}: "
                            "overall podium rate used)"
                        )

        # Everything else: fill with training median
        row: dict = {}
        for col in self.tree_features:
            v = rec.get(col)
            if self._is_missing(v):
                v = float(self.train_median[col])
                filled.append(f"{_label(col)} (training median {v:.3f})")
            row[col] = float(v)

        return row, filled

    # ------------------------------------------------------------------
    def predict(self, record: dict) -> dict:
        """
        Score one pre-race record.

        Parameters
        ----------
        record : dict
            Must contain at minimum one of:  grid_filled, quali_pos.
            Can optionally contain the remaining TREE_FEATURES and
            ID columns (driverId, constructorId, circuitId) for target encoding.

        Returns
        -------
        dict:
            podium_score     float   model score [0, 1] — NOT a calibrated probability
            predicted_podium int     1 if score >= threshold else 0
            threshold        float   the validation-tuned threshold (0.7241)
            filled_in        list    plain-English descriptions of imputed features
        """
        row, filled = self._build_row(record)
        df   = pd.DataFrame([row])[self.tree_features]
        prob = float(self.model.predict_proba(df)[0, 1])
        return {
            "podium_score":     round(prob, 4),
            "predicted_podium": int(prob >= self.threshold),
            "threshold":        round(self.threshold, 4),
            "filled_in":        filled,
        }

    # ------------------------------------------------------------------
    def feature_array(self, record: dict) -> tuple:
        """
        Return a (1, n_features) array and feature name list for SHAP.

        Uses _build_row() so the array is ALWAYS identical to what predict()
        feeds the model — no separate imputation logic.
        """
        row, _ = self._build_row(record)
        X = pd.DataFrame([row])[self.tree_features].values
        return X, self.tree_features


# Plain-English labels used in filled_in messages
_LABELS = {
    "grid_filled":                      "starting grid position",
    "grid_is_zero":                     "pit-lane start flag",
    "quali_pos":                        "qualifying position",
    "quali_grid_gap":                   "qualifying-to-grid gap",
    "has_quali":                        "qualifying data flag",
    "driver_podium_rate_5_filled":      "driver podium rate (last 5 races)",
    "driver_points_avg_5_filled":       "driver avg points (last 5 races)",
    "is_first_race_driver":             "driver debut race flag",
    "constructor_podium_rate_5_filled": "constructor podium rate (last 5 races)",
    "constructor_points_avg_5_filled":  "constructor avg points (last 5 races)",
    "is_first_race_constructor":        "constructor debut race flag",
    "drv_pts_prev":                     "driver championship points (prev round)",
    "drv_standing_prev":                "driver championship standing (prev round)",
    "con_pts_prev":                     "constructor points (prev round)",
    "con_standing_prev":                "constructor standing (prev round)",
    "driver_te":                        "driver historical podium rate",
    "constructor_te":                   "constructor historical podium rate",
    "circuit_te":                       "circuit historical podium rate",
}

def _label(feat: str) -> str:
    return _LABELS.get(feat, feat)
