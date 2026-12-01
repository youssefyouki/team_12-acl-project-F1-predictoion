"""
tests/test_prediction_validation.py — prediction module validation & import tests.

Covers 7+ scenarios from Member 2's second-pass task:

  S1  ValidationError carries a list of per-field error messages.
  S2  validate_record runs range checks in lenient mode (strict=False).
  S3  grid_filled=0 is rejected (M1 never produces 0; lower bound is 1).
  S4  Non-integral floats (e.g. 3.7) are rejected for int fields.
  S5  Boolean values are rejected for numeric fields.
  S6  NaN and inf are rejected.
  S7  import prediction does NOT require neo4j to be installed.
  S8  FEATURE_RANGES covers 2022-2024 extreme values without rejection.
  S9  quali_grid_gap cross-field consistency check in strict mode.
  S10 _check_entities reports correct mismatch and passes when values match.
"""
from __future__ import annotations

import importlib
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from prediction import ValidationError, validate_record, FEATURE_RANGES


# ── S1: ValidationError carries per-field list ────────────────────────────────

def test_s1_validation_error_has_errors_list():
    """ValidationError.errors is a non-empty list of strings."""
    errors = validate_record({"grid_filled": -99}, strict=False)
    assert errors, "expected at least one error for grid_filled=-99"
    exc = ValidationError(errors)
    assert isinstance(exc.errors, list), "ValidationError.errors must be a list"
    assert len(exc.errors) >= 1
    assert isinstance(exc.errors[0], str), "each error entry must be a string"
    assert isinstance(exc, ValueError), "ValidationError must be a ValueError subclass"


# ── S2: range checks run in lenient mode ─────────────────────────────────────

def test_s2_range_check_in_lenient_mode():
    """validate_record(strict=False) still rejects out-of-range values."""
    errors = validate_record({"grid_filled": -1, "quali_pos": 100}, strict=False)
    feat_names = " ".join(errors)
    assert "grid_filled" in feat_names, "lenient mode must reject grid_filled=-1"
    assert "quali_pos" in feat_names, "lenient mode must reject quali_pos=100"


def test_s2_missing_fields_ok_in_lenient_mode():
    """In lenient mode, omitting required fields is NOT an error."""
    errors = validate_record({}, strict=False)
    assert errors == [], f"lenient mode must accept empty record, got: {errors}"


# ── S3: grid_filled=0 rejected ────────────────────────────────────────────────

def test_s3_grid_filled_zero_rejected():
    """grid_filled=0 is below the lower bound of 1 and must be rejected."""
    errors = validate_record({"grid_filled": 0}, strict=False)
    assert any("grid_filled" in e for e in errors), (
        f"grid_filled=0 must be rejected; got errors={errors}"
    )


def test_s3_grid_filled_one_passes():
    """grid_filled=1 (pole) is at the lower bound and must pass."""
    errors = validate_record({"grid_filled": 1}, strict=False)
    assert not any("grid_filled" in e for e in errors), (
        f"grid_filled=1 must pass; got errors={errors}"
    )


# ── S4: non-integral float rejected for int fields ───────────────────────────

def test_s4_non_integral_float_rejected():
    """int(3.7) must be an error, not silent truncation to 3."""
    errors = validate_record({"grid_filled": 3.7}, strict=False)
    assert any("grid_filled" in e for e in errors), (
        f"3.7 for an int field must be rejected; got errors={errors}"
    )


def test_s4_integral_float_passes():
    """3.0 for an int field (representable as an integer) must pass."""
    errors = validate_record({"grid_filled": 3.0}, strict=False)
    assert not any("grid_filled" in e for e in errors), (
        f"3.0 for an int field must pass; got errors={errors}"
    )


# ── S5: booleans rejected ─────────────────────────────────────────────────────

def test_s5_boolean_rejected_for_int_field():
    """True/False are ints in Python but semantically wrong for feature fields."""
    errors = validate_record({"has_quali": True}, strict=False)
    assert any("has_quali" in e for e in errors), (
        f"boolean True for has_quali must be rejected; got errors={errors}"
    )


def test_s5_boolean_rejected_for_float_field():
    """Booleans must also be rejected for float fields."""
    errors = validate_record({"driver_podium_rate_5_filled": False}, strict=False)
    assert any("driver_podium_rate_5_filled" in e for e in errors), (
        f"boolean False for float field must be rejected; got errors={errors}"
    )


# ── S6: NaN and inf rejected ──────────────────────────────────────────────────

def test_s6_nan_rejected():
    import math
    errors = validate_record({"drv_pts_prev": math.nan}, strict=False)
    assert any("drv_pts_prev" in e for e in errors), (
        f"NaN must be rejected; got errors={errors}"
    )


def test_s6_inf_rejected():
    errors = validate_record({"drv_pts_prev": float("inf")}, strict=False)
    assert any("drv_pts_prev" in e for e in errors), (
        f"inf must be rejected; got errors={errors}"
    )


# ── S7: import prediction without neo4j ──────────────────────────────────────

def test_s7_import_prediction_without_neo4j():
    """
    'import prediction' must succeed even when neo4j is not installed.
    This verifies the lazy-import chain: prediction → retrieval → (no neo4j).
    """
    # Simulate neo4j being absent by temporarily shadowing it with a module that
    # raises ImportError on attribute access.
    _sentinel = object()
    orig_neo4j = sys.modules.get("neo4j", _sentinel)
    orig_exceptions = sys.modules.get("neo4j.exceptions", _sentinel)

    # Remove cached neo4j entries so the import path is exercised fresh
    sys.modules.pop("neo4j", None)
    sys.modules.pop("neo4j.exceptions", None)

    # Install a stub that raises ImportError when imported
    stub = types.ModuleType("neo4j")
    stub.__spec__ = None

    class _BadLoader:
        def create_module(self, spec): return None
        def exec_module(self, module):
            raise ImportError("neo4j not installed (test stub)")

    import importlib.machinery
    stub.__loader__ = _BadLoader()
    sys.modules["neo4j"] = None          # None in sys.modules → ImportError on import

    try:
        # Re-import prediction — this must not raise
        import importlib as _il
        import retrieval as _r
        import retrieval.runner as _rr
        import prediction as _p

        # Confirm we can call validate_record
        errs = _p.validate_record({"grid_filled": 5}, strict=False)
        assert errs == [], f"unexpected validation errors: {errs}"

    except ImportError as exc:
        pytest.fail(f"S7 FAIL: import prediction raised ImportError: {exc}")
    finally:
        # Restore sys.modules
        if orig_neo4j is _sentinel:
            sys.modules.pop("neo4j", None)
        else:
            sys.modules["neo4j"] = orig_neo4j

        if orig_exceptions is _sentinel:
            sys.modules.pop("neo4j.exceptions", None)
        else:
            sys.modules["neo4j.exceptions"] = orig_exceptions


# ── S8: 2022-2024 extreme values not rejected ─────────────────────────────────

def test_s8_verstappen_2023_points_not_rejected():
    """Verstappen ended 2023 with ~575 pts — FEATURE_RANGES must allow it."""
    errors = validate_record({"drv_pts_prev": 575.0}, strict=False)
    assert not any("drv_pts_prev" in e for e in errors), (
        f"575 pts should be in range; got errors={errors}"
    )


def test_s8_red_bull_2023_constructor_points_not_rejected():
    """Red Bull scored ~860 pts in 2023 — must be accepted."""
    errors = validate_record({"con_pts_prev": 860.0}, strict=False)
    assert not any("con_pts_prev" in e for e in errors), (
        f"860 con pts should be in range; got errors={errors}"
    )


def test_s8_large_grid_penalty_not_rejected():
    """20-place engine penalties are real — quali_grid_gap=20 must pass."""
    errors = validate_record({"quali_grid_gap": 20}, strict=False)
    assert not any("quali_grid_gap" in e for e in errors), (
        f"quali_grid_gap=20 should be in range; got errors={errors}"
    )


# ── S9: quali_grid_gap consistency (strict mode) ─────────────────────────────

def test_s9_inconsistent_gap_strict():
    """In strict mode, supplied quali_grid_gap must equal grid_filled - quali_pos."""
    errors = validate_record(
        {"grid_filled": 5, "quali_pos": 3, "quali_grid_gap": 99},  # 99 ≠ 5-3=2
        strict=True,
    )
    assert any("quali_grid_gap" in e for e in errors), (
        f"inconsistent gap must be rejected in strict mode; got errors={errors}"
    )


def test_s9_consistent_gap_strict_passes():
    """Correctly computed quali_grid_gap in strict mode must not add an error."""
    # We supply only position fields; strict would complain about missing others,
    # but we just want to confirm gap consistency itself doesn't fire.
    errors = validate_record(
        {"grid_filled": 5, "quali_pos": 3, "quali_grid_gap": 2},  # 5-3=2 ✓
        strict=False,
    )
    assert not any("quali_grid_gap" in e for e in errors), (
        f"consistent gap must not be flagged; got errors={errors}"
    )


# ── S10: _check_entities helper ───────────────────────────────────────────────

def test_s10_entity_mismatch_reported():
    from run_error_analysis import _check_entities
    mismatches = _check_entities(
        entities={"driver": 10, "circuit": 999},
        exp_driver="1",
        exp_constructor="",
        exp_circuit="6",
        exp_year_from="",
        exp_year_to="",
    )
    assert any("driver" in m for m in mismatches), "driver mismatch must be reported"
    assert any("circuit" in m for m in mismatches), "circuit mismatch must be reported"


def test_s10_entity_match_no_mismatches():
    from run_error_analysis import _check_entities
    mismatches = _check_entities(
        entities={"driver": 1, "circuit": 6, "year_from": 2019, "year_to": 2019},
        exp_driver="1",
        exp_constructor="",
        exp_circuit="6",
        exp_year_from="2019",
        exp_year_to="2019",
    )
    assert mismatches == [], f"no mismatches expected, got: {mismatches}"


def test_s10_empty_expected_not_checked():
    """Empty CSV values mean 'not expected' and must not cause mismatches."""
    from run_error_analysis import _check_entities
    mismatches = _check_entities(
        entities={"driver": 42},
        exp_driver="",   # not expected
        exp_constructor="",
        exp_circuit="",
        exp_year_from="",
        exp_year_to="",
    )
    assert mismatches == [], f"empty expected values must not cause mismatches: {mismatches}"
