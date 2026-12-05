"""Model-dependent tests (skipped when model/ is missing)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

from prediction import ValidationError, validate_record, FEATURE_RANGES
from prediction import explain as ex
from prediction.model import ModelLoader, strict_id

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.model


# -- SHAP vs predict -----------------------------------------------------------

def test_shap_base_plus_sum_reproduces_the_predict_score(predictor, record):
    rec = dict(record, driverId=830, constructorId=9, circuitId=9)
    score = predictor.predict(rec)["podium_score"]
    s = ex.shap_explanation(predictor._loader, rec)
    logit = s["base_value"] + sum(s["shap_values"])
    assert abs(1 / (1 + np.exp(-logit)) - score) < 2e-3


def test_shap_row_equals_the_row_predict_scores(predictor, record):
    rec = dict(record, driverId=1, constructorId=131, circuitId=9)
    X, names = predictor._loader.feature_array(rec)
    row, _ = predictor._loader._build_row(rec)
    assert list(X[0]) == [row[n] for n in names]


# -- Item 3: entity IDs and target encoding ------------------------------------

def _te(predictor, rec):
    X, names = predictor._loader.feature_array(rec)
    return dict(zip(names, X[0]))


def test_driver_id_changes_driver_te(predictor, record):
    without = _te(predictor, record)["driver_te"]
    with_id = _te(predictor, dict(record, driverId=1))["driver_te"]
    assert abs(without - predictor._loader.prior_te) < 1e-12
    assert with_id > 0.4 and with_id != without          # Hamilton


def test_explain_copies_ids_into_the_record(predictor, record):
    e = predictor.explain(record, driver_id=1, constructor_id=131, circuit_id=9)
    te = dict(zip(e["shap"]["feature_names"], e["shap"]["feature_values"]))
    for col in ("driver_te", "constructor_te", "circuit_te"):
        assert abs(te[col] - predictor._loader.prior_te) > 1e-6, col


def test_explain_does_not_mutate_or_override_the_callers_record(predictor, record):
    rec = dict(record, driverId=830)
    snapshot = dict(rec)
    e = predictor.explain(rec, driver_id=1)
    assert rec == snapshot                                 # caller's dict untouched
    expected = _te(predictor, dict(record, driverId=830))["driver_te"]
    got = dict(zip(e["shap"]["feature_names"], e["shap"]["feature_values"]))["driver_te"]
    assert abs(got - expected) < 1e-9                      # the ID already in the record wins


def test_unknown_id_gives_prior_and_says_so(predictor, record):
    out = predictor.predict(dict(record, driverId=99999))
    assert any("unknown driverId" in f for f in out["filled_in"])
    assert abs(_te(predictor, dict(record, driverId=99999))["driver_te"]
               - predictor._loader.prior_te) < 1e-12


@pytest.mark.parametrize("bad", [3.7, 0, -5, True, "abc", float("nan")])
def test_bad_ids_are_refused(predictor, record, bad):
    with pytest.raises(ValidationError):
        predictor.explain(record, driver_id=bad)
    assert validate_record(dict(record, driverId=bad))


def test_strict_id_does_not_truncate():
    assert strict_id(3) == 3 and strict_id(np.int64(4)) == 4 and strict_id("5") == 5
    assert strict_id(6.0) == 6
    for bad in (3.7, "3.7", True, None, float("inf")):
        with pytest.raises(ValueError):
            strict_id(bad)


def test_model_notes_invalid_id_in_filled_in(predictor, record):
    out = predictor._loader.predict(dict(record, driverId=3.7))
    assert any("invalid driverId" in f for f in out["filled_in"])


# -- Item 8 --------------------------------------------------------------------

@pytest.mark.parametrize("strict", [False, True])
def test_i8_gap_contradiction_is_an_error_in_both_modes(strict):
    errs = validate_record({"grid_filled": 5, "quali_pos": 3, "quali_grid_gap": 9}, strict=strict)
    assert any(e.startswith("quali_grid_gap:") and "supplied 9" in e for e in errs)


@pytest.mark.parametrize("strict", [False, True])
def test_i8_has_quali_contradictions(strict):
    e1 = validate_record({"grid_filled": 5, "has_quali": 1}, strict=strict)
    e2 = validate_record({"grid_filled": 5, "quali_pos": 3, "has_quali": 0}, strict=strict)
    assert any(e.startswith("has_quali:") for e in e1)
    assert any(e.startswith("has_quali:") for e in e2)


def test_i8_consistent_values_pass():
    assert validate_record({"grid_filled": 5, "quali_pos": 3, "quali_grid_gap": 2,
                            "has_quali": 1}) == []
    assert validate_record({"grid_filled": 5, "quali_pos": 5, "has_quali": 0}) == []


def test_i8_quali_pos_zero_gives_a_single_message_in_strict_mode():
    errs = [e for e in validate_record({"quali_pos": 0}, strict=True) if e.startswith("quali_pos")]
    assert len(errs) == 1


def test_i8_feature_ranges_equal_the_generated_json_and_cover_observed():
    path = os.path.join(ROOT, "model", "feature_ranges.json")
    if not os.path.exists(path):
        pytest.skip("run make_feature_ranges.py")
    feats = json.load(open(path))["features"]
    assert set(feats) == set(FEATURE_RANGES)
    for name, f in feats.items():
        lo, hi, _ = FEATURE_RANGES[name]
        assert (lo, hi) == (f["min"], f["max"]), name
        assert lo <= f["observed_min"] and hi >= f["observed_max"], name


def test_i8_no_unused_imports():
    import ast
    for rel, name in (("prediction/__init__.py", "os"), ("prediction/explain.py", "lru_cache")):
        tree = ast.parse(open(os.path.join(ROOT, rel), encoding="utf-8").read())
        imported = {a.asname or a.name for n in ast.walk(tree)
                    if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        assert name not in imported, "%s still imports %s" % (rel, name)


# -- Item 7 --------------------------------------------------------------------

def test_i7_prompt_prints_score_on_0_1_scale(predictor, record):
    p = predictor.explain(record)["prompt"]
    line = [l for l in p.splitlines() if l.startswith("Model score")][0]
    assert "%" not in line.split("(")[0]
    score = predictor.predict(record)["podium_score"]
    assert ("%.3f" % score) in line and "not a calibrated" in p


@pytest.mark.parametrize("finish,predicted", [(5, True), (1, False)])
def test_i7_mismatch_line_and_rule_when_prediction_is_wrong(predictor, record, finish, predicted):
    rec = dict(record) if predicted else dict(record, grid_filled=20, quali_pos=20)
    e = predictor.explain(rec, actual_finish=finish)
    assert bool(e["prediction"]["predicted_podium"]) is predicted
    assert "did not match the actual result" in e["context"]["prediction_mismatch"]
    assert "7. The prediction did not match" in e["prompt"]
    assert "do NOT invent reasons" in e["prompt"]


def test_i7_no_mismatch_line_when_prediction_is_right(predictor, record):
    e = predictor.explain(record, actual_finish=1)
    assert "prediction_mismatch" not in e["context"] and "7." not in e["prompt"].split("TASK")[1]


def test_i7_global_importance_source_and_stale_json(predictor, record, tmp_path):
    e = predictor.explain(record)
    assert e["context"]["global_importance_source"] in (ex.SRC_BACKGROUND, ex.SRC_JSON)
    d = str(tmp_path)
    for f in os.listdir(os.path.join(ROOT, "model")):
        shutil.copy(os.path.join(ROOT, "model", f), d)
    # a cache written for another model must be ignored
    with open(os.path.join(d, "global_importance.json"), "w") as fh:
        json.dump({"source": "x", "model_sha256": "deadbeef",
                   "features": [{"feature": "a", "label": "STALE", "mean_abs_shap": 9}]}, fh)
    loader = ModelLoader(d)
    ex._GLOBAL_IMPORTANCE.clear()
    imp, src = ex._load_global_importance(loader)
    assert src == ex.SRC_BACKGROUND and imp[0]["label"] != "STALE"
    blob = json.load(open(os.path.join(d, "global_importance.json")))
    assert blob["model_sha256"] == loader.model_hash and blob["source"] == ex.SRC_BACKGROUND
    ex._GLOBAL_IMPORTANCE.clear()
    assert ex._load_global_importance(loader)[1] == ex.SRC_JSON        # now read from the file
    os.remove(os.path.join(d, "shap_background.npy"))
    os.remove(os.path.join(d, "global_importance.json"))
    ex._GLOBAL_IMPORTANCE.clear()
    assert ex._load_global_importance(loader) == ([], ex.SRC_NONE)
    prompt = ex.build_explanation_prompt({
        "driver": "d", "constructor": "c", "circuit": "x", "race": "r", "podium_score": 0.5,
        "predicted_podium": False, "threshold": 0.7, "filled_in": [], "top_positive": [],
        "top_negative": [], "global_importance": [], "global_importance_source": ex.SRC_NONE})
    assert "not available" in prompt
    ex._GLOBAL_IMPORTANCE.clear()


def test_i7_four_threads_produce_four_png_pairs(predictor, record):
    predictor._loader.get_explainer()
    out, errs = [None] * 4, []

    def work(i):
        try:
            out[i] = ex.shap_explanation(predictor._loader,
                                         dict(record, grid_filled=1 + i, quali_pos=1 + i))
        except Exception as exc:  # noqa: BLE001
            errs.append(repr(exc))

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    for o in out:
        assert o["waterfall_fig"][:4] == b"\x89PNG" and len(o["waterfall_fig"]) > 5000
        assert o["bar_fig"][:4] == b"\x89PNG" and len(o["bar_fig"]) > 5000
    import matplotlib.pyplot as plt
    assert plt.get_fignums() == []                          # no pyplot state used


def test_i7_figures_use_plain_english_labels_and_no_pyplot():
    import inspect
    src = inspect.getsource(ex._waterfall_png) + inspect.getsource(ex._bar_png)
    assert "_label(" in src
    import ast
    imports = [ast.unparse(n) for n in ast.walk(ast.parse(inspect.getsource(ex)))
               if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any("pyplot" in i for i in imports), imports


# -- global importance from another working directory -------------------------

def test_global_importance_works_from_another_cwd(tmp_path):
    code = ("import sys; sys.path.insert(0, %r);"
            "from prediction import PodiumPredictor;"
            "p = PodiumPredictor(%r);"
            "e = p.explain({'grid_filled':1,'quali_pos':1});"
            "print(e['context']['global_importance_source'], len(e['shap']['global_importance']))"
            % (ROOT, os.path.join(ROOT, "model")))
    out = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.split()[-1] == "5"
    assert "unavailable" not in out.stdout


# -- import without neo4j -----------------------------------------------------

def test_import_prediction_without_neo4j_in_a_fresh_interpreter():
    code = ("import sys; sys.modules['neo4j'] = None; sys.modules['neo4j.exceptions'] = None;"
            "sys.path.insert(0, %r); import prediction, retrieval;"
            "from retrieval import run_query\n"
            "class R:\n"
            "    def run(self, c, p): raise RuntimeError('x')\n"
            "print(run_query('driver_performance', {'driver': 1}, R())['message'])" % ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    assert "not reachable" not in out.stdout     # a generic error is not "Neo4j is not reachable"


# -- Item 7 (third pass): pit-lane line and score saturation ------------------

def test_pit_lane_start_adds_the_extrapolation_line(predictor, record):
    pit = predictor.explain(dict(record, grid_filled=21, quali_pos=7, grid_is_zero=1))
    normal = predictor.explain(record)
    assert ex.PIT_LANE_NOTE in pit["prompt"] and "extrapolation" in pit["prompt"]
    assert pit["context"]["pit_lane_start"] == ex.PIT_LANE_NOTE
    assert "extrapolation" not in normal["prompt"] and "pit_lane_start" not in normal["context"]


def test_pit_lane_note_does_not_claim_the_model_never_saw_pit_lane_starts():
    assert "not trained" not in ex.PIT_LANE_NOTE and "very rare" in ex.PIT_LANE_NOTE


def test_scores_saturate_when_a_feature_stays_inside_the_same_tree_bins(predictor, record):
    """Two records that differ in championship points (219 vs 491) get the same leaf in every
    scored tree, so identical scores are expected and not a record bug."""
    a = predictor.predict(dict(record, drv_pts_prev=219.0, con_pts_prev=330.0))
    b = predictor.predict(dict(record, drv_pts_prev=491.0, con_pts_prev=731.0))
    assert a["podium_score"] == b["podium_score"]
