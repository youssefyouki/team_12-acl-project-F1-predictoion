# Member 2 — Handoff Document

## 1. Overview

Member 2 owns the **prediction** and **retrieval** layers of the F1 Graph-RAG assistant (Milestone 3).

```
prediction/
  __init__.py    # PodiumPredictor, validate_record, FEATURE_RANGES, FEATURE_HELP
  model.py       # ModelLoader, _build_row(), feature_array(), predict(), get_explainer()
  explain.py     # shap_explanation(), build_explanation_context(), build_explanation_prompt()

retrieval/
  __init__.py    # run_query() public API, driver_at_circuit_before(), constructor_reliability_before()
  runner.py      # GraphRunner (Neo4j driver wrapper, execute_read())
  templates.py   # all Cypher queries and routing functions

run_error_analysis.py    # pipeline QA evaluation
run_explanation_cases.py # 5 driver-race explanation outputs
qa_test_set.csv          # 53 labelled test questions
```

---

## 2. Model Details

| Item | Value |
|------|-------|
| File | `model/xgb_model.json` |
| Algorithm | XGBoost binary:logistic |
| Features | 18 (see FEATURE_RANGES in `prediction/__init__.py`) |
| scale_pos_weight | 6.39 (podium≈13.5% of starts; weight = (1−0.135)/0.135) |
| Decision threshold | 0.7241 |
| Global SHAP background | `model/shap_background.npy` (200 rows) |
| Target encoding prior | 0.1353 (mean podium rate) |
| TE smoothing M | 20 |

**Score interpretation**: The model outputs an uncalibrated score in [0, 1]. It is NOT a calibrated probability. The high threshold (0.7241) reflects class-weighted training (`scale_pos_weight=6.39`), not rarity of podiums alone. The mean score over the background sample is ~0.34, not 0.135. Always call the output a **model score**, never "probability".

---

## 3. How Pre-Race Features Are Computed

Features come entirely from **historical data** available before the race starts. No race-day information (lap times, weather, strategy) is used.

| Feature | Source |
|---------|--------|
| `grid_filled` | Starting grid position from the official entry list (0 = pit-lane start) |
| `quali_pos` | Qualifying position (1 = pole); 0 or missing if no qualifying data |
| `quali_grid_gap` | `grid_filled − quali_pos` (positive = moved BACK due to penalty) |
| `has_quali` | 1 if qualifying data exists for this driver/race |
| `grid_is_zero` | Auto-inferred: 1 when grid_filled=0, else 0 |
| `driver_podium_rate_5_filled` | Fraction of driver's last 5 finishes that were P1–P3 |
| `driver_points_avg_5_filled` | Driver's average points per race over last 5 starts |
| `is_first_race_driver` | 1 if this is the driver's debut race |
| `constructor_podium_rate_5_filled` | As above, for the constructor |
| `constructor_points_avg_5_filled` | As above, for the constructor |
| `is_first_race_constructor` | 1 if this is the constructor's debut race |
| `drv_pts_prev` | Driver's total championship points after the previous round |
| `drv_standing_prev` | Driver's championship position after the previous round (0 at round 1) |
| `con_pts_prev` | Constructor's total championship points after the previous round |
| `con_standing_prev` | Constructor's championship position after the previous round (0 at round 1) |
| `driver_te` | Target-encoded podium rate for this driver (from training data ≤2019) |
| `constructor_te` | Target-encoded podium rate for this constructor |
| `circuit_te` | Target-encoded podium rate for this circuit |

Missing numeric values are imputed with the column median from the training background. The single function `_build_row()` in `prediction/model.py` performs all imputation for both `predict()` and `feature_array()`, ensuring SHAP and prediction scores are always consistent.

---

## 4. Database Schema

The Neo4j schema is **unchanged** from the base project. Member 2 reads from existing nodes and relationships only:

```
(Driver)        -[:BY_DRIVER]->     used in Result, Qualifying, PitStop
(Constructor)   <-[:FOR_CONSTRUCTOR]- Result, Qualifying
(Race)          -[:AT_CIRCUIT]->    Circuit
(Result)        -[:FOR_RACE]->      Race
(Qualifying)    -[:FOR_RACE]->      Race
(PitStop)       -[:FOR_RACE]->      Race
(PitStop)       -[:BY_DRIVER]->     Driver
```

No labels, properties, or relationships were added or removed.

---

## 5. Retrieval Layer — `run_query()` Return Dict

```python
{
    "rows":         list[dict],  # retrieved rows; [] when empty
    "empty":        bool,        # True when no rows OR error occurred
    "error":        bool,        # True ONLY on Cypher/connection failure
    "message":      str,         # human-readable note
    "cypher":       str,         # the Cypher that ran (empty on template error)
    "params":       dict,
    "is_graphical": bool,
    "description":  str,
}
```

**Rule**: the LLM must NOT be called when `empty=True`, regardless of `error`.  
`error=True` can be shown as a database error message; genuine empty should show "no data found".

---

## 6. Entity Key Names

| Key | Type | Meaning |
|-----|------|---------|
| `driver` | int | driverId |
| `driver_b` | int | second driver (head-to-head) |
| `constructor` | int | constructorId |
| `circuit` | int | circuitId |
| `race` | int | raceId |
| `gp_name` | str | Grand Prix name (e.g. "British Grand Prix") |
| `year` | int | single season |
| `year_from` | int | start of season range |
| `year_to` | int | end of season range |
| `variant` | str | sub-template selector (see below) |

### variant values

| Intent | variant | Query used |
|--------|---------|------------|
| `race_circuit_facts` | `"location"` | circuit location query |
| `race_circuit_facts` | `"most_wins"` | all-time wins at circuit |
| `driver_profile` | `"teams"` | driver's career team list |
| `season_history` | `"driver_count"` | number of drivers that season |
| `season_history` | `"constructor_wins"` | constructor win breakdown |
| `qualifying_grid` | `"poles"` | pole positions (requires driver + year) |
| `qualifying_grid` | `"q3"` | Q3 appearances (default for driver + year) |

---

## 7. Refused / Out-of-Scope Questions

The following question types always return `intent="out_of_scope"` and do NOT trigger a Cypher query:

- Current or future race schedules, results, or standings
- Real-time weather, track conditions, or live telemetry
- Driver or team news, contracts, or transfers
- Non-F1 sports, general knowledge, or entertainment requests
- Safety Car / VSC deployment for specific races (data not in graph)

The pipeline routes `podium_prediction` intent directly to the prediction module (no Cypher call). `out_of_scope` returns a refusal message with no retrieval trace.

---

## 8. Known Limitations

1. **Target encodings from training data ≤ 2019.** Drivers who debuted after 2019 (e.g. Leclerc's first few seasons, Norris, Verstappen's debut year) have `driver_te` set to the global prior (~0.135). The model was not retrained on later seasons.
2. **Uncalibrated scores.** Due to `scale_pos_weight=6.39`, scores are compressed toward the upper range. A score of 0.80 does not mean "80% chance of podium". The mean score on background is ~0.34.
3. **Pit stop data before 2011.** The database has no pit stop timing for races before the 2011 season; those queries return empty.
4. **Qualifying data sparsity.** Detailed qualifying (Q1/Q2/Q3) data is sparse before the mid-1990s.
5. **Static graph.** The Neo4j database is a snapshot; it does not update after import.

---

## 9. SHAP Explanation Keys

`shap_explanation(loader, record)` returns:

| Key | Type | Description |
|-----|------|-------------|
| `shap_values` | list[float] | SHAP values in log-odds space |
| `feature_names` | list[str] | column names |
| `feature_values` | list[float] | imputed values used by predict() |
| `base_value` | float | model's average output (log-odds) |
| `top_positive` | list[dict] | top-3 features pushing score UP |
| `top_negative` | list[dict] | top-3 features pushing score DOWN |
| `global_importance` | list[dict] | top-5 mean-\|SHAP\| features (cached) |
| `waterfall_fig` | bytes | PNG bytes of waterfall plot |
| `bar_fig` | bytes | PNG bytes of bar chart |

Each entry in `top_positive` / `top_negative` has keys: `feature`, `label`, `value`, `shap`.

---

## 10. `PodiumPredictor.explain()` Parameters

```python
predictor.explain(
    record,                     # feature dict
    driver_id=1,                # for graph lookup
    constructor_id=131,
    circuit_id=9,
    race_date="2024-07-07",     # ISO date string; used to filter graph to before-race
    race_year=2024,             # used to compute year_from for constructor reliability
    driver_name="Hamilton",
    constructor_name="Mercedes",
    circuit_name="Silverstone",
    race_name="2024 British Grand Prix",
    actual_finish=1,            # optional; shown in prompt if past race
    runner=runner,              # GraphRunner instance; pass None to skip graph facts
    strict=False,               # True = reject missing fields (manual form mode)
)
```

Returns `{prediction, shap, context, prompt, waterfall_fig, bar_fig}`.

---

## 11. Runtime Dependencies

```
xgboost >= 1.7
shap >= 0.44
matplotlib >= 3.7
numpy >= 1.24
neo4j >= 5.0     # only needed if GraphRunner is used
```

Install: `pip install xgboost shap matplotlib numpy neo4j`

---

## 12. Testing

```bash
# A/B/C/D/E/F group tests
python -m pytest tests/ -v

# QA pipeline evaluation (requires Neo4j)
python run_error_analysis.py

# QA pipeline evaluation (no Neo4j)
python run_error_analysis.py --no-neo4j

# Explanation cases
python run_explanation_cases.py --no-neo4j
```

---

## 13. Defect Fix Summary (Milestone 3)

| ID | Description | Status |
|----|-------------|--------|
| A1 | SHAP/predict mismatch — `_build_row()` unified imputation | Fixed |
| A2 | te_stats lookup fails for numpy ints — `int()` coercion added | Fixed |
| A3 | grid_is_zero wrongly used truthiness test — explicit `g == 0.0` | Fixed |
| B1 | strict-mode validation missing — `validate_record(strict=True)` added | Fixed |
| B2 | Feature ranges too wide/narrow — corrected from shap_background.npy | Fixed |
| B3 | quali_grid_gap sign wrong in docstring — positive=moved back, corrected | Fixed |
| B4 | Int fields accepted non-integral floats/booleans/NaN — type checks added | Fixed |
| C1 | Global SHAP importance not cached — `_GLOBAL_IMPORTANCE` process cache added | Fixed |
| C2 | SHAP top features lacked `label` key — added `"label"` to each entry | Fixed |
| C3 | Unused fig/ax before waterfall — removed; `plt.gcf()` used | Fixed |
| C4 | `plt.close("all")` closed other figures — changed to `plt.close(fig)` | Fixed |
| C5 | explain() didn't pass empty drv_rows — always sets `driver_at_circuit` | Fixed |
| D1 | `_Q_SEASON_TEAM_CHANGES` used `(r:Race)-[:FOR_CONSTRUCTOR]` (invalid) — fixed to `(res:Result)` | Fixed |
| D2 | Several queries lacked LIMIT — added LIMIT 20/30/50 | Fixed |
| D3 | Qualifying grid ordered by qualifying_position not places_gained — fixed | Fixed |
| D5 | No gp_name+year fallback for pitstops/qualifying — `_Q_PIT_FASTEST_GP_NAME`, `_Q_QUALI_GRID_GP_NAME` added | Fixed |
| D6 | Podium/H2H queries lacked node IDs — IDs present in existing queries | Verified |
| D7 | constructor_reliability missing scope_note — added AS scope_note | Fixed |
| D8 | variant sub-templates unreachable — routing added for location/most_wins/teams/driver_count/constructor_wins | Fixed |
| E1 | variant key not documented — documented in `retrieval/__init__.py` docstring | Fixed |
| E2 | `error` flag absent — `error=True` only for failures, `empty=True` for all no-data | Fixed |
| F1 | Runner used `session.run()` — changed to `session.execute_read()` | Fixed |
| F2 | `from neo4j.exceptions import ServiceUnavailable` at module level — moved inside `run_query()` | Fixed |
| G1 | QA test set missing variant cases — 8 new test cases added (IDs 46–53) | Fixed |
| G2 | Error analysis used old "Query error" string match — updated to use `error` flag | Fixed |
| G3 | No explanation cases script — `run_explanation_cases.py` created (5 cases) | Fixed |
| H1 | Handoff said "threshold high because podiums rare" — corrected to scale_pos_weight | Fixed |
| H2 | README/handoff lacked pre-race feature computation, schema note, refused questions, TE limitation | Fixed |
