# Member 2 — Handoff Document

## 1. Overview

Member 2 owns the **prediction** and **retrieval** layers of the F1 Graph-RAG assistant (Milestone 3).

```
prediction/
  __init__.py    # PodiumPredictor, validate_record, ValidationError, FEATURE_RANGES, FEATURE_HELP
  model.py       # ModelLoader, strict_id, _build_row(), feature_array(), predict(), get_explainer()
  explain.py     # shap_explanation(), build_explanation_context(), build_explanation_prompt()

retrieval/
  __init__.py    # run_query() public API, driver_at_circuit_before(), constructor_reliability_before()
  runner.py      # GraphRunner (Neo4j driver wrapper; verifies the connection in __init__)
  templates.py   # all Cypher queries and routing functions

build_case_features.py   # rebuilds M1's pre-race feature table from the raw CSVs in data/
make_feature_ranges.py   # generates model/feature_ranges.json (FEATURE_RANGES source)
run_error_analysis.py    # pipeline QA evaluation (intent / entity / query / empty / fact)
run_explanation_cases.py # explanation outputs for real 2022-2024 driver-races
qa_test_set.csv          # 53 labelled test questions (45 with a gold expected_fact)
heldout_questions.csv / heldout2_questions.csv   # two one-shot held-out sets (see section 7b)
retrieval/gating.py      # should_call_llm(): the LLM gate for Members 3 and 4 (section 14)
nlu/out_of_scope_guard.py # keyword guard that refuses questions the graph cannot answer
scripts/download_data.py # refreshes data/ from Kaggle (the repo already contains the CSVs)
tests/                   # pytest suite (see section 12)
```

---

## 2. Model Details

| Item | Value |
|------|-------|
| File | `model/xgb_model.json` |
| Algorithm | XGBoost binary:logistic |
| Features | 18 (15 pre-race features + 3 target encodings) |
| scale_pos_weight | 6.39 (podium≈13.5% of starts) |
| Decision threshold | 0.7241 |
| Global SHAP background | `model/shap_background.npy` (200 pre-2020 rows) |
| Target encoding prior | 0.1353 (mean podium rate, training data ≤2019) |
| TE smoothing M | 20 |

**Score interpretation**: the model outputs an uncalibrated score in [0, 1]. It is NOT a calibrated probability. The high threshold reflects class-weighted training (`scale_pos_weight=6.39`). The mean score over the background sample is ~0.34, not 0.135. Always call the output a **model score**. The explanation prompt prints it on a 0–1 scale (e.g. `0.724`), not as a percentage.

---

## 3. How Pre-Race Features Are Computed

Features use only data available before the race. They are rebuilt from the raw CSVs by `build_case_features.py`, which mirrors the M1 notebook; its target-encoding counts/sums and training medians were checked to be **equal** to `model/inference_params.pkl`.

| Feature | Source |
|---------|--------|
| `grid_filled` | The `grid` column of the race result. M1 convention: a pit-lane start (original grid 0) gets `last_slot + 1`, **never 0**; `grid_is_zero = 1` marks it. |
| `quali_pos` | Qualifying position (1 = pole). Never 0. When there is no qualifying row it is filled with `grid_filled`. |
| `quali_grid_gap` | `grid_filled − quali_pos` (positive = moved BACK, e.g. +15 for Sainz, Monza 2022) |
| `has_quali` | 1 if a qualifying row exists for this driver/race |
| `grid_is_zero` | 1 for a pit-lane start. Defaults to 0 when omitted (it cannot be inferred from the grid). |
| `driver_podium_rate_5_filled` | Share of the driver's previous 5 races that were P1–P3 (shifted: current race excluded; debut → 0) |
| `driver_points_avg_5_filled` | Driver's average points over the previous 5 races |
| `is_first_race_driver` | 1 on the driver's debut race |
| `constructor_podium_rate_5_filled`, `constructor_points_avg_5_filled`, `is_first_race_constructor` | Same, computed per (team, race) before shifting |
| `drv_pts_prev`, `drv_standing_prev` | Driver championship points / position after the **previous round** (0 at round 1) |
| `con_pts_prev`, `con_standing_prev` | Same for the constructor |
| `driver_te`, `constructor_te`, `circuit_te` | Smoothed podium rate of the ID in the **training years ≤2019** (`te_stats`); unknown ID → prior |

Missing values are imputed with the **training median** (`train_median` in `inference_params.pkl`). `_build_row()` in `prediction/model.py` does all imputation for both `predict()` and `feature_array()`, so SHAP and the score see the same row (`test_shap_base_plus_sum_reproduces_the_predict_score`).

### Entity IDs and target encodings

The three encodings are looked up from `driverId`, `constructorId`, `circuitId` **in the record**. `PodiumPredictor.explain()` copies its `driver_id` / `constructor_id` / `circuit_id` arguments into a copy of the record (an ID already in the record wins). IDs must be positive whole numbers: `3.7`, `0`, `-5`, `True` raise `ValidationError`; inside the model `strict_id()` never truncates and a bad ID is reported in `filled_in`. In 2022–2024, 11 of 28 drivers (296 of 1,352 starts) are not in `te_stats` (e.g. Piastri, Tsunoda, Zhou) and fall back to the prior; Leclerc, Norris, Russell and Max Verstappen are covered.

### Validation (`validate_record`, both modes)

Type, NaN/inf, bool, non-integral and range checks run in **both** strict and lenient mode; `strict` only adds "required field missing" errors. A supplied `quali_grid_gap` must equal `grid_filled − quali_pos`, and `has_quali` must agree with `quali_pos` (otherwise the model would silently overwrite them). Errors come as `ValidationError.errors`, one string per field. `FEATURE_RANGES` is generated from the full 1950–2024 modeling table (24,577 rows) by `make_feature_ranges.py` (observed min/max + 10% headroom, in `model/feature_ranges.json`).

---

## 4. Database Schema

Unchanged from the base project; Member 2 only reads it.

```
(Result)    -[:FOR_RACE]->        (Race)
(Result)    -[:BY_DRIVER]->       (Driver)
(Result)    -[:FOR_CONSTRUCTOR]-> (Constructor)
(Result)    -[:HAS_STATUS]->      (Status)
(Race)      -[:AT_CIRCUIT]->      (Circuit)
(Race)      -[:IN_SEASON]->       (Season)
(Qualifying)-[:FOR_RACE]->        (Race)
(Qualifying)-[:BY_DRIVER]->       (Driver)
(Qualifying)-[:FOR_CONSTRUCTOR]-> (Constructor)
(PitStop)   -[:FOR_RACE]->        (Race)
(PitStop)   -[:BY_DRIVER]->       (Driver)
```

`Race.date` is a native Neo4j `DATE` (checked with `valueType(r.date)` → `DATE NOT NULL`), so `r.date < date($beforeDate)` is correct. `Result` has `resultId`.

---

## 5. Retrieval Layer — `run_query()` Return Dict

```python
{
    "rows": list[dict], "empty": bool, "error": bool, "message": str,
    "cypher": str, "params": dict, "is_graphical": bool,
    "description": str,          # may contain raw IDs
    "description_names": str,     # same label with names taken from the returned rows
    "note": str,                  # caveat to show next to the numbers ("" when none); says which points fields include sprints
}
```

`empty=True` for both errors and genuine no-data; the LLM must NOT be called when `empty=True`. `error=True` messages: wrong credentials → "…USERNAME or PASSWORD in config.txt is wrong"; unreachable → "Neo4j is not reachable…"; anything else → a generic query error (never mislabelled "not reachable"). `GraphRunner()` calls `verify_connectivity()` in its constructor, so it raises immediately when the database is down (scripts then use their no-Neo4j fallback).

### Graphical templates

`is_graphical=True` rows carry node IDs so the app can draw them:

| column | node | joined to the Result by |
|--------|------|-------------------------|
| `result_id` | Result | (the row) |
| `driver_id` | Driver | `(Result)-[:BY_DRIVER]->(Driver)` |
| `constructor_id` | Constructor | `(Result)-[:FOR_CONSTRUCTOR]->(Constructor)` |
| `race_id` | Race | `(Result)-[:FOR_RACE]->(Race)` |
| `circuit_id` | Circuit | `(Race)-[:AT_CIRCUIT]->(Circuit)` |

Podium routes (race id / GP name + year / circuit + year) return all five. The circuit race list returns `race_id`, `circuit_id`, and for the winner `driver_id` + `result_id` (null if no winner). Everything else is an aggregate with `is_graphical=False`.

---

## 6. Entity Key Names

| Key | Type | Meaning |
|-----|------|---------|
| `driver` / `driver_b` | int | driverId (`driver_b` = second driver, head-to-head) |
| `constructor` | int | constructorId |
| `circuit` / `race` | int | circuitId / raceId |
| `gp_name` | str | Grand Prix name |
| `year`, `year_from`, `year_to` | int | season or range |
| `variant` | str | sub-template selector (below) |

### variant values

The NLU (`nlu/understand.py: detect_variant`) sets `variant` from general wording.

| Intent | variant | Query used |
|--------|---------|------------|
| `head_to_head` | *(default)* | **same race, any team**: shared races, finished-ahead counts, wins, podiums, race points, and the constructors each driver used; optional year / year range / circuit |
| `head_to_head` | `"teammates"` | only races for the same constructor, grouped by team (the old behaviour) |
| `race_circuit_facts` | `"location"` | circuit location |
| `race_circuit_facts` | `"most_wins"` | all-time win leaders at a circuit |
| `race_circuit_facts` | `"race_count"` | how many races were held at a circuit (+ first/last year) |
| `qualifying_grid` | `"poles"` | pole count (driver, career or year) |
| `qualifying_grid` | `"quali_gap"` | average `grid slot − qualifying position` for a driver (optional circuit / year); positive = moved back |
| `qualifying_grid` | `"pole_sitter"` | who took pole at a circuit in a year |
| `qualifying_grid` | `"q3"` | Q3 appearances (default for driver + year) |
| `driver_profile` | `"teams"` | per-team career breakdown |
| `season_history` | `"driver_count"` | drivers and races in a season |
| `season_history` | `"constructor_wins"` | constructor win counts in a season |

Other routing notes: `pitstops_strategy` with constructor + year → average stops per race for that team; with only a year → the busiest races; `driver_performance` with driver + race → that race's result.

---

## 7. Refused / Out-of-Scope Questions

`intent="out_of_scope"` never triggers Cypher and never reaches the LLM. `podium_prediction` is routed to the prediction module.

### Out-of-scope guard (`nlu/out_of_scope_guard.py`)

Runs before any classifier (the result carries `source="guard"` and `out_of_scope_reason`). It is general vocabulary, not copies of test sentences:

| group | catches |
|-------|---------|
| `nonf1_task` | writing, translating, coding, chit-chat, general knowledge |
| `price_money` | prices, tickets, salaries, prize money, budgets |
| `weather` | weather, temperature, rain, wind, humidity |
| `staff_or_contract` | team principals, engineers, owners, contracts, transfers, news |
| `telemetry_or_laps` | lap times, sectors, tyres, safety cars, speeds, fuel |
| `speculation` | "will ...", "next year", "who will win", a year after the data ends (2024) |

Speculation is **not** applied when the message uses prediction vocabulary (predict, podium, chances, probability, odds, likely, top three): "Who will be on the podium?" and "Predict Norris at Miami" still go to `podium_prediction`. Tests: `tests/test_out_of_scope_guard.py`.

### Typos (`nlu/entities.py: _fuzzy_matches`)

Driver / team names are matched with `rapidfuzz` (in `requirements.txt`, no longer optional):

1. **One edit** (substitution, missing or extra letter, two swapped letters) from a name of about the same length that starts with the same letter, for tokens of 5+ letters: Alonzo -> Alonso, Vettle -> Vettel, Masas -> Massa, Hammilton -> Hamilton.
2. **Ratio rule** for longer words: similarity >= 88 (6 letters) / 85 (7+ letters), same length +-1.
3. **Safeguard**: when two different names are equally close, both are kept and the app asks ("Mussa" is one edit from Massa and Musso). A fuzzy match only counts for a name with at least 15 starts/entries, so ordinary words are not names ("career" ~ Duane Carter, "taken" ~ Token).

Tests: `tests/test_entities_typos.py`.

### Name ambiguity (`nlu/entities.py: _resolve`, `nlu/understand.py`)

- **Driver vs team with the same name** (Brabham, McLaren, Williams, Fittipaldi): the year in the question decides. A team that did not exist that season, or a driver who did not race, is excluded ("Brabham 1985" = team, "Brabham 1960" = Jack Brabham, "McLaren 1962" = Bruce McLaren). If both existed that season the app asks, with "(team)" / "(driver)" in the options. With no year the old rule applies (a team that is 5x bigger than the namesake driver wins).
- **Shared surnames** (Andretti, Schumacher, Rosberg, Hill, Verstappen) ask unless the year or a first name resolves them. A famous driver is only preferred when every same-named rival has fewer than 10 starts (Duncan Hamilton: 5, so "Hamilton" = Lewis; Michael Andretti: 16, so "Andretti" asks).
- **Two driver names** joined by and / or / vs / versus / against / with / than route to `head_to_head` (unless the classifier chose a more specific intent such as `driver_profile`).
- The kind of name decides between `driver_performance` and `constructor_performance`.
- Tests: `tests/test_entities_names.py`.

### Race-name aliases (`nlu/entities.py: _build_race_aliases`)

Generated from the data, not hand-fitted: for every country in `circuits.csv` the words people use (demonyms, city names, "USA" / "US" / "United States", "Great Britain") plus the race names of that country's circuits form a family. "Brazilian Grand Prix 2021" finds the 2021 Sao Paulo GP, "Mexican Grand Prix 2021" the Mexico City GP, "Imola 2020" the Emilia Romagna GP, "Spanish 2019" (without "Grand Prix", only next to a year) the Spanish GP. A race that never existed is not invented ("European Grand Prix 2020" -> asks for another year). Checked for all 1,125 races: the full name + year resolves for 1,125/1,125; the bare stem + year ("Spanish 2019") for 1,043 (92.7%); the failures are genuine collisions ("South" is a driver, "Pacific" a constructor, "United States" a circuit key). Tests: `tests/test_race_aliases.py`.

### Out-of-scope guard vocabulary

The guard's keyword groups were written **after seeing failures** (poem, stock price, team principal, temperature questions), so its accuracy on the 74-question set is optimistic; see section 8.

---

## 7b. Intent evaluation: how far to trust the numbers

| set | result (final NLU) | status |
|-----|--------------------|--------|
| `intent_test_set.csv` (74), deployed, with previous-intent context / no context | 68 / 66 correct (91.9% / 89.2%), 2 refused | **tuned**: examples, rules and the guard were written after seeing its failures |
| same set, hybrid alone (`evaluate_intents.py`, no guard) | 85.1% | tuned |
| `qa_test_set.csv` (53 rows, 45 gold facts) | 53/53 | **tuned**: used while fixing the classifier and retrieval |
| `heldout_questions.csv` (20) | 17/20 | was 13/20 before this round. No longer a clean held-out set: its failures motivated the typo, name-ambiguity and alias changes (general rules, not row-specific) |
| `heldout2_questions.csv` (25) | 24/25 | was 20/25. Same caveat |

The remaining held-out failures are mostly wrong expectations of mine: Sainz did not race in 2012 (empty is correct); only Michael Schumacher raced in 2012, so "Schumacher and Hamilton in 2012" is not ambiguous; only Emerson Fittipaldi raced in 1974 (the file marks that expectation as doubtful). The real miss is "Who won the drivers' title in 2008?" (the classifier refuses to guess).

- `tests/test_leakage.py` fails if any training example is more than 0.80 similar (difflib) to a question in any of the four test files. The examples were written or reworded after seeing failures; five of Member 1's originals were exact copies of QA questions and were reworded.
- Treat all four numbers as "does the system work on questions like these", not as an unbiased accuracy estimate.

---

## 8. Known Limitations

**Model and explanations**

1. **Score saturation.** The model scores with 75 trees (early stopping at iteration 74). Different inputs can land in the same leaf of every scored tree and get an identical score: Verstappen at Sao Paulo 2023 and at Austria 2024 both score 0.9417491555 although championship points (491 vs 219), constructor points, both points averages and `circuit_te` differ. The SHAP values of such inputs are close but not identical (the grid-position attribution is +0.8035 vs +0.7990), because attributions also depend on the coverage of branches the record does not reach. Do not read small score or SHAP differences between strong front-row cases as information. About 68 of the 2022-24 pole starters share only 45 distinct rounded scores.
2. **Pit-lane starts are an extrapolation.** Only 27 of 22,450 training starts (0.12%) are pit-lane starts (`grid_is_zero=1`, `grid_filled = last_slot + 1`); `grid_is_zero` has zero feature importance. The prompt says so for those cases.
3. **11 of 28 drivers are on the target-encoding prior in 2022-24.** Their `driver_te` is the global podium rate (0.1353) and `filled_in` says so: 296 of 1,352 starts (e.g. Piastri, Tsunoda, Zhou, Sargeant, Latifi). The same holds for 3 of 12 constructors and 4 of 25 circuits. The model was not retrained.
4. **Uncalibrated scores** (`scale_pos_weight=6.39`): a score is not a probability.

**NLU**

5. **Typos**: one edit only, 5+ letters, same first letter, and only for names with at least 15 starts. Not recognised: two or more edits ("Schumaker", "Hamilltoon", "Kamlton"), a wrong first letter in a name of 5-6 letters ("Kainz" for Sainz; longer names such as "Kamilton" still match), names of 4 letters or fewer ("Hill", "Bell"), obscure one-race drivers. When two names are equally close the app asks, which can be an extra question for a clear typo.
6. **Ambiguity**: a shared surname with a year inside both careers still asks; a famous driver is preferred only over namesakes with fewer than 10 starts; "X and Y" routing needs a connective word and two recognised names. Bare race stems with a year ("Spanish 2019") fail where the word is also another entity ("South", "Pacific", "United States").
7. **Out-of-scope guard**: keyword groups written after the failures they fix (see 7b). New phrasings of non-F1 requests ("fly to Melbourne") rely on the embedding. A question that mentions a guard word in an F1 sense is refused (e.g. "tyre" in a pit-stop question).
8. **Intent routing**: embeddings run first; a rule match with score >= 6 and a lead of >= 3 overrides them (`rule_classifier.strong_intent`). Other near-identical phrasings can still be misrouted.

**Data and retrieval**

9. **Sprint points come from the CSV, not the graph.** The graph's points fields exclude sprint races (2021+). `retrieval/sprint.py` adds `sprint_points` and `<field>_incl_sprint` from `data/sprint_results.csv` (override the folder with `$F1_DATA_DIR`); race + sprint equals the official totals (Verstappen 395.5 / 454 / 575 for 2021-23). Not covered: points per circuit / per race. If the CSV is missing nothing is added and `note` keeps the caveat. Show the `_incl_sprint` fields.
10. **Pit stops**: no timing before 2011; `avg_duration_sec` per driver/season includes red-flag stops.
11. **Qualifying** data is sparse before the mid-1990s.
12. **"Classified" in the reliability queries** means status "Finished" or "+N Laps": a late engine failure counts as a failure (Williams 2014-21: 319 entries, 266 finished, 83.4%).
13. **Static graph**: Neo4j is a snapshot.

---

## 9. SHAP Explanation Keys

`shap_explanation(loader, record)` returns: `shap_values`, `feature_names`, `feature_values`, `base_value` (log-odds), `top_positive` / `top_negative` (top 3, each `{feature, label, value, shap}`), `global_importance` (top 5), **`global_importance_source`**, `waterfall_fig`, `bar_fig` (PNG bytes).

`global_importance_source` is `"background-sample (200 rows)"`, `"global_importance.json"` or `"unavailable"`. The cache `model/global_importance.json` stores the SHA-256 prefix of `xgb_model.json`; a file written for another model is ignored and recomputed. Both figures are built with `matplotlib.figure.Figure` (no pyplot state; thread-safe) and use plain-English feature labels.

The prompt adds "The model's prediction did not match the actual result" plus a task rule (say so plainly, invent no reasons) when `actual_finish` contradicts the prediction.

---

## 10. `PodiumPredictor.explain()` Parameters

```python
predictor.explain(
    record, driver_id=1, constructor_id=131, circuit_id=9,   # also used for target encoding
    race_date="2024-07-07", race_year=2024,
    driver_name="Hamilton", constructor_name="Mercedes",
    circuit_name="Silverstone", race_name="2024 British Grand Prix",
    actual_finish=1,           # optional
    runner=runner,             # GraphRunner or None (None -> "graph facts not available")
    strict=False,
)
```

Returns `{prediction, shap, context, prompt, waterfall_fig, bar_fig}`.

---

## 11. Runtime Dependencies and a fresh clone

`requirements.txt`: `xgboost shap matplotlib numpy pandas joblib scikit-learn neo4j streamlit rapidfuzz sentence-transformers` (+ `pytest`, `kagglehub`).

The repository contains what the code needs:

- `model/` - `xgb_model.json`, `inference_params.pkl`, `shap_background.npy`, `global_importance.json` (cache; recomputed if stale), `feature_ranges.json`.
- `data/` - the Kaggle CSVs the code reads (circuits, constructors, constructor_standings, drivers, driver_standings, qualifying, races, results, sprint_results, status, seasons, pit_stops, constructor_results). `lap_times.csv` (17 MB, unused) is git-ignored. `python scripts/download_data.py` refreshes them.
- **Not in git:** `config.txt` (Neo4j `URI=`, `USERNAME=`, `PASSWORD=`) and any API keys. Create `config.txt` in the project root.

```bash
git clone <repo> && cd <repo> && git checkout Milestone3
python -m venv venv && venv/Scripts/activate      # (venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
# create config.txt, start Neo4j with the F1 graph, then:
python -m pytest tests/ -v -rs                    # or: -m "not neo4j" without a database
```

---

## 12. Testing

```bash
python -m pytest tests/ -v                      # everything (live tests skip if Neo4j is down)
python -m pytest tests/ -m "not neo4j" -v       # offline: no database needed
python -m pytest tests/ -m neo4j -v             # only the live-database tests
```

Data for the scripts: `python -c "import kagglehub; print(kagglehub.dataset_download('rohanrao/formula-1-world-championship-1950-2020'))"` and copy the CSVs into `data/`.

```bash
python run_error_analysis.py                    # NLU + queries + gold facts (needs Neo4j)
python run_error_analysis.py --no-neo4j         # query-stage rows are "not evaluated"
python run_explanation_cases.py                 # 8 real 2022-2024 cases, cross-checked in Neo4j
python make_feature_ranges.py                   # regenerate model/feature_ranges.json
```

---

## 13. Evidence (every row names a test that exists)

| Area | Evidence |
|------|----------|
| SHAP = predict | `tests/test_prediction_model.py::test_shap_base_plus_sum_reproduces_the_predict_score`, `::test_shap_row_equals_the_row_predict_scores` |
| Validation, both modes | `tests/test_prediction_validation.py::test_s2_*`, `test_s3_*`, `test_s4_*`, `test_s5_*`, `test_s6_*`; `tests/test_prediction_model.py::test_i8_*` |
| Widened ranges | `tests/test_prediction_validation.py::test_s8_*`; `test_i8_feature_ranges_equal_the_generated_json_and_cover_observed` |
| Entity IDs → target encoding | `tests/test_prediction_model.py::test_driver_id_changes_driver_te`, `test_explain_copies_ids_into_the_record`, `test_unknown_id_gives_prior_and_says_so`, `test_bad_ids_are_refused`, `test_strict_id_does_not_truncate` |
| Import without neo4j | `tests/test_prediction_validation.py::test_s7_*`; `tests/test_prediction_model.py::test_import_prediction_without_neo4j_in_a_fresh_interpreter` |
| Global importance, other cwd / stale cache | `tests/test_prediction_model.py::test_global_importance_works_from_another_cwd`, `test_i7_global_importance_source_and_stale_json` |
| Prompt / thread-safe plots | `tests/test_prediction_model.py::test_i7_*` (incl. `test_i7_four_threads_produce_four_png_pairs`) |
| Error analysis checks | `tests/test_error_analysis.py` (clarification pass/fail, `follow_up_of`, crash denominators, `accepted_intents`, facts, `--no-neo4j`) |
| Connection / auth / unreachable | `tests/test_runner_connection.py` |
| Live retrieval, H2H, leakage filter, graph IDs | `tests/test_retrieval_live.py` (needs Neo4j) |
| Out-of-scope guard | `tests/test_out_of_scope_guard.py` |
| Typos / ambiguity safeguard | `tests/test_entities_typos.py` (+ `tests/test_entities.py::test_typo`, no longer skipped) |
| Leakage (examples vs test questions) | `tests/test_leakage.py` |
| Prompt wording (reliability scope, pit-lane line) | `tests/test_prompt_wording.py`, `tests/test_prediction_model.py::test_pit_lane_start_adds_the_extrapolation_line` |
| Name ambiguity (driver vs team by year, shared surnames, two-driver routing) | `tests/test_entities_names.py` |
| Race-name aliases (12 aliases + generated check over all 1,125 races) | `tests/test_race_aliases.py` |
| End to end NLU -> run_query -> gate (out of scope, empty, normal, ambiguous) | `tests/test_e2e_gate.py` |
| LLM gate | `tests/test_gating.py` |
| Sprint points | `tests/test_sprint_points.py` (CSV-based unit tests + live check against official totals) |
| Every template function | `tests/test_templates_live.py` (needs Neo4j) |

---

## 14. LLM gate (for Members 3 and 4)

`retrieval/gating.py`: `should_call_llm(nlu_result, query_result) -> (bool, reason)`. Call the LLM only when it returns `True`.

```python
nlu = understander.understand(question, cache)
result = run_query(nlu["intent"], nlu["entities"], runner) if nlu["status"] == "ok" and not nlu["out_of_scope"] else None
call, reason = should_call_llm(nlu, result)
```

| returns False when | `reason` |
|--------------------|----------|
| `nlu["status"] != "ok"` (missing / ambiguous / rephrase) | `nlu status is <status>` - show `nlu["clarification"]` |
| `nlu["out_of_scope"]` or intent `out_of_scope` | `out of scope` - show a refusal |
| `result["error"]` | `query error` - show `result["message"]` |
| `result["empty"]` | `query returned no rows` - show `result["message"]` |
| no query result for a query intent | `no query result` |

`podium_prediction` passes without rows: the prediction prompt is built by `PodiumPredictor.explain()`. Tests: `tests/test_gating.py`.

## 15. Prompt notes

- Reliability scope text (template `scope_note` and the prompt): counts races where the car "Finished" or was classified "+N Laps"; retirements of any cause count against it; DNS/DNQ/withdrawn are excluded.
- A pit-lane start (`grid_is_zero=1`) adds the line "Pit-lane starts are very rare in the training data (about 0.1% of starts), so this prediction is an extrapolation." (27 of 22,450 training starts; the model has seen some, so "not trained on" would be wrong).
- Scores can be identical for different records: the model scores with 75 trees (early stopping), and e.g. Verstappen at São Paulo 2023 and at Austria 2024 reach the same leaf in every scored tree (score 0.9417491555 for both), although championship points differ. This is tree saturation, not a record bug.
