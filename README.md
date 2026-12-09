# Formula 1 Graph-RAG Assistant (CSEN903, Milestone 3)

A chat assistant that answers Formula 1 questions from the Neo4j knowledge graph built in Milestone 2, plus a podium-prediction view that scores one driver in one race and explains the score in plain language. The knowledge graph and the podium model supply the facts; the language model only turns those facts into sentences.

Questions go through intent classification and entity extraction, a parameterised Cypher template, and a language model that may only restate the retrieved rows. Two models answer side by side for the same question and the same rows.

## How it works

```
question -> NLU (guard, intent, entities, session cache) -> Cypher template -> Neo4j
         -> LLM gate -> grounded prompt (rows only) -> two LLMs side by side
         -> answer + retrieval trace + log line

"Predict ..." -> prediction view -> saved XGBoost model + live SHAP
              -> graph facts (races strictly before the race date) -> LLM explanation
```

Questions and predictions share one knowledge graph.

| Folder / file | Role |
|---|---|
| `nlu/` | out-of-scope guard, intent classification (embedding classifier plus rule-based classifier), entity extraction (fuzzy names, aliases), clarification questions |
| `retrieval/` | parameterised Cypher templates (`templates.py`), `run_query()`, Neo4j runner, the LLM gate (`gating.py`), sprint points from CSV (`sprint.py`) |
| `prediction/` | `PodiumPredictor`, input validation (`validate_record`, `FEATURE_RANGES`, `FEATURE_HELP`), SHAP explanation and explanation prompt |
| `llm/` | grounded-answer prompt (zero-shot and few-shot) and the Groq client (`MODELS` lists the compared models) |
| `model/` | saved Milestone 1 model, preprocessing parameters, SHAP background, feature ranges |
| `data/` | the CSVs the code reads (the repo already contains them) |
| `pipeline.py` | connects the stages, keeps the session cache and pending clarification, writes the log |
| `app.py` | Streamlit interface (chat view and prediction view) |
| `logs/turns.jsonl` | one JSON line per model answer (git-ignored) |
| `tests/` | pytest suite |

User text is never concatenated into Cypher; only `$parameters` are used. The language model never writes Cypher.

## Run the application

1. Python 3.10 or newer, and a Neo4j database loaded with the Milestone 2 graph. If the graph is empty, build it from the CSVs in `data/` with `python Create_kg.py` (it reads the Neo4j login from `config.txt`, see step 3, so create that file first).
2. Install the dependencies (a virtual environment is recommended):
   ```
   python -m venv venv
   venv\Scripts\activate            (Linux/macOS: source venv/bin/activate)
   python -m pip install -r requirements.txt
   ```
3. Create `config.txt` in the project root (next to `app.py`). It is git-ignored and must never be committed:
   ```
   URI=neo4j+s://<your-instance>.databases.neo4j.io
   USERNAME=<your username>
   PASSWORD=<your password>
   DATABASE=<your database name>
   ```
   `DATABASE` is optional (on Aura it is usually the same as the username). If Python reports `CERTIFICATE_VERIFY_FAILED` (an antivirus, VPN or campus network that inspects HTTPS), use `neo4j+ssc://` instead of `neo4j+s://` in the URI.
4. Set the Groq key in the same terminal. It is read from the environment and is never stored in the repository:
   - PowerShell: `$env:GROQ_API_KEY = Read-Host "Groq key"`
   - Bash: `export GROQ_API_KEY=...`
5. Start the app from that same terminal:
   ```
   python -m streamlit run app.py
   ```
It opens at http://localhost:8501. The first load takes a while because the embedding model is loaded.

Before use, make sure the Neo4j instance is running. Aura free instances pause when idle; press Resume in the Aura console.

If a model call fails (or the key is missing), both columns show "API connection error" and still print the retrieved facts. If Neo4j is unreachable, the chat says so and does not crash.
## Using the chat

- Pick two models in the Model A and Model B boxes. Each answer is labelled with its model id and shows latency and token counts.
- The **Entity cache** shows what the session remembers. A follow-up keeps the earlier intent and replaces only the slot the new message names: "And in 2020?" keeps the driver or team and replaces the season; "What about Norris?" keeps the season and replaces the driver; "2021?" reuses the cached driver. A message that names a driver replaces the remembered team, and the other way round. An out-of-scope message does not clear the cache.
- If a name is ambiguous ("Schumacher") or an entity is missing, the assistant asks a clarification question in the same thread. Reply with the name or the number.
- Every in-domain answer has a **Retrieval trace**: detected intent, extracted entities, Cypher, parameters and raw rows. When the rows are graphical (podium of a race, races at a circuit), the trace also shows a subgraph drawing, a node table, an edge table and the relationship statements, for example `(Result)-[:BY_DRIVER]->(Driver)`. Aggregates (a maximum, an average, a count) are shown as values.
- Out-of-domain questions get a refusal with no retrieval trace.
- "Predict Norris at the 2024 Miami Grand Prix" switches to the prediction view with the fields pre-filled.

### Logging

Every answered turn is appended to `logs/turns.jsonl` with: message, intent, entities, template, Cypher, parameters, retrieved results, prompt, answer, model, latency, input tokens and output tokens (plus status, follow-up flag, kind, error and timestamp).

## Podium prediction

The prediction view scores one driver in one race with the saved Milestone 1 XGBoost model (the model is loaded from `model/`, never retrained) and explains the score with a live SHAP explanation.

- **Inputs**: driver, constructor, circuit, season and race date, plus the pre-race features below. Press **Load the real pre-race values for this race** to fill them from the data, or edit them by hand. Features that were not supplied are filled with defaults and shown in gray with "(default)"; a warning appears if you predict while defaults are still in place.
- **Validation**: every value is checked for type and against its allowed range (generated from the 1950-2024 modeling table, observed minimum and maximum plus 10% headroom, in `model/feature_ranges.json`). Examples: the starting grid must be 1 to 38, and `quali_grid_gap` must equal grid minus qualifying position. A missing, empty or out-of-range value is refused with a message naming the field, and no score is returned. Each field has a label and help text.
- **Output**: the model score, the predicted class against the stored threshold (0.7241), the actual finish when the race is in the data, a SHAP plot beside the language-model explanation, and the lists of features that pushed the score up and down.
- The explanation says which features pushed the score up or down and roughly by how much, does not present a contribution as a cause, and is restricted to facts in its context. It also states plainly when the prediction missed the actual result.
- The score is an **uncalibrated model output, not a probability**. The high threshold comes from class-weighted training (`scale_pos_weight` 6.39).

### How the pre-race features are computed

All features use only information available before the race, and they follow the same leakage rules as Milestone 1. They are rebuilt from the raw CSVs by `build_case_features.py`, and the target-encoding counts and training medians were checked to be equal to the saved `inference_params.pkl`. The model uses 18 features: 15 pre-race features plus 3 target encodings.

| Feature | How it is computed |
|---|---|
| `grid_filled` | Starting grid slot. A pit-lane start gets `last slot + 1`, never 0; `grid_is_zero = 1` marks it |
| `quali_pos` | Qualifying position (1 = pole); filled with `grid_filled` when there is no qualifying row |
| `quali_grid_gap` | `grid_filled - quali_pos` (positive means the driver moved back) |
| `has_quali`, `grid_is_zero` | Flags: a qualifying row exists; pit-lane start |
| `driver_podium_rate_5_filled`, `driver_points_avg_5_filled` | Share of podiums and average points over the driver's previous 5 races (current race excluded; a debut gives 0) |
| `constructor_podium_rate_5_filled`, `constructor_points_avg_5_filled` | The same, per constructor |
| `is_first_race_driver`, `is_first_race_constructor` | 1 on the debut race |
| `drv_pts_prev`, `drv_standing_prev`, `con_pts_prev`, `con_standing_prev` | Championship points and position after the previous round (0 at round 1) |
| `driver_te`, `constructor_te`, `circuit_te` | Smoothed podium rate of the driver, constructor and circuit in the training seasons up to 2019; an unknown ID falls back to the prior (0.1353) |

Missing values are imputed with the training median. The graph facts used in the explanation (for example a driver's record at the circuit or a constructor's reliability) are queried with a strict "race date earlier than the scored race" filter.

## Graph schema

**The graph schema is unchanged from Milestone 2.** No label or relationship was renamed, removed or added; features that are not in the graph (such as standings) are computed from the CSVs instead.

```
(Result)-[:FOR_RACE]->(Race)            (Result)-[:BY_DRIVER]->(Driver)
(Result)-[:FOR_CONSTRUCTOR]->(Constructor)   (Result)-[:HAS_STATUS]->(Status)
(Race)-[:AT_CIRCUIT]->(Circuit)         (Race)-[:IN_SEASON]->(Season)
(Qualifying)-[:FOR_RACE]->(Race)        (Qualifying)-[:BY_DRIVER]->(Driver)
(Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)
(PitStop)-[:FOR_RACE]->(Race)           (PitStop)-[:BY_DRIVER]->(Driver)
```

Sprint-race points are not in the graph. They are added from `data/sprint_results.csv` after the query (fields ending in `_incl_sprint`); the other points fields are race-result points only. When a driver has no sprint points the note is not shown.

## Supported question types

Driver performance, driver profile, constructor performance, head-to-head, race and circuit facts, qualifying and grid, pit stops and strategy, season and history, out of scope, and podium prediction. Each template is deterministic, returns named columns, and ends with `LIMIT` or an aggregation.

## Which questions are refused

An out-of-scope message never triggers Cypher and never reaches the language model; the assistant answers that it does not have the knowledge to answer. A keyword guard runs before the classifiers and catches these groups:

- **Non-F1 tasks**: writing, translating, coding, chit-chat, general knowledge.
- **Prices and money**: prices, tickets, salaries, prize money, budgets.
- **Weather**: weather, temperature, rain, wind, humidity.
- **Staff, contracts and news**: team principals, engineers, owners, contracts, transfers.
- **Telemetry and laps**: lap times, sectors, tyres, safety cars, speeds, fuel.
- **Speculation**: "will ...", "next year", "who will win", or a year after the data ends (2024). Prediction wording ("predict", "podium", "chances", "odds") is routed to the prediction view instead.

Also refused or not answered by the model:

- When a query returns no rows, the assistant says the knowledge graph has no data for that question. It does not ask the model to fill the gap.
- When a required detail is missing or a name is ambiguous, it asks a clarification question instead of guessing.
- When the retrieved rows do not support an answer, the language model is instructed to say so.

## Evaluation and tests

- Unit and integration tests: `python -m pytest tests/ -v`. Without a database use `python -m pytest tests/ -m "not neo4j" -v`.
- Intent classification: `evaluate_intents.py` with the labelled set `intent_test_set.csv`. The deployed classifier is hybrid: the embedding classifier runs first, and a rule match with a high score and a clear lead overrides it. Accuracy and confusion matrices are in the report.
- Question answering and error analysis: `python run_error_analysis.py` (add `--no-neo4j` to skip the query stage) with `qa_test_set.csv`, plus the held-out sets `heldout_questions.csv` and `heldout2_questions.csv`.
- Prediction explanations: `python run_explanation_cases.py` (real 2022-2024 driver-race cases, including podium and non-podium predictions).
- LLM comparison (needs Neo4j and `GROQ_API_KEY`): `collect_rows.py`, `run_eval.py` (zero-shot) and `run_eval.py --v2` (few-shot), `score.py`, `run_refusal.py`, `run_explanations.py`, `score_explanations.py`, `build_ratings.py`, `score_ratings.py`. See `LLM_README.md`.

## Known limitations

- The score is uncalibrated and saturates: different strong inputs can get an identical score.
- Several drivers in 2022-2024 (for example Piastri and Tsunoda) are not in the training target encodings and use the prior; the explanation says so.
- Pit-stop timing exists only from 2011, and the average duration includes red-flag stops.
- Typos are matched with one edit only, and the out-of-scope guard is keyword-based.
- The graph is a snapshot and does not contain live data.
- Weaker models can misread or embellish rows; the report lists examples.

## Keys and privacy

`config.txt`, API keys and `logs/` are git-ignored and must never be committed. The repository stays private until the evaluation.