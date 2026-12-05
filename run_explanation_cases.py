"""
run_explanation_cases.py - explanation outputs for real 2022-2024 driver-race cases.

Feature records are rebuilt from the raw F1 CSVs (build_case_features.py, which
mirrors the M1 notebook; its target-encoding counts and training medians were
checked to equal inference_params.pkl). Nothing is hand-typed.

Every 2022-2024 start is scored, then cases are auto-selected so the set covers
(when the data has them):
    true positive, false positive, false negative, true negative (back of grid),
    a pit-lane start (grid_is_zero=1; M1 numbers it last_slot+1; 37 rows in 2022-24),
    the largest grid penalty (max positive quali_grid_gap) and a midfield case.

Each case is cross-checked against Neo4j: the grid and finishing position of that
driver in that race must equal the CSV values (a mismatch stops the run). With
--no-neo4j the script prints "not cross-checked against the graph".

A ValidationError on one row skips that row (reported) instead of ending the run.
Assertions: at least 5 cases, one predicted podium and one predicted non-podium.

Usage:
    python run_explanation_cases.py                # Neo4j graph facts + cross-check
    python run_explanation_cases.py --no-neo4j     # skip graph facts
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from build_case_features import build_feature_table, row_to_record
from prediction import PodiumPredictor, ValidationError

_CYPHER_CROSSCHECK = """
MATCH (res:Result)-[:FOR_RACE]->(r:Race {raceId: $raceId}),
      (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
RETURN toInteger(res.grid) AS grid, toInteger(res.positionOrder) AS position_order
"""


def crosscheck(runner, row):
    """Return (ok, text). The CSV grid/finish must equal a Result row in Neo4j."""
    if runner is None:
        return None, "not cross-checked against the graph"
    got = runner.run(_CYPHER_CROSSCHECK,
                     {"raceId": int(row["raceId"]), "driverId": int(row["driverId"])})
    want = (int(row["grid"]), int(row["positionOrder"]))
    have = [(g["grid"], g["position_order"]) for g in got]
    if want in have:
        return True, "graph agrees: grid=%d finish=P%d" % want
    return False, "MISMATCH csv=%s graph=%s" % (want, have)


def select_cases(table, predictor, year_from=2022, year_to=2024, n=8):
    sub = table[table["year"].between(year_from, year_to)].copy()
    scores, skipped = {}, []
    for idx, r in sub.iterrows():
        try:
            scores[idx] = predictor.predict(row_to_record(r))
        except ValidationError as exc:
            skipped.append((r["driver_name"], r["race_name"], int(r["year"]), exc.errors))
    sub = sub.loc[list(scores)].copy()
    sub["score"] = [scores[i]["podium_score"] for i in sub.index]
    thr = next(iter(scores.values()))["threshold"]
    sub["pred"] = (sub["score"] >= thr).astype(int)

    picks = []

    def take(df, label, ascending=False, by="score"):
        df = df[~df.index.isin([i for i, _ in picks])]
        if len(df):
            picks.append((df.sort_values(by, ascending=ascending).index[0], label))

    take(sub[(sub.pred == 1) & (sub.podium == 1)], "true positive (predicted and finished on podium)")
    first_team = sub.loc[picks[0][0], "constructor_name"] if picks else None
    take(sub[(sub.pred == 1) & (sub.podium == 1) & (sub.constructor_name != first_team)],
         "true positive, different team (not %s)" % first_team)
    take(sub[(sub.pred == 1) & (sub.podium == 0)], "false positive (predicted podium, did not finish top 3)")
    take(sub[(sub.pred == 0) & (sub.podium == 1)], "false negative (podium the model missed)")
    take(sub[(sub.pred == 0) & (sub.podium == 0) & (sub.grid_filled >= 15)],
         "true negative (back of the grid)", ascending=True)
    take(sub[sub.grid_is_zero == 1], "pit-lane start")
    take(sub[sub.quali_grid_gap > 0], "largest grid penalty (max quali_grid_gap)", by="quali_grid_gap")
    take(sub[(sub.pred == 0) & (sub.podium == 0) & sub.grid_filled.between(8, 12)],
         "midfield true negative")
    return sub, [(sub.loc[i], lab) for i, lab in picks[:n]], skipped


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--no-neo4j", action="store_true")
    p.add_argument("--data", default="data")
    p.add_argument("--out-csv", default="explanation_cases.csv")
    p.add_argument("--out-json", default="explanation_cases.json")
    return p.parse_args()


def main():
    args = parse_args()
    predictor = PodiumPredictor()
    if not predictor.ready:
        print("ERROR: model not loaded: %s" % predictor.error)
        sys.exit(1)

    runner = None
    if not args.no_neo4j:
        try:
            from retrieval.runner import GraphRunner
            runner = GraphRunner()
            print("Connected to Neo4j.")
        except Exception as exc:
            print("[warn] Neo4j unavailable (%s). Graph facts skipped; "
                  "cases will not be cross-checked." % exc)

    table = build_feature_table(args.data)
    sub, cases, skipped = select_cases(table, predictor)
    print("Scored %d starts from 2022-2024; selected %d cases." % (len(sub), len(cases)))

    csv_rows, json_rows = [], []
    for row, why in cases:
        rec = row_to_record(row)
        date = str(row["date"])[:10]
        label = "%s - %s %d" % (row["driver_name"], row["race_name"], int(row["year"]))
        print("\n--- %s  [%s] ---" % (label, why))
        ok, check_txt = crosscheck(runner, row)
        print("  cross-check: %s" % check_txt)
        if ok is False:
            raise SystemExit("Cross-check failed for %s: %s" % (label, check_txt))
        try:
            exp = predictor.explain(
                rec,
                driver_id=int(row["driverId"]), constructor_id=int(row["constructorId"]),
                circuit_id=int(row["circuitId"]), race_date=date, race_year=int(row["year"]),
                driver_name=row["driver_name"], constructor_name=row["constructor_name"],
                circuit_name=row["circuit_name"],
                race_name="%d %s" % (int(row["year"]), row["race_name"]),
                actual_finish=int(row["positionOrder"]), runner=runner,
            )
        except ValidationError as exc:
            skipped.append((row["driver_name"], row["race_name"], int(row["year"]), exc.errors))
            print("  SKIPPED (ValidationError): %s" % exc.errors)
            continue
        pred, shap_r, ctx = exp["prediction"], exp["shap"], exp["context"]
        top_pos, top_neg = shap_r["top_positive"], shap_r["top_negative"]
        dch = ctx.get("driver_circuit_history")
        if dch is None:
            graph_note = "not retrieved (Neo4j skipped or failed)"
        elif "starts" in dch:
            graph_note = ("%s earlier starts, avg finish %s, %s wins, %s podiums"
                          % (dch["starts"], dch["avg_finish"], dch["wins"], dch["podiums"]))
        else:
            graph_note = dch.get("note", "")
        print("  grid=%d gap=%d actual=P%d score=%.4f predicted_podium=%d" % (
            int(row["grid_filled"]), int(row["quali_grid_gap"]), int(row["positionOrder"]),
            pred["podium_score"], pred["predicted_podium"]))
        print("  top+: %s" % [x["label"] for x in top_pos])
        print("  top-: %s" % [x["label"] for x in top_neg])
        print("  graph: %s" % graph_note)

        csv_rows.append({
            "case": why, "driver": row["driver_name"], "race": ctx["race"],
            "grid": int(row["grid_filled"]), "quali_grid_gap": int(row["quali_grid_gap"]),
            "actual_finish": int(row["positionOrder"]),
            "podium_score": pred["podium_score"], "predicted_podium": pred["predicted_podium"],
            "threshold": pred["threshold"], "graph_crosscheck": check_txt,
            "graph_facts": graph_note,
            "top_pos_1": top_pos[0]["label"] if top_pos else "",
            "top_pos_2": top_pos[1]["label"] if len(top_pos) > 1 else "",
            "top_neg_1": top_neg[0]["label"] if top_neg else "",
            "top_neg_2": top_neg[1]["label"] if len(top_neg) > 1 else "",
        })
        json_rows.append({
            "case": why, "record": rec, "prediction": pred,
            "shap": {k: shap_r[k] for k in ("feature_names", "feature_values", "base_value",
                                            "top_positive", "top_negative", "global_importance")},
            "context": {k: v for k, v in ctx.items() if not isinstance(v, bytes)},
            "prompt": exp["prompt"],
        })

    print("\nSkipped rows (ValidationError): %d" % len(skipped))
    for who, race, yr, errs in skipped[:10]:
        print("  %s - %s %d: %s" % (who, race, yr, errs))

    assert len(csv_rows) >= 5, "need at least 5 cases, got %d" % len(csv_rows)
    assert any(r["predicted_podium"] for r in csv_rows), "no predicted-podium case"
    assert any(not r["predicted_podium"] for r in csv_rows), "no predicted-non-podium case"

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(json_rows, f, indent=2, ensure_ascii=False, default=str)
    if runner:
        runner.close()
    n_pod = sum(r["predicted_podium"] for r in csv_rows)
    print("\nWrote %s and %s: %d cases, %d predicted podium, %d predicted non-podium"
          % (args.out_csv, args.out_json, len(csv_rows), n_pod, len(csv_rows) - n_pod))


if __name__ == "__main__":
    main()
