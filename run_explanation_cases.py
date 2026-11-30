"""
run_explanation_cases.py — produce explanation outputs for 5 driver-race cases.

Runs PodiumPredictor.explain() on 5 handpicked historical races (at least 1
predicted podium, 1 predicted non-podium), saves results to:

    explanation_cases.csv    — one row per case: score, class, top features
    explanation_cases.json   — full dump including graph facts and prompt

Usage:
    python run_explanation_cases.py
    python run_explanation_cases.py --no-neo4j   # skip graph fact retrieval

No Neo4j is required; graph facts will be empty when skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from prediction import PodiumPredictor


CASES = [
    # (label, record, driver_id, constructor_id, circuit_id, race_date, race_year,
    #  driver_name, constructor_name, circuit_name, race_name, actual_finish)
    {
        "label": "Hamilton_Silverstone_2020",
        "record": {
            "grid_filled": 1, "quali_pos": 1,
            "drv_pts_prev": 157.0, "drv_standing_prev": 1,
            "con_pts_prev": 221.0, "con_standing_prev": 1,
            "driver_podium_rate_5_filled": 0.8, "driver_points_avg_5_filled": 18.0,
            "is_first_race_driver": 0,
            "constructor_podium_rate_5_filled": 0.8, "constructor_points_avg_5_filled": 24.0,
            "is_first_race_constructor": 0,
        },
        "driver_id": 1, "constructor_id": 131, "circuit_id": 9,
        "race_date": "2020-08-02", "race_year": 2020,
        "driver_name": "Lewis Hamilton", "constructor_name": "Mercedes",
        "circuit_name": "Silverstone", "race_name": "2020 British Grand Prix",
        "actual_finish": 1,
    },
    {
        "label": "Verstappen_Monaco_2022",
        "record": {
            "grid_filled": 1, "quali_pos": 1,
            "drv_pts_prev": 110.0, "drv_standing_prev": 1,
            "con_pts_prev": 183.0, "con_standing_prev": 1,
            "driver_podium_rate_5_filled": 0.6, "driver_points_avg_5_filled": 15.0,
            "is_first_race_driver": 0,
            "constructor_podium_rate_5_filled": 0.8, "constructor_points_avg_5_filled": 25.0,
            "is_first_race_constructor": 0,
        },
        "driver_id": 830, "constructor_id": 9, "circuit_id": 6,
        "race_date": "2022-05-29", "race_year": 2022,
        "driver_name": "Max Verstappen", "constructor_name": "Red Bull",
        "circuit_name": "Monaco", "race_name": "2022 Monaco Grand Prix",
        "actual_finish": 1,
    },
    {
        "label": "Latifi_Monza_2021",
        "record": {
            "grid_filled": 18, "quali_pos": 18,
            "drv_pts_prev": 0.0, "drv_standing_prev": 20,
            "con_pts_prev": 0.0, "con_standing_prev": 10,
            "driver_podium_rate_5_filled": 0.0, "driver_points_avg_5_filled": 0.0,
            "is_first_race_driver": 0,
            "constructor_podium_rate_5_filled": 0.0, "constructor_points_avg_5_filled": 0.0,
            "is_first_race_constructor": 0,
        },
        "driver_id": 854, "constructor_id": 3, "circuit_id": 14,
        "race_date": "2021-09-12", "race_year": 2021,
        "driver_name": "Nicholas Latifi", "constructor_name": "Williams",
        "circuit_name": "Monza", "race_name": "2021 Italian Grand Prix",
        "actual_finish": 15,
    },
    {
        "label": "Alonso_Spa_2012",
        "record": {
            "grid_filled": 3, "quali_pos": 3,
            "drv_pts_prev": 116.0, "drv_standing_prev": 2,
            "con_pts_prev": 132.0, "con_standing_prev": 2,
            "driver_podium_rate_5_filled": 0.6, "driver_points_avg_5_filled": 16.0,
            "is_first_race_driver": 0,
            "constructor_podium_rate_5_filled": 0.4, "constructor_points_avg_5_filled": 15.0,
            "is_first_race_constructor": 0,
        },
        "driver_id": 4, "constructor_id": 6, "circuit_id": 13,
        "race_date": "2012-09-02", "race_year": 2012,
        "driver_name": "Fernando Alonso", "constructor_name": "Ferrari",
        "circuit_name": "Spa-Francorchamps", "race_name": "2012 Belgian Grand Prix",
        "actual_finish": 2,
    },
    {
        "label": "Norris_pitlane_start_2023",
        "record": {
            "grid_filled": 0, "quali_pos": 5,
            "drv_pts_prev": 136.0, "drv_standing_prev": 6,
            "con_pts_prev": 162.0, "con_standing_prev": 4,
            "driver_podium_rate_5_filled": 0.2, "driver_points_avg_5_filled": 8.0,
            "is_first_race_driver": 0,
            "constructor_podium_rate_5_filled": 0.0, "constructor_points_avg_5_filled": 10.0,
            "is_first_race_constructor": 0,
        },
        "driver_id": 846, "constructor_id": 1, "circuit_id": 9,
        "race_date": "2023-07-09", "race_year": 2023,
        "driver_name": "Lando Norris", "constructor_name": "McLaren",
        "circuit_name": "Silverstone", "race_name": "2023 British Grand Prix",
        "actual_finish": 17,
    },
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--no-neo4j", action="store_true",
                   help="skip graph fact retrieval (no Neo4j required)")
    p.add_argument("--out-csv",  default="explanation_cases.csv")
    p.add_argument("--out-json", default="explanation_cases.json")
    return p.parse_args()


def main():
    args = parse_args()
    predictor = PodiumPredictor()
    if not predictor.ready:
        print(f"ERROR: model not loaded: {predictor.error}")
        sys.exit(1)

    runner = None
    if not args.no_neo4j:
        try:
            from retrieval.runner import GraphRunner
            runner = GraphRunner()
            print("Connected to Neo4j.")
        except Exception as exc:
            print(f"[warn] Neo4j unavailable ({exc}). Graph facts will be empty.")

    csv_rows = []
    json_rows = []

    for c in CASES:
        print(f"\n--- {c['label']} ---")
        try:
            exp = predictor.explain(
                c["record"],
                driver_id=c["driver_id"],
                constructor_id=c["constructor_id"],
                circuit_id=c["circuit_id"],
                race_date=c["race_date"],
                race_year=c["race_year"],
                driver_name=c["driver_name"],
                constructor_name=c["constructor_name"],
                circuit_name=c["circuit_name"],
                race_name=c["race_name"],
                actual_finish=c["actual_finish"],
                runner=runner,
            )
        except Exception as exc:
            print(f"  ERROR: {exc}")
            continue

        pred   = exp["prediction"]
        shap_r = exp["shap"]
        ctx    = exp["context"]

        score   = pred["podium_score"]
        is_pod  = pred["predicted_podium"]
        thr     = pred["threshold"]
        filled  = pred["filled_in"]

        top_pos = shap_r["top_positive"]
        top_neg = shap_r["top_negative"]

        print(f"  score={score:.4f}  podium={is_pod}  thr={thr:.4f}")
        print(f"  actual={c['actual_finish']}  filled={filled}")
        print(f"  top+: {[x['label'] for x in top_pos]}")
        print(f"  top-: {[x['label'] for x in top_neg]}")
        print(f"  graph_history: {ctx.get('driver_circuit_history', {}).get('note', 'present')}")

        csv_rows.append({
            "label":          c["label"],
            "driver":         c["driver_name"],
            "race":           c["race_name"],
            "actual_finish":  c["actual_finish"],
            "podium_score":   round(score, 4),
            "predicted_podium": is_pod,
            "threshold":      thr,
            "filled_in":      "; ".join(filled) if filled else "",
            "top_pos_1":      top_pos[0]["label"] if len(top_pos) > 0 else "",
            "top_pos_2":      top_pos[1]["label"] if len(top_pos) > 1 else "",
            "top_neg_1":      top_neg[0]["label"] if len(top_neg) > 0 else "",
            "top_neg_2":      top_neg[1]["label"] if len(top_neg) > 1 else "",
        })

        json_rows.append({
            "label":      c["label"],
            "record":     c["record"],
            "prediction": pred,
            "shap": {
                "feature_names":    shap_r["feature_names"],
                "feature_values":   shap_r["feature_values"],
                "base_value":       shap_r["base_value"],
                "top_positive":     shap_r["top_positive"],
                "top_negative":     shap_r["top_negative"],
                "global_importance": shap_r["global_importance"],
            },
            "context": {k: v for k, v in ctx.items()
                        if not isinstance(v, bytes)},
            "prompt":   exp["prompt"],
        })

    # Write CSV
    if csv_rows:
        fields = list(csv_rows[0].keys())
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nCSV written: {args.out_csv}  ({len(csv_rows)} cases)")

    # Write JSON
    if json_rows:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(json_rows, f, indent=2, ensure_ascii=False)
        print(f"JSON written: {args.out_json}  ({len(json_rows)} cases)")

    if runner:
        runner.close()

    # Summary
    podiums     = [r for r in csv_rows if r["predicted_podium"]]
    non_podiums = [r for r in csv_rows if not r["predicted_podium"]]
    print(f"\nSummary: {len(podiums)} predicted podium, {len(non_podiums)} predicted non-podium")


if __name__ == "__main__":
    main()
