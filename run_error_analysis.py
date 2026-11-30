"""
run_error_analysis.py — evaluate the full pipeline on the QA test set.

Runs every question in qa_test_set.csv through:
  1. Understander (Member 1) → intent + entities
  2. retrieval.run_query       → Cypher + rows
Checks:
  - intent match (expected vs actual)
  - empty-result matches expectation (expect_empty flag)
  - query errors (template crashes, Neo4j errors)

Groups failures by stage:
  intent    — wrong intent classified
  entity    — missing or ambiguous entity prevented query
  query     — template raised ValueError or Neo4j returned an error
  empty     — query returned no rows when rows were expected (or vice versa)

Prints a summary table and writes  error_analysis_report.csv.

Usage:
    python run_error_analysis.py
    python run_error_analysis.py --csv qa_test_set.csv --data data
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict

# ── Allow running from any working directory ──────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from nlu.understand import Understander
from retrieval import run_query
from retrieval.runner import GraphRunner


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="F1 assistant pipeline error analysis")
    p.add_argument("--csv",   default="qa_test_set.csv",
                   help="path to the QA test set CSV")
    p.add_argument("--data",  default="data",
                   help="directory with the F1 CSV files (for the entity extractor)")
    p.add_argument("--out",   default="error_analysis_report.csv",
                   help="output report CSV path")
    p.add_argument("--no-neo4j", action="store_true",
                   help="skip the query-execution step (useful when Neo4j is offline)")
    return p.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_test_set(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bool(v: str) -> bool:
    return v.strip().lower() in ("true", "1", "yes")


def _stage(row: dict) -> str:
    """Return the failure stage string from an evaluated row dict."""
    if row.get("intent_ok") is False:
        return "intent"
    if row.get("entity_stage_failed"):
        return "entity"
    if row.get("query_error"):
        return "query"
    if row.get("empty_mismatch"):
        return "empty"
    return "ok"


# ── Main evaluation loop ──────────────────────────────────────────────────────

def evaluate(args):
    items = load_test_set(args.csv)
    print(f"Loaded {len(items)} test items from {args.csv}")

    understander = Understander(args.data)

    runner = None
    if not args.no_neo4j:
        try:
            runner = GraphRunner()
            print("Connected to Neo4j.")
        except Exception as exc:
            print(f"[warn] Neo4j connection failed ({exc}). "
                  "Running with --no-neo4j behaviour.")
            runner = None

    results = []
    intent_counts  = defaultdict(int)   # {expected_intent: total}
    correct_intent = defaultdict(int)   # {expected_intent: correct}
    failures_by_stage: dict[str, list] = defaultdict(list)

    # We simulate the session cache: for follow-up items we carry the
    # previous result's cache.
    cache = None

    for item in items:
        qid      = item["id"]
        question = item["question"]
        expected_intent = item["expected_intent"]
        expect_empty    = _bool(item.get("expect_empty", "false"))
        category        = item.get("category", "")
        is_followup     = category == "follow_up"

        # For non-follow-up items reset the cache (simulate a fresh conversation)
        if not is_followup:
            cache = None

        t0 = time.perf_counter()

        # ── Stage 1: NLU ────────────────────────────────────────────────────
        try:
            nlu = understander.understand(question, cache)
        except Exception as exc:
            results.append(_failure(qid, question, expected_intent, "nlu_crash",
                                    f"Understander crashed: {exc}", category))
            failures_by_stage["intent"].append(results[-1])
            continue

        actual_intent = nlu.get("intent")
        nlu_status    = nlu.get("status")
        entities      = nlu.get("entities", {})
        cache         = nlu.get("cache")

        intent_ok = (actual_intent == expected_intent)
        intent_counts[expected_intent] += 1
        if intent_ok:
            correct_intent[expected_intent] += 1

        row: dict = {
            "id":              qid,
            "question":        question,
            "expected_intent": expected_intent,
            "actual_intent":   actual_intent,
            "intent_ok":       intent_ok,
            "nlu_status":      nlu_status,
            "entities":        json.dumps(entities),
            "category":        category,
            "expect_empty":    expect_empty,
        }

        if not intent_ok:
            row["error"] = f"Intent: expected '{expected_intent}', got '{actual_intent}'"
            failures_by_stage["intent"].append(row)
            results.append(row)
            continue

        # ── Stage 2: entity check ────────────────────────────────────────────
        entity_stage_failed = False
        if nlu_status in ("missing", "ambiguous", "rephrase"):
            if expected_intent not in ("out_of_scope", "podium_prediction"):
                row["entity_stage_failed"] = True
                row["error"] = (
                    f"Entity stage: status='{nlu_status}', "
                    f"clarification='{nlu.get('clarification')}'"
                )
                failures_by_stage["entity"].append(row)
                results.append(row)
                continue

        # ── Stage 3: Cypher template ─────────────────────────────────────────
        if runner is None or expected_intent in ("out_of_scope", "podium_prediction"):
            # Skip query step — still counts as correct if intent matched
            row["skipped_query"] = True
            row["elapsed_ms"]    = round((time.perf_counter() - t0) * 1000, 1)
            results.append(row)
            continue

        try:
            qresult = run_query(actual_intent, entities, runner)
        except Exception as exc:
            row["query_error"] = True
            row["error"]       = f"run_query crashed: {exc}"
            failures_by_stage["query"].append(row)
            results.append(row)
            continue

        # error=True means a Cypher/connection failure (not genuine no-data)
        if qresult.get("error"):
            row["query_error"] = True
            row["error"]       = qresult["message"]
            failures_by_stage["query"].append(row)
            results.append(row)
            continue

        # ── Stage 4: empty-result check ──────────────────────────────────────
        got_empty = qresult.get("empty", False)
        if got_empty != expect_empty:
            row["empty_mismatch"] = True
            row["error"] = (
                f"Empty mismatch: expected empty={expect_empty}, "
                f"got empty={got_empty}  — {qresult.get('message', '')}"
            )
            failures_by_stage["empty"].append(row)
            results.append(row)
            continue

        # ── All stages passed ────────────────────────────────────────────────
        row["rows_returned"] = len(qresult.get("rows", []))
        row["cypher_snippet"] = (qresult.get("cypher") or "")[:120].replace("\n", " ")
        row["elapsed_ms"]     = round((time.perf_counter() - t0) * 1000, 1)
        results.append(row)

    # ── Summary ───────────────────────────────────────────────────────────────
    total  = len(items)
    passed = sum(1 for r in results if _stage(r) == "ok" or r.get("skipped_query"))
    failed = total - passed

    print("\n" + "=" * 60)
    print(f"RESULTS:  {passed}/{total} passed  ({failed} failures)")
    print("=" * 60)

    # Intent accuracy per intent
    print("\nIntent accuracy by intent:")
    all_intents = sorted(intent_counts.keys())
    print(f"  {'Intent':<30} {'Correct':>7} {'Total':>6} {'Acc':>6}")
    print(f"  {'-'*30} {'-'*7} {'-'*6} {'-'*6}")
    for intent in all_intents:
        n   = intent_counts[intent]
        c   = correct_intent.get(intent, 0)
        acc = f"{100*c/n:.0f}%" if n else "n/a"
        print(f"  {intent:<30} {c:>7} {n:>6} {acc:>6}")

    # Failures by stage
    print("\nFailures by stage:")
    for stage in ("intent", "entity", "query", "empty"):
        fs = failures_by_stage[stage]
        if fs:
            print(f"\n  {stage.upper()} ({len(fs)} failures):")
            for f in fs:
                print(f"    [{f['id']}] {f['question'][:60]}")
                print(f"          → {f.get('error', '')[:100]}")

    # Write report CSV
    if results:
        fieldnames = sorted({k for r in results for k in r.keys()})
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        print(f"\nReport written to {args.out}")

    if runner:
        runner.close()

    return results


# ── Helper ────────────────────────────────────────────────────────────────────

def _failure(qid, question, expected_intent, stage, error, category):
    return {
        "id":              qid,
        "question":        question,
        "expected_intent": expected_intent,
        "actual_intent":   None,
        "intent_ok":       False,
        "nlu_status":      None,
        "entities":        "{}",
        "category":        category,
        "expect_empty":    False,
        "error":           error,
    }


if __name__ == "__main__":
    evaluate(parse_args())
