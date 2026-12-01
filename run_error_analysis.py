"""
run_error_analysis.py - evaluate the full pipeline on the QA test set.

Every question in qa_test_set.csv goes through
  1. Understander (Member 1)  -> intent + entities + status
  2. retrieval.run_query      -> Cypher + rows
and is checked at these stages (a row fails at the FIRST stage that breaks):

  intent   wrong intent (an intent listed in `accepted_intents` also counts as right;
           the report states why - e.g. two intents return the same answer)
  entity   - the NLU asked for clarification when the CSV expects a normal answer, OR
           - the NLU answered when the CSV expects a clarification
             (expected_status = ambiguous / missing / rephrase), OR
           - an extracted entity differs from expected_driver / constructor /
             circuit / year_from / year_to
  query    template ValueError or Neo4j error
  empty    emptiness differs from expect_empty
  fact     the query returned rows but the value in `expected_fact` is not in them

A correct clarification (nlu status == expected_status) is a PASS.

expected_fact format: "key=value;key=value", gold values taken from the source
CSVs. A key matches any returned row (lists match if they contain the value);
numbers compare with a small tolerance; "first:key=value" only checks row 0
(used for rankings). Rows with no expected_fact are counted as "fact unchecked".

With --no-neo4j (or when the connection fails) query-stage rows are "not evaluated"
and never counted as passed.

Usage:
    python run_error_analysis.py
    python run_error_analysis.py --csv qa_test_set.csv --data data
    python run_error_analysis.py --no-neo4j
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from nlu.understand import Understander
from retrieval import run_query
from retrieval.runner import GraphRunner

CLARIFICATIONS = ("ambiguous", "missing", "rephrase")
NO_QUERY_INTENTS = ("out_of_scope", "podium_prediction")
TOL_ABS = 0.011       # floats are rounded to 2 dp in the gold values


def parse_args():
    p = argparse.ArgumentParser(description="F1 assistant pipeline error analysis")
    p.add_argument("--csv", default="qa_test_set.csv", help="path to the QA test set CSV")
    p.add_argument("--data", default="data", help="directory with the F1 CSV files")
    p.add_argument("--out", default="error_analysis_report.csv", help="output report CSV path")
    p.add_argument("--no-neo4j", action="store_true",
                   help="skip the query-execution step (useful when Neo4j is offline)")
    return p.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_test_set(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bool(v):
    return (v or "").strip().lower() in ("true", "1", "yes")


def _stage(row):
    """Failure stage of an evaluated row dict ('ok' when none)."""
    if row.get("intent_ok") is False:
        return "intent"
    if row.get("entity_stage_failed"):
        return "entity"
    if row.get("query_error"):
        return "query"
    if row.get("empty_mismatch"):
        return "empty"
    if row.get("fact_mismatch"):
        return "fact"
    if row.get("not_evaluated"):
        return "not_evaluated"
    return "ok"


def _check_entities(entities, exp_driver, exp_constructor, exp_circuit,
                    exp_year_from, exp_year_to):
    """Mismatch strings between extracted entities and the CSV expectations ([] = ok)."""
    mismatches = []

    def _cmp(label, csv_val, actual):
        if not csv_val:
            return
        if actual is None:
            mismatches.append("%s: expected %r, got None (not extracted)" % (label, csv_val))
            return
        try:
            if int(csv_val) != int(actual):
                mismatches.append("%s: expected %r, got %r" % (label, csv_val, actual))
        except (ValueError, TypeError):
            if str(csv_val).strip() != str(actual).strip():
                mismatches.append("%s: expected %r, got %r" % (label, csv_val, actual))

    _cmp("driver", exp_driver, entities.get("driver"))
    _cmp("constructor", exp_constructor, entities.get("constructor"))
    _cmp("circuit", exp_circuit, entities.get("circuit"))
    _cmp("year_from", exp_year_from, entities.get("year_from") or entities.get("year"))
    _cmp("year_to", exp_year_to, entities.get("year_to") or entities.get("year"))
    return mismatches


def parse_facts(text):
    """'a=1;first:b=x' -> [(key, value, first_only)]"""
    out = []
    for part in (text or "").split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        key, value = part.split("=", 1)
        first = key.startswith("first:")
        out.append((key[6:] if first else key, value.strip(), first))
    return out


def _value_matches(actual, want):
    if isinstance(actual, (list, tuple)):
        return any(_value_matches(a, want) for a in actual)
    if actual is None or isinstance(actual, bool):
        return False
    try:
        w = float(want)
        return math.isclose(float(actual), w, rel_tol=1e-6, abs_tol=TOL_ABS)
    except (ValueError, TypeError):
        return str(actual).strip().lower() == want.strip().lower()


def check_facts(expected_fact, rows):
    """Return the list of facts that are NOT found in rows ([] = all found)."""
    missing = []
    for key, want, first in parse_facts(expected_fact):
        pool = rows[:1] if first else rows
        if not any(key in r and _value_matches(r[key], want) for r in pool):
            missing.append("%s%s=%s" % ("first:" if first else "", key, want))
    return missing


# ── Main evaluation loop ──────────────────────────────────────────────────────

def evaluate(args):
    items = load_test_set(args.csv)
    print("Loaded %d test items from %s" % (len(items), args.csv))

    understander = Understander(args.data)

    runner = None
    if not args.no_neo4j:
        try:
            runner = GraphRunner()
            print("Connected to Neo4j.")
        except Exception as exc:
            print("[warn] Neo4j connection failed (%s). Running with --no-neo4j behaviour." % exc)
            runner = None

    results = []
    intent_counts = defaultdict(int)     # {expected_intent: total}   (includes NLU crashes)
    correct_intent = defaultdict(int)    # {expected_intent: correct}
    failures_by_stage = defaultdict(list)
    accepted_alt = []
    cache = None
    caches_by_id = {}                    # {question id: cache after that question}

    for item in items:
        qid = item["id"]
        question = item["question"]
        expected_intent = item["expected_intent"]
        accepted = [a.strip() for a in (item.get("accepted_intents") or "").split("|") if a.strip()]
        expect_empty = _bool(item.get("expect_empty", "false"))
        category = item.get("category", "")
        expected_status = (item.get("expected_status") or "").strip() or "ok"
        expected_fact = (item.get("expected_fact") or "").strip()
        is_followup = category == "follow_up"

        exp_driver = (item.get("expected_driver") or "").strip()
        exp_constructor = (item.get("expected_constructor") or "").strip()
        exp_circuit = (item.get("expected_circuit") or "").strip()
        exp_year_from = (item.get("expected_year_from") or "").strip()
        exp_year_to = (item.get("expected_year_to") or "").strip()

        parent = (item.get("follow_up_of") or "").strip()
        if parent:
            cache = caches_by_id.get(parent)
            if cache is None:
                print("[warn] row %s: follow_up_of=%s has no cache (parent missing, "
                      "failed or not yet run); using no context" % (qid, parent))
        elif not is_followup:
            cache = None

        intent_counts[expected_intent] += 1       # counted before the NLU can crash
        t0 = time.perf_counter()

        # ── Stage 1: NLU ────────────────────────────────────────────────────
        try:
            nlu = understander.understand(question, cache)
        except Exception as exc:
            results.append(_failure(qid, question, expected_intent, "nlu_crash",
                                    "Understander crashed: %s" % exc, category))
            failures_by_stage["intent"].append(results[-1])
            continue

        actual_intent = nlu.get("intent")
        nlu_status = nlu.get("status")
        entities = nlu.get("entities", {})
        cache = nlu.get("cache")
        caches_by_id[qid] = cache

        intent_ok = (actual_intent == expected_intent) or (actual_intent in accepted)
        if intent_ok:
            correct_intent[expected_intent] += 1

        row = {
            "id": qid, "question": question, "expected_intent": expected_intent,
            "actual_intent": actual_intent, "intent_ok": intent_ok,
            "nlu_status": nlu_status, "entities": json.dumps(entities),
            "category": category, "expect_empty": expect_empty,
            "expected_status": expected_status,
        }

        if not intent_ok:
            row["error"] = "Intent: expected '%s', got '%s'" % (expected_intent, actual_intent)
            failures_by_stage["intent"].append(row)
            results.append(row)
            continue
        if actual_intent != expected_intent:
            row["intent_accepted_alternative"] = True
            row["accepted_reason"] = item.get("notes", "")
            accepted_alt.append(row)

        # ── Stage 2: clarification / entity check ────────────────────────────
        if nlu_status in CLARIFICATIONS:
            if nlu_status == expected_status:
                row["clarification_ok"] = True
                row["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                results.append(row)
                continue
            # A clarification that is not the expected one is a failure for every intent
            # (a prediction question that asks "which driver?" because a typo was not
            # recognised must not pass).
            row["entity_stage_failed"] = True
            row["error"] = ("Entity stage: status='%s' (expected '%s'), clarification='%s'"
                            % (nlu_status, expected_status, nlu.get("clarification")))
            failures_by_stage["entity"].append(row)
            results.append(row)
            continue
        elif expected_status in CLARIFICATIONS:
            row["entity_stage_failed"] = True
            row["error"] = ("Entity stage: should have asked for clarification "
                            "(expected status '%s') but the NLU answered with entities %s"
                            % (expected_status, json.dumps(entities)))
            failures_by_stage["entity"].append(row)
            results.append(row)
            continue

        mismatches = _check_entities(entities, exp_driver, exp_constructor, exp_circuit,
                                     exp_year_from, exp_year_to)
        if mismatches:
            row["entity_stage_failed"] = True
            row["error"] = "Entity mismatch: " + "; ".join(mismatches)
            failures_by_stage["entity"].append(row)
            results.append(row)
            continue

        # ── Stage 3: query ───────────────────────────────────────────────────
        if expected_intent in NO_QUERY_INTENTS:
            row["skipped_query"] = True
            row["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            results.append(row)
            continue

        if runner is None:
            row["not_evaluated"] = True
            row["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            results.append(row)
            continue

        try:
            qresult = run_query(actual_intent, entities, runner)
        except Exception as exc:
            row["query_error"] = True
            row["error"] = "run_query crashed: %s" % exc
            failures_by_stage["query"].append(row)
            results.append(row)
            continue

        if qresult.get("error"):
            row["query_error"] = True
            row["error"] = qresult["message"]
            failures_by_stage["query"].append(row)
            results.append(row)
            continue

        # ── Stage 4: empty-result check ──────────────────────────────────────
        got_empty = qresult.get("empty", False)
        if got_empty != expect_empty:
            row["empty_mismatch"] = True
            row["error"] = ("Empty mismatch: expected empty=%s, got empty=%s - %s"
                            % (expect_empty, got_empty, qresult.get("message", "")))
            failures_by_stage["empty"].append(row)
            results.append(row)
            continue

        # ── Stage 5: fact check ──────────────────────────────────────────────
        rows_out = qresult.get("rows", [])
        if expected_fact and not got_empty:
            missing = check_facts(expected_fact, rows_out)
            row["fact_checked"] = True
            if missing:
                row["fact_mismatch"] = True
                row["error"] = "Fact not found in %d returned row(s): %s" % (
                    len(rows_out), "; ".join(missing))
                failures_by_stage["fact"].append(row)
                results.append(row)
                continue
        elif not got_empty:
            row["fact_unchecked"] = True

        row["rows_returned"] = len(rows_out)
        row["cypher_snippet"] = (qresult.get("cypher") or "")[:120].replace("\n", " ")
        row["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        results.append(row)

    # ── Summary ───────────────────────────────────────────────────────────────
    total = len(items)
    not_ev = [r for r in results if r.get("not_evaluated")]
    eval_rows = [r for r in results if not r.get("not_evaluated")]
    passed = sum(1 for r in eval_rows
                 if _stage(r) == "ok" or r.get("skipped_query") or r.get("clarification_ok"))
    failed = len(eval_rows) - passed
    fact_checked = sum(1 for r in results if r.get("fact_checked"))
    fact_ok = sum(1 for r in results if r.get("fact_checked") and not r.get("fact_mismatch"))
    fact_unchecked = sum(1 for r in results if r.get("fact_unchecked"))

    print("\n" + "=" * 60)
    print("RESULTS:  %d/%d evaluated rows passed  (%d failures)" % (passed, len(eval_rows), failed))
    if not_ev:
        print("          %d row(s) not evaluated (query step skipped - run without --no-neo4j)"
              % len(not_ev))
    print("          %d total rows in test set" % total)
    print("          facts: %d checked (%d correct), %d unchecked (no gold value)"
          % (fact_checked, fact_ok, fact_unchecked))
    print("=" * 60)

    print("\nIntent accuracy by intent (NLU crashes count as wrong):")
    print("  %-30s %7s %6s %6s" % ("Intent", "Correct", "Total", "Acc"))
    print("  %s %s %s %s" % ("-" * 30, "-" * 7, "-" * 6, "-" * 6))
    for intent in sorted(intent_counts):
        n, c = intent_counts[intent], correct_intent.get(intent, 0)
        print("  %-30s %7d %6d %6s" % (intent, c, n, "%.0f%%" % (100 * c / n) if n else "n/a"))

    if accepted_alt:
        print("\nAccepted alternative intents used (counted as correct):")
        for r in accepted_alt:
            print("  [%s] expected '%s', got '%s' - %s" % (
                r["id"], r["expected_intent"], r["actual_intent"], r["accepted_reason"]))

    print("\nFailures by stage:")
    for stage in ("intent", "entity", "query", "empty", "fact"):
        fs = failures_by_stage[stage]
        if fs:
            print("\n  %s (%d failures):" % (stage.upper(), len(fs)))
            for f in fs:
                print("    [%s] %s" % (f["id"], f["question"][:60]))
                print("          -> %s" % f.get("error", "")[:140])

    if not_ev:
        print("\n  NOT EVALUATED (%d rows, --no-neo4j):" % len(not_ev))
        for r in not_ev:
            print("    [%s] %s" % (r["id"], r["question"][:60]))

    if results:
        fieldnames = sorted({k for r in results for k in r.keys()})
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        print("\nReport written to %s" % args.out)

    if runner:
        runner.close()
    return results


def _failure(qid, question, expected_intent, stage, error, category):
    return {
        "id": qid, "question": question, "expected_intent": expected_intent,
        "actual_intent": None, "intent_ok": False, "nlu_status": None,
        "entities": "{}", "category": category, "expect_empty": False,
        "expected_status": "ok", "error": error,
    }


if __name__ == "__main__":
    evaluate(parse_args())
