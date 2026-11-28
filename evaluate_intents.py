"""
evaluate_intents.py - accuracy and confusion matrices for the intent classifiers
(Milestone 3, Member 1).

Run from the project folder (it needs data/ and intent_test_set.csv):
    python evaluate_intents.py
    python evaluate_intents.py --no-embedding      (rule-based only)

What it does
  1. Checks that no test question is a copy of a training example.
  2. Runs 3 classifiers on every test question:
       rules        keyword rules (with the entity type as a hint)
       emb_plain    embedding similarity on the raw message
       emb_masked   embedding similarity with names masked
  3. Prints accuracy, the confusion matrix, and the errors of each.
  4. Sweeps the minimum score and margin of the embedding classifier.
Everything is also saved in the folder eval_results/ .

How a prediction is scored
  "rephrase" means the classifier refused to guess. It counts as NOT correct
  for accuracy, and is reported separately (rephrase rate), because asking the
  user is safer than a wrong answer. "wrong answer rate" = answered but wrong.
"""
import argparse
import csv
import difflib
import os
import re

from nlu import rule_classifier
from nlu.entities import EntityExtractor, normalize
from nlu.intent_examples import EXAMPLES
from nlu.intents import INTENTS

OUT = "eval_results"
REPHRASE = "rephrase"
LABELS = list(INTENTS)                      # order of the matrix
COLS = LABELS + [REPHRASE]


def load_test(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_leakage(rows):
    """The test questions must differ from the example phrasings."""
    train = [(normalize(s), i, s) for i, ex in EXAMPLES.items() for s in ex]
    problems = 0
    for r in rows:
        n = normalize(r["question"])
        for tn, ti, ts in train:
            ratio = difflib.SequenceMatcher(None, n, tn).ratio()
            if n == tn or ratio >= 0.85:
                problems += 1
                print(f"  WARNING too similar ({ratio:.2f}): test '{r['question']}' ~ example '{ts}'")
    print("Leakage check:", "OK, no test question copies an example"
          if not problems else f"{problems} problem(s), reword those questions")


def matrix(true, pred):
    m = {t: {c: 0 for c in COLS} for t in LABELS}
    for t, p in zip(true, pred):
        m[t][p if p else REPHRASE] += 1
    return m


def summary(true, pred):
    n = len(true)
    correct = sum(t == p for t, p in zip(true, pred))
    reph = sum(p is None for p in pred)
    wrong = n - correct - reph
    return {"n": n, "accuracy": correct / n, "rephrase_rate": reph / n,
            "wrong_rate": wrong / n,
            "accuracy_when_answered": correct / (n - reph) if n > reph else 0.0}


def print_matrix(name, m):
    short = {c: c[:6] for c in COLS}
    print(f"\nConfusion matrix: {name}  (rows = true intent, columns = predicted)")
    print(" " * 24 + " ".join(f"{short[c]:>6}" for c in COLS))
    for t in LABELS:
        print(f"{t:24}" + " ".join(f"{m[t][c]:>6}" for c in COLS))


def save_matrix(name, m):
    with open(os.path.join(OUT, f"confusion_{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted"] + COLS)
        for t in LABELS:
            w.writerow([t] + [m[t][c] for c in COLS])
    try:                                          # picture, only if matplotlib exists
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        a = np.array([[m[t][c] for c in COLS] for t in LABELS])
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.imshow(a, cmap="Blues")
        ax.set_xticks(range(len(COLS)), COLS, rotation=60, ha="right")
        ax.set_yticks(range(len(LABELS)), LABELS)
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                if a[i, j]:
                    ax.text(j, i, a[i, j], ha="center", va="center",
                            color="white" if a[i, j] > a.max() / 2 else "black")
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(name)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"confusion_{name}.png"), dpi=150)
        plt.close(fig)
    except Exception:
        pass


def report(name, rows, preds, details):
    true = [r["intent"] for r in rows]
    s = summary(true, preds)
    print(f"\n=== {name} ===")
    print(f"accuracy {s['accuracy']:.1%} | rephrase {s['rephrase_rate']:.1%} | "
          f"wrong answers {s['wrong_rate']:.1%} | accuracy when it answers "
          f"{s['accuracy_when_answered']:.1%}   (n={s['n']})")
    m = matrix(true, preds)
    print_matrix(name, m)
    save_matrix(name, m)
    print("Errors:")
    errs = 0
    for r, p, d in zip(rows, preds, details):
        if p != r["intent"]:
            errs += 1
            print(f"  [{r['kind']}] {r['question']!r}\n      true={r['intent']}  predicted={p or REPHRASE}  {d}")
    if not errs:
        print("  none")
    by_kind = {}
    for r, p in zip(rows, preds):
        k = by_kind.setdefault(r["kind"], [0, 0])
        k[0] += p == r["intent"]
        k[1] += 1
    print("By kind: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in sorted(by_kind.items())))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--test", default="intent_test_set.csv")
    ap.add_argument("--no-embedding", action="store_true")
    ap.add_argument("--max-wrong", type=float, default=0.10,
                    help="wrong-answer budget used to suggest thresholds")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    rows = load_test(args.test)
    per = {}
    for r in rows:
        per[r["intent"]] = per.get(r["intent"], 0) + 1
    print(f"{len(rows)} test questions; per intent: {per}")
    print("Intents with fewer than 4:", [i for i in LABELS if per.get(i, 0) < 4] or "none")
    check_leakage(rows)

    ex = EntityExtractor(args.data)
    results = {}

    # ---- rules (the entity type is passed as a hint)
    preds, det = [], []
    for r in rows:
        new = ex.resolve(r["question"], intent=None)["new_entities"]
        hints = {"driver": "driver" in new or "driver_b" in new,
                 "constructor": "constructor" in new}
        c = rule_classifier.classify(r["question"], r["previous_intent"] or None, hints)
        preds.append(c["intent"])
        det.append("")
    results["rules"] = report("rules", rows, preds, det)
    rule_preds = list(preds)

    if args.no_embedding:
        return
    from nlu.embedding_classifier import EmbeddingClassifier, SentenceEncoder
    enc = SentenceEncoder()
    variants = {"emb_plain": EmbeddingClassifier(encoder=enc),
                "emb_masked": EmbeddingClassifier(encoder=enc, masker=ex.mask)}
    cached = {}
    for name, clf in variants.items():
        scs = [clf.scores(r["question"]) for r in rows]
        cached[name] = scs
        preds, det = [], []
        for r, sc in zip(rows, scs):
            c = clf.decide(sc, r["question"], r["previous_intent"] or None)
            preds.append(c["intent"])
            det.append(f"best={c['best']:.2f} margin={c['margin']:.2f}")
        results[name] = report(name, rows, preds, det)
        if name == "emb_masked":
            emb_preds = list(preds)

    # ---- hybrids: use one classifier, fall back to the other when it refuses
    results["hybrid_rules_first"] = report(
        "hybrid_rules_first", rows,
        [r if r else e for r, e in zip(rule_preds, emb_preds)],
        ["rules answer, else embedding"] * len(rows))
    results["hybrid_emb_first"] = report(
        "hybrid_emb_first", rows,
        [e if e else r for r, e in zip(rule_preds, emb_preds)],
        ["embedding answers, else rules"] * len(rows))

    # ---- threshold sweep (masked classifier)
    clf, scs = variants["emb_masked"], cached["emb_masked"]
    true = [r["intent"] for r in rows]
    table = []
    for ms in [x / 100 for x in range(30, 66, 5)]:
        for mg in [x / 100 for x in range(0, 11, 1)]:
            preds = [clf.decide(sc, r["question"], r["previous_intent"] or None,
                                min_score=ms, margin=mg)["intent"]
                     for r, sc in zip(rows, scs)]
            s = summary(true, preds)
            table.append((ms, mg, s))
    with open(os.path.join(OUT, "threshold_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["min_score", "margin", "accuracy", "rephrase_rate", "wrong_rate"])
        for ms, mg, s in table:
            w.writerow([ms, mg, f"{s['accuracy']:.3f}", f"{s['rephrase_rate']:.3f}", f"{s['wrong_rate']:.3f}"])
    # highest accuracy within the wrong-answer budget; ties -> fewer rephrases,
    # then the more cautious (higher) min_score
    ok = [t for t in table if t[2]["wrong_rate"] <= args.max_wrong + 1e-9] or table
    best = max(ok, key=lambda t: (t[2]["accuracy"], -t[2]["rephrase_rate"], t[0], t[1]))
    print("\n=== threshold sweep (emb_masked) ===")
    print("min_score margin | accuracy rephrase wrong")
    for ms, mg, s in table:
        if mg in (0.0, 0.03, 0.05, 0.1) and ms in (0.3, 0.4, 0.45, 0.5, 0.6):
            print(f"   {ms:.2f}    {mg:.2f}  |  {s['accuracy']:.1%}   {s['rephrase_rate']:.1%}   {s['wrong_rate']:.1%}")
    print(f"\nSuggested: min_score={best[0]:.2f} margin={best[1]:.2f} -> "
          f"accuracy {best[2]['accuracy']:.1%}, rephrase {best[2]['rephrase_rate']:.1%}, "
          f"wrong {best[2]['wrong_rate']:.1%}  (highest accuracy with at most {args.max_wrong:.0%} wrong answers)")
    print("Note: tuning on the same questions you report makes the accuracy a little "
          "optimistic. Say so in the report.")

    # ---- overall comparison
    print("\n=== comparison ===")
    for k, s in results.items():
        print(f"{k:11} accuracy {s['accuracy']:.1%}  rephrase {s['rephrase_rate']:.1%}  "
              f"wrong {s['wrong_rate']:.1%}")


if __name__ == "__main__":
    main()