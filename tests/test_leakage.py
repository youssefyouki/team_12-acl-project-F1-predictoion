"""No classifier training example may be a near-copy of any test question."""
from __future__ import annotations

import csv
import difflib
import os
import re

import pytest

from nlu.intent_examples import EXAMPLES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRESHOLD = 0.80
TEST_FILES = [("intent_test_set.csv", "question", "utf-8-sig"),
              ("qa_test_set.csv", "question", "utf-8"),
              ("heldout_questions.csv", "question", "utf-8"),
              ("heldout2_questions.csv", "question", "utf-8")]


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _test_questions():
    out = []
    for name, col, enc in TEST_FILES:
        path = os.path.join(ROOT, name)
        if os.path.exists(path):
            out += [(name, r[col]) for r in csv.DictReader(open(path, encoding=enc))]
    return out


def test_no_example_is_close_to_a_test_question():
    tests = _test_questions()
    assert len(tests) >= 100
    bad = []
    for intent, examples in EXAMPLES.items():
        for ex in examples:
            for src, q in tests:
                r = difflib.SequenceMatcher(None, _norm(ex), _norm(q)).ratio()
                if r > THRESHOLD:
                    bad.append((round(r, 2), src, q, intent, ex))
    assert not bad, "\n".join(map(str, sorted(bad, reverse=True)))


def test_the_five_original_exact_copies_are_gone():
    exs = {_norm(e) for v in EXAMPLES.values() for e in v}
    for q in ("Who won the 2019 German Grand Prix?", "Where is the Suzuka circuit located?",
              "What nationality is Lando Norris?"):
        assert _norm(q) not in exs
