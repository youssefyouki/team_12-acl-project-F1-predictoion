import json
import sys
import re
import unicodedata
from collections import defaultdict

NUM = re.compile(r"(?<!\d)-?\d+(?:\.\d+)?")
NAME = re.compile(r"[A-Z][A-Za-z\-]+")
COMMON = set("""the a an in on at of for and or but this that these those his her he she it they
note according based overall during after before from with as is was were also however formula
grand prix season races race f1 yes no sorry i there here their our let so over up all its please
remember throughout to answer scope static january february march april may june july august
results september october november december""".split())


def strip_accents(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c))


def numbers(text):
    text = re.sub(r"(?i)formula\s*1|f1", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)          # 22,735 -> 22735
    return [float(x) for x in NUM.findall(text)]


def has_number(ans_nums, value, key=""):
    wanted = [value]
    if "millisecond" in key:                                  # 27489 ms = 27.489 s
        wanted.append(value / 1000)
    return any(abs(n - w) < 1e-6 for n in ans_nums for w in wanted)


def fact_checks(answer, expected_fact):
    """One True/False per value in the answer key."""
    ans_text = strip_accents(answer).lower()
    ans_nums = numbers(answer)
    out = []
    for pair in expected_fact.split(";"):
        key, _, value = pair.partition("=")
        value = value.strip()
        if re.fullmatch(r"-?\d+(\.\d+)?", value):
            out.append(has_number(ans_nums, float(value), key))
        else:
            out.append(strip_accents(value).lower() in ans_text)
    return out


def invented(answer, item):
    context = json.dumps(item["rows"], ensure_ascii=False) + " " + item["question"] + " " + item["note"]
    ctx_nums = numbers(context)
    ctx_nums += [c / 1000 for c in ctx_nums if abs(c) >= 1000]
    ctx_words = set(re.findall(r"[a-z]+", strip_accents(context).lower()))
    bad = [str(n) for n in numbers(answer) if not any(abs(n - c) < 1e-6 for c in ctx_nums)]
    a = strip_accents(answer)
    for m in NAME.finditer(a):
        w = m.group()
        before = a[:m.start()].rstrip()
        sentence_start = before == "" or before[-1] in ".!?:"
        followed_by_cap = re.match(r"\s+[A-Z]", a[m.end():]) is not None
        if sentence_start and not followed_by_cap:
            continue
        if any(p not in ctx_words and p not in COMMON for p in w.lower().split("-")):
            bad.append(w)
    return bad


items = {i["id"]: i for i in json.load(open("eval_inputs.json", encoding="utf-8"))}
results = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "llm_results.jsonl", encoding="utf-8")]

groups = defaultdict(list)
flagged, missing_main = [], []
for r in results:
    item = items[r["id"]]
    checks = fact_checks(r["answer"], r["expected_fact"]) if r["expected_fact"] else None
    bad = invented(r["answer"], item)
    groups[(r["model"], r["few_shot"])].append((checks, not bad, r))
    if bad:
        flagged.append((r["id"], r["model"], r["few_shot"], bad))
    if checks and not checks[0] and r["model"].startswith("qwen") and r["few_shot"]:
        missing_main.append(r)

print(f"{'model':22} {'prompt':5} {'n':>3} {'main':>6} {'all':>6} {'faithful':>9} {'sec':>5} {'in':>5} {'out':>5}")
for (model, few), rows in sorted(groups.items()):
    keyed = [x for x in rows if x[0]]
    n = len(rows)
    main = sum(1 for x in keyed if x[0][0]) / max(len(keyed), 1)
    allf = sum(1 for x in keyed if all(x[0])) / max(len(keyed), 1)
    faithful = sum(1 for x in rows if x[1]) / n
    lat = sum(x[2]["latency"] for x in rows) / n
    tin = sum(x[2]["input_tokens"] for x in rows) / n
    tout = sum(x[2]["output_tokens"] for x in rows) / n
    print(f"{model:22} {'few' if few else 'zero':5} {n:>3} {main:>6.0%} {allf:>6.0%} {faithful:>9.0%} {lat:>5.1f} {tin:>5.0f} {tout:>5.0f}")

print("\nFLAGGED as invented (check by hand):")
for f in flagged[:25]:
    print(f)

print("\nqwen few-shot answers WITHOUT the main fact (real mistakes or checker problems?):")
for r in missing_main[:8]:
    print("ID", r["id"], "|", r["question"])
    print("  expected:", r["expected_fact"])
    print("  answer  :", r["answer"][:250])


