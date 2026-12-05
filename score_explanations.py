import json
import re

cases = {c["case"]: c for c in json.load(open("explanation_cases.json", encoding="utf-8"))}
results = json.load(open("explanation_results.json", encoding="utf-8"))

try:
    from prediction.model import _LABELS
    ALL_LABELS = set(_LABELS.values())
except Exception:
    ALL_LABELS = set()

STOP = {"of", "the", "last", "races", "prev", "round", "to"}
CAUSAL = re.compile(r"\b(caused?|because of|because|due to|led to|resulted in|thanks to|"
                    r"result of|responsible for)\b", re.I)
NUM = re.compile(r"(?<!\d)-?\d+(?:\.\d+)?")


def normalise(text, ctx):
    t = text.lower()
    for w in ("spot", "spots", "slot", "place", "placing"):
        t = re.sub(rf"\b{w}\b", "position", t)
    t = t.replace("pole", "pole position qualifying grid starting")
    t = t.replace("average", "avg")
    t = t.replace(ctx["constructor"].lower(), "constructor").replace("team", "constructor")
    for part in ctx["driver"].lower().split():
        t = t.replace(part, "driver")
    t = re.sub(r"\b(his|her)\b", "driver", t)
    return t


def stems(text):
    return {w[:5] for w in re.findall(r"[a-z]+", text)}


def label_words(label):
    return {w[:5] for w in re.findall(r"[a-z]+", label.lower()) if w not in STOP}


def overlap(label, answer_stems):
    words = label_words(label)
    return len(words & answer_stems) / max(len(words), 1)


def nums(text):
    return [float(x) for x in NUM.findall(text.replace(",", ""))]


def decimals(n):
    s = repr(n)
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


rows = {}
causal_phrases = []
for r in results:
    case = cases[r["case"]]
    shap = case["shap"]
    top = shap["top_positive"] + shap["top_negative"]
    listed = {x["label"] for x in top} | {x["label"] for x in shap["global_importance"]}
    text = r["answer"]
    st = stems(normalise(text, case["context"]))
    named = [overlap(x["label"], st) >= 0.6 for x in top]
    other = [l for l in ALL_LABELS - listed if overlap(l, st) >= 1.0]
    prompt_nums = nums(case["prompt"])
    extra = [n for n in nums(text)
             if not any(abs(n - p) < 1e-6 or round(p, decimals(n)) == n for p in prompt_nums)]
    m = CAUSAL.search(text)
    if m:
        start = max(m.start() - 50, 0)
        causal_phrases.append((r["model"], r["case"][:25], text[start:m.end() + 50].replace("\n", " ")))
    rows.setdefault(r["model"], []).append({
        "named": sum(named) / max(len(named), 1), "other": bool(other), "causal": bool(m),
        "prob": "probability" in text.lower(),
        "sent": len(re.findall(r"[.!?](?:\s|$)", text.strip())),
        "extra": bool(extra), "sec": r["latency"]})

print(f"{'model':22} {'n':>2} {'top named':>10} {'causal':>7} {'prob':>5} {'other feat':>10} "
      f"{'extra num':>9} {'sent':>5} {'sec':>5}")
for model, rs in rows.items():
    n = len(rs)
    print(f"{model:22} {n:>2} {sum(x['named'] for x in rs) / n:>10.0%} "
          f"{sum(x['causal'] for x in rs) / n:>7.0%} {sum(x['prob'] for x in rs) / n:>5.0%} "
          f"{sum(x['other'] for x in rs) / n:>10.0%} {sum(x['extra'] for x in rs) / n:>9.0%} "
          f"{sum(x['sent'] for x in rs) / n:>5.1f} {sum(x['sec'] for x in rs) / n:>5.1f}")

print("\nCAUSAL-LOOKING PHRASES (decide by hand: does it say the feature caused a podium?)")
for p in causal_phrases:
    print(p)