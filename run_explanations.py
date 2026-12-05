import json
import re
import time

from llm.client import ask, MODELS

cases = json.load(open("explanation_cases.json", encoding="utf-8"))

try:
    from prediction.model import _LABELS
    ALL_LABELS = set(_LABELS.values())
except Exception:
    ALL_LABELS = set()

CAUSAL = re.compile(r"\b(caused?|because of|due to|led to|resulted in|thanks to|result of|responsible for)\b", re.I)
NUM = re.compile(r"(?<!\d)-?\d+(?:\.\d+)?")


def base(label):
    """'constructor podium rate (last 5 races)' -> 'constructor podium rate'"""
    return re.sub(r"\s*\(.*?\)", "", label).strip().lower()


def nums(text):
    return [float(x) for x in NUM.findall(text.replace(",", ""))]


results = []
for case in cases:
    shap = case["shap"]
    top = shap["top_positive"] + shap["top_negative"]
    listed = {x["label"] for x in top} | {x["label"] for x in shap["global_importance"]}
    prompt_nums = nums(case["prompt"])
    for model in MODELS:
        r = ask(model, case["prompt"])
        if r["error"]:
            time.sleep(20)
            r = ask(model, case["prompt"])
        if r["error"]:
            print("FAILED", case["case"], model)
            continue
        text = r["answer"]
        low = text.lower()
        named = [base(x["label"]) in low for x in top]
        checks = {
            "top_named": sum(named) / len(named),
            "other_features": [l for l in ALL_LABELS - listed if base(l) in low],
            "causal": bool(CAUSAL.search(text)),
            "says_probability": "probability" in low,
            "raw_shap": any(f"{abs(x['shap']):.4f}" in text for x in top),
            "sentences": len(re.findall(r"[.!?](?:\s|$)", text.strip())),
            "extra_numbers": [n for n in nums(text)
                              if not any(abs(n - p) < 1e-6 for p in prompt_nums)],
        }
        results.append({"case": case["case"], "model": model, "answer": text,
                        "latency": r["latency"], "input_tokens": r["input_tokens"],
                        "output_tokens": r["output_tokens"], "checks": checks})
        print(case["case"][:28], "|", model, "|", text[:200].replace("\n", " "))
        time.sleep(1)

json.dump(results, open("explanation_results.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

print("\nSUMMARY per model")
print(f"{'model':22} {'n':>2} {'top named':>10} {'causal':>7} {'prob':>5} {'rawSHAP':>8} "
      f"{'other feat':>10} {'extra num':>9} {'sent':>5} {'sec':>5}")
for model in MODELS:
    rs = [x for x in results if x["model"] == model]
    if not rs:
        continue
    n = len(rs)
    pct = lambda f: sum(1 for x in rs if f(x["checks"])) / n
    print(f"{model:22} {n:>2} "
          f"{sum(x['checks']['top_named'] for x in rs) / n:>10.0%} "
          f"{pct(lambda c: c['causal']):>7.0%} {pct(lambda c: c['says_probability']):>5.0%} "
          f"{pct(lambda c: c['raw_shap']):>8.0%} {pct(lambda c: c['other_features']):>10.0%} "
          f"{pct(lambda c: c['extra_numbers']):>9.0%} "
          f"{sum(x['checks']['sentences'] for x in rs) / n:>5.1f} "
          f"{sum(x['latency'] for x in rs) / n:>5.1f}")