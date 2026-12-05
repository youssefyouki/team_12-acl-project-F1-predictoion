import csv
import io


def read(path):
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    delimiter = max("\t;,", key=text.split("\n", 1)[0].count)
    return {r["item"]: r for r in csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)}


key = read("rating_key.csv")
for name in ("rating_rater1.csv", "rating_rater2.csv"):
    sheet = read(name)
    print(name)
    for model in sorted({k["model"] for k in key.values()}):
        rows = [sheet[i] for i, k in key.items() if k["model"] == model]
        mean = sum(int(r["fluency_1_to_5"]) for r in rows) / len(rows)
        causal = sum(r["causal_yes_no"].strip().lower() == "yes" for r in rows)
        print(f"  {model:22} n={len(rows)} fluency={mean:.2f} causal={causal}")