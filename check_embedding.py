"""
check_embedding.py - run the REAL embedding model, with and without name masking.
Run from the project folder (the one that contains data/):  python check_embedding.py
The first run downloads the model (about 90 MB), so it needs internet.
"""
from nlu.embedding_classifier import EmbeddingClassifier, SentenceEncoder
from nlu.entities import EntityExtractor

QUESTIONS = [
    "How many podiums did Leclerc score last year?",
    "Who was quickest in the pits at the 2022 Spanish GP?",
    "Where was Max Verstappen born?",
    "Hamilton at Monza",
    "Is it going to rain at Silverstone on Sunday?",
    "What is the capital of Italy?",
    "Hamilton's lap time record at Monza",
    "And in 2020?",
]
FOLLOW_UPS = ["And in 2020?", "What about Norris?", "2021?",
              "Where was Max Verstappen born?"]

print("Loading model and data...")
enc = SentenceEncoder()
ex = EntityExtractor("data")
plain = EmbeddingClassifier(encoder=enc)
masked = EmbeddingClassifier(encoder=enc, masker=ex.mask)


def show(tag, r):
    top2 = sorted(r["scores"].items(), key=lambda kv: -kv[1])[:2]
    print(f"   {tag:7} -> {r['intent']} ({r['status']}) best={r['best']:.2f} "
          f"margin={r['margin']:.2f} top2={[(k, round(v, 2)) for k, v in top2]}")


for q in QUESTIONS:
    print(q, "   [masked:", ex.mask(q), "]")
    show("plain", plain.classify(q))
    show("masked", masked.classify(q))

print("\n--- follow-ups (previous intent = driver_performance), masked ---")
for q in FOLLOW_UPS:
    r = masked.classify(q, previous_intent="driver_performance")
    print(f"{q}\n   -> {r['intent']} follow_up={r['follow_up']} best={r['best']:.2f}")