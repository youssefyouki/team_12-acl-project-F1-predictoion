from llm.prompt import build_prompt
from llm.client import ask, MODELS

rows = [
    {"position": 1, "driver": "Max Verstappen", "constructor": "Red Bull"},
    {"position": 2, "driver": "Sebastian Vettel", "constructor": "Ferrari"},
    {"position": 3, "driver": "Daniil Kvyat", "constructor": "Toro Rosso"},
]
prompt = build_prompt(
    question="Who won the 2019 German Grand Prix?",
    intent="race_circuit_facts",
    entities={"gp_name": "German Grand Prix", "year": 2019},
    rows=rows,
    note="Top three finishers of the main race.",
)

for m in MODELS:
    r = ask(m, prompt, rows)
    print(r["model"], "|", r["latency"], "s |", r["input_tokens"], "in /", r["output_tokens"], "out |", r["error"])
    print("   ", r["answer"])