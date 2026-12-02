import os
from groq import Groq
from llm.prompt import build_prompt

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

client = Groq(api_key=os.environ["GROQ_API_KEY"])
reply = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{"role": "user", "content": prompt}],
)
print(reply.choices[0].message.content)