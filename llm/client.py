import os
import re
import time
from groq import Groq

MODELS = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "allam-2-7b"]


def plain_reading(rows):
    """Fallback: read the rows directly, without any AI."""
    if not rows:
        return "No data."
    lines = []
    for row in rows[:5]:
        lines.append(", ".join(f"{k}: {v}" for k, v in row.items()))
    return " | ".join(lines)


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # hidden thinking
    text = text.replace("](responseFinished)", "")              # allam junk
    return text.strip()


def ask(model, prompt, rows=None):
    start = time.time()
    try:
        client = Groq(api_key=os.environ["GROQ_API_KEY"])
        reply = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return {
            "model": model,
            "answer": clean(reply.choices[0].message.content or ""),
            "latency": round(time.time() - start, 2),
            "input_tokens": reply.usage.prompt_tokens,
            "output_tokens": reply.usage.completion_tokens,
            "error": None,
        }
    except Exception:
        return {
            "model": model,
            "answer": plain_reading(rows),
            "latency": round(time.time() - start, 2),
            "input_tokens": 0,
            "output_tokens": 0,
            "error": "API connection error",
        }