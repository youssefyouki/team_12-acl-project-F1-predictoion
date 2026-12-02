PERSONA = (
    "You are an F1 stats assistant. You answer only from the facts given to you "
    "and you speak simply, like a friendly race commentator."
)

TASK = """Answer the question using ONLY the facts in the context.
- Quote numbers and names exactly as they appear.
- If the context does not contain the answer, say you don't have enough information.
- Say what the numbers cover (the scope note).
- Do not add any name, number or fact that is not in the context.
- Keep it to 1-3 sentences."""


def build_prompt(question, intent, entities, rows, note=""):
    context = (
        f"Question: {question}\n"
        f"Detected intent: {intent}\n"
        f"Entities: {entities}\n"
        f"Results: {rows}\n"
        f"Scope note: {note or 'none'}"
    )
    return f"{PERSONA}\n\nCONTEXT\n{context}\n\nTASK\n{TASK}"