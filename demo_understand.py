"""
demo_understand.py - talk to the real pipeline (embedding model + rules + entities).
Run from the project folder:   python demo_understand.py
Type 'quit' to stop. The session cache is kept between lines, so follow-ups work.
If the assistant asks "which one do you mean?", just type your answer.
"""
from nlu.understand import Understander

print("Loading...")
u = Understander("data")
cache, pending = {}, None
while True:
    msg = input("\nYou: ").strip()
    if msg.lower() in ("quit", "exit"):
        break
    if pending:
        r = u.answer(msg, pending)
        # not a valid choice but a whole new question -> treat it as a new question
        if "Sorry, I did not catch that" in (r["clarification"] or "") and len(msg.split()) > 3:
            r = u.understand(msg, cache)
    else:
        r = u.understand(msg, cache)
    cache = r["cache"]
    pending = r if r["status"] == "ambiguous" else None
    print(f"intent={r['intent']}  status={r['status']}  source={r['source']}  "
          f"follow_up={r['follow_up']}  out_of_scope={r['out_of_scope']}")
    print(f"entities={r['labels']}")
    if r["clarification"]:
        print("ASSISTANT ASKS:", r["clarification"])
