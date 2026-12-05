# LLM layer

Set the key (never commit it):  $env:GROQ_API_KEY="your key"
Needs: pip install groq

## Use in the app
    from llm.prompt import build_prompt
    from llm.client import ask, MODELS
    prompt = build_prompt(question, nlu["intent"], nlu["entities"], result["rows"], result["note"])
    r = ask(model, prompt, result["rows"])

r has: model, answer, latency, input_tokens, output_tokens, error.
- Call only when should_call_llm(...) allows it.
- If r["error"] is set, show "API connection error"; r["answer"] holds the plain rows.
- For prediction explanations use ask(model, explanation_prompt). On failure show only
  the error and the feature values, because there are no rows to read.

## Evaluation (collect_rows.py needs Neo4j running)
    python collect_rows.py
    python run_eval.py            (v1)      python run_eval.py --v2
    python score.py               python score.py llm_results_v2.jsonl
    python run_refusal.py
    python run_explanations.py    python score_explanations.py
    python build_ratings.py       python score_ratings.py
Saved results are reused; delete a result file to rerun it from scratch.