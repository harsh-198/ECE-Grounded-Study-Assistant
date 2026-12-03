"""CSV-based token usage tracker. Local embeddings have no per-token API charge."""
from pathlib import Path
import csv
from datetime import datetime

FIELDS = ["timestamp", "question", "input_tokens_estimate", "context_tokens_estimate",
          "total_tokens_estimate", "api_cost_usd", "note"]

def log_usage(question, engine, result, output_path="results/token_usage.csv"):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    q_tokens = engine.token_count(question)
    context_tokens = sum(engine.token_count(p["text"]) for p in result.get("passages", []))
    total = q_tokens + context_tokens
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "question": question,
            "input_tokens_estimate": q_tokens,
            "context_tokens_estimate": context_tokens,
            "total_tokens_estimate": total,
            "api_cost_usd": "0.00",
            "note": "Local SentenceTransformer inference; no paid LLM API used."
        })
    return {"question_tokens": q_tokens, "context_tokens": context_tokens, "total_tokens": total}
