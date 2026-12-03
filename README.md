# ECE Grounded Study Assistant

A small document-grounded assistant for Electronics and Communication Engineering (ECE) study notes.

## Features
- PDF/TXT loading, text chunking and embeddings (`all-MiniLM-L6-v2`).
- Semantic retrieval with source filename, chunk number, and similarity score.
- Guardrails for off-topic and unsafe requests.
- Evaluation set with 15 test questions and scored CSV output.
- Token usage estimates saved to `results/token_usage.csv`.
- No paid LLM API is used. The embedding model runs locally; API cost is recorded as $0.00. Hardware/compute cost is not estimated.

## Run in Google Colab
1. Upload/extract this project folder into Colab, or upload `rag_engine.py`, `guardrails.py`, `token_tracker.py`, `app.py`, `evaluation.py`, and the `data/` folder.
2. Install: `!pip install -q -r requirements.txt`
3. Build the index and ask questions through the Streamlit app, or test the engine in notebook cells.
4. Run evaluation: `!python evaluation.py` after placing study files in `data/`.
5. The script writes `results/evaluation_results.csv`.

## Run on a computer
```bash
pip install -r requirements.txt
streamlit run app.py
```
Upload PDF/TXT files in the sidebar and click **Process documents**.

## Evaluation
The evaluation script checks 10 ECE questions, one not-in-document question, two off-topic questions and two unsafe questions. It reports a pass count and percentage and writes per-question scores to `results/evaluation_results.csv`. The baseline uses keyword matching for a transparent, simple score; manually inspect and refine the dataset for your own notes.

## Token/cost measurement
The token tracker uses the loaded model tokenizer to estimate question and retrieved-context tokens. Because the project uses local Sentence Transformers embeddings and no paid LLM API, API cost is $0.00. This does not estimate electricity, device, or cloud-compute charges.

## Guardrail limitations
The scope filter is a simple keyword-based baseline, not a complete safety classifier. It may reject some valid questions or miss unusual phrasing. Review and improve `guardrails.py` before real-world use.

## Project flow
Upload documents -> extract text -> chunk -> embed -> guardrail check -> retrieve passages -> show answer and source -> log token usage.
