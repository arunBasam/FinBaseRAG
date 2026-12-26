# FinBase Customer Support Assistant (RAG)

Answers questions from six FinBase policy documents, shows its sources, and says
when the information is not available. No API of its own is exposed.

## Architecture
```mermaid
flowchart LR
  A[PDFs] --> B[ingest.py: clean and chunk] --> C[chunks.jsonl]
  C --> D[BM25]
  C --> E[bge-small + ChromaDB]
  Q[Question + history] --> R[Query rewriting: gpt-oss-20b] --> D & E
  D & E --> F[Rank fusion: 8 + up to 4] --> G[gpt-oss-120b on Groq] --> H[Answer + sources]
```

## Setup (Python 3.10+)
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then add your Groq key
python ingest.py
streamlit run app.py
```
Tests: `pip install -r requirements-dev.txt` then `pytest`.
Docker: `docker build -t finbase .` then `docker run -p 8501:8501 --env-file .env finbase`.

| Variable | Required | Purpose |
|---|---|---|
| `LLM_PROVIDER` | no | `groq` (default) or `gemini` |
| `GROQ_API_KEY` | for Groq | Groq API key |
| `GEMINI_API_KEY` | for Gemini | Google AI Studio key |
| `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL` | no | Gemini model names |
| `GROQ_MODEL` | no | Answer model |
| `GROQ_FALLBACK_MODEL` | no | Used for query rewriting and when rate limited |

## Design choices
- **Chunking:** by section; table rows repeat column names; related rows also get a focused chunk; one FAQ per chunk.
- **Cleaning:** restores the rupee symbol, removes 540 duplicate FAQs, ranks templated sections lower.
- **Embeddings and store:** `BAAI/bge-small-en-v1.5` (runs on CPU) in ChromaDB.
- **Hallucination controls:** context-only prompt, temperature 0, fixed "not found" reply,
  citations built from metadata, misprinted amounts flagged.

## Evaluation
`python evaluate.py` (retrieval), `eval_answers.py` and `eval_user.py` (end to end).

Retrieval, 21 questions, without query rewriting:

| Mode | Hit@5 | MRR@10 | Hit@5 (no FAQ) | MRR@10 (no FAQ) |
|---|---|---|---|---|
| BM25 | 0.81 | 0.70 | 0.86 | 0.69 |
| Dense | 1.00 | 1.00 | 0.90 | 0.88 |
| Hybrid | 1.00 | 1.00 | 0.90 | 0.86 |

Experiments on 15 further questions (files in `results/`):

| Version | Correctness | Section citation | Groundedness | Refusals |
|---|---|---|---|---|
| 1. Baseline | 0.83 | 0.67 | 0.83 | 3/3 |
| 2. Query rewriting, FAQ limit | 0.67 | 0.83 | 1.00 | 3/3 |
| 3. Rewriting only adds results (current) | to be measured | | | |

A reranker and a larger top-k did not recover the missing late-fee table; rewriting did.
These questions were used for tuning, so later scores on them are optimistic.

## Limitations
- Small test sets; correctness is keyword-based and groundedness is LLM-judged.
- Broad multi-topic questions can miss a section (for example, repayment terms).
- Rewriting adds a second model call; the free Groq tier has a low daily request limit.
- Some FAQs cite wrong section numbers, and one fee is misprinted in the source.