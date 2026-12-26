# FinBase Customer Support Assistant (RAG)

**Live app:** https://finbaserag-k6qsekapp8b6deeksmxnnfy.streamlit.app

Answers questions from six FinBase policy documents, shows its sources, and says
when the information is not available. No API of its own is exposed.

## Architecture
```mermaid
flowchart LR
  A[PDFs] --> B[ingest.py: clean and chunk] --> C[chunks.jsonl]
  C --> D[BM25]
  C --> E[bge-small + ChromaDB]
  Q[Question + history] --> R[Query rewriting: small LLM] --> D & E
  D & E --> F[Rank fusion: 8 + up to 4] --> G[Gemini or Groq LLM] --> H[Answer + sources]
```

## Setup (Python 3.10+)
```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then add your Gemini or Groq key
python ingest.py
streamlit run app.py
```
Tests: `pip install -r requirements-dev.txt` then `pytest`.
Docker: `docker build -t finbase .` then `docker run -p 8501:8501 --env-file .env finbase`.

| Variable | Required | Purpose |
|---|---|---|
| `LLM_PROVIDER` | for Gemini | `gemini`; the code falls back to `groq` if unset |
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

### Answers: final configuration
`gemini-3.1-flash-lite` for query rewriting and answers.

| Metric | 21 earlier questions | 15 tuning questions |
|---|---|---|
| Correctness (keyword check) | 16/16 | 11/12 |
| Citation accuracy | 16/16 (right document) | 6/12 (right section) |
| Groundedness (LLM judge) | 12/16 | 11/12 |
| Correct refusals | 5/5 | 3/3 |

**Unseen test** (`python eval_unseen.py`, 10 questions never used for tuning): 10/10 on the
keyword check. Manual reading found one incomplete answer (the over-limit fee was left
out of "extra charges").

### What was tried (15 tuning questions, Groq `gpt-oss-120b`, files in `results/`)
| Version | Correctness | Section citation | Groundedness |
|---|---|---|---|
| Baseline | 0.83 | 0.67 | 0.83 |
| Query rewriting with an FAQ limit | 0.67 | 0.83 | 1.00 |
| Rewriting only adds results | 0.75 | 0.67 | 1.00 |

A reranker and a larger top-k did not recover a missing late-fee table; query rewriting did.
The final row above also changes the model and prompt, so it is not a like-for-like comparison.

## Limitations
- Small test sets written for this project; correctness is keyword-based.
- Answers often cite more passages than needed, including loosely related ones.
- Broad multi-topic questions can miss a detail (for example, the EMI debit date).
- One refund answer mixed a general compensation rule with the merchant-payment exception.
- Query rewriting adds a second model call, and free tiers have rate limits.
- Some FAQs cite wrong section numbers, and one fee is misprinted in the source.
- Chats are not saved; "New conversation" or a page refresh clears them.