# AI Research Paper RAG Chatbot

Production-oriented Retrieval-Augmented Generation chatbot for research PDFs.

## Features

- Robust PDF validation, extraction, and cleaning
- Semantic chunking with size control
- Dense FAISS retrieval + BM25 lexical retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Context compression and deduplication
- Grounded Groq generation with source/page citations
- Evidence guard to avoid unsupported answers
- Retrieval evaluation framework
- Atomic storage writes, file locking, and index/metadata validation

## Architecture

```text
Upload PDF -> extraction -> chunking -> embeddings -> FAISS + metadata + BM25
Question -> hybrid retrieval -> reranking -> compression -> grounded LLM -> answer + sources
```

## Clean Start

A fresh clone should not contain generated indexes, uploaded PDFs, or secrets:

```bash
git clone <repo-url>
cd rag-chatbot
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set `GROQ_API_KEY` in `.env`.

The following paths are generated at runtime and are excluded from git/docker builds:

- `vectorstore/` — FAISS index
- `metadata/` — chunk metadata, document registry, BM25 index
- `data/` — optional local PDF uploads
- `.env` — local secrets

To reset to a clean state on an existing machine:

```bash
rmdir /s /q vectorstore metadata
del .env
copy .env.example .env
```

Then set a fresh `GROQ_API_KEY` and re-upload PDFs.

Security note: if a Groq API key was ever committed or shared, rotate it in the Groq dashboard before deploying.

## Run Locally

```bash
streamlit run app.py
```

The app validates `GROQ_API_KEY` and warms up retrieval models before accepting input.

## Rebuild Index

If chunk metadata exists but the FAISS index is missing, corrupted, or incompatible:

```bash
python scripts/rebuild_index.py
```

This rebuilds vectors from `metadata/chunks.pkl` and refreshes the persisted BM25 index.

Important:

- Rebuilding from chunks does **not** re-extract PDFs.
- After changing extraction/chunking/embedding logic, re-upload PDFs or rebuild the index.

## Run Tests

```bash
python -m unittest discover -v
python -m pip check
```

## Run Evaluation

Index your PDFs first, then:

```bash
python -m evaluation.evaluator --output evaluation/report.json
```

The evaluation dataset lives in `evaluation/dataset.py` and expects the listed PDF filenames/pages to be indexed.

## Docker

```bash
docker build -t rag-chatbot .
docker run -p 8501:8501 --env-file .env rag-chatbot
```

Models are downloaded during the Docker build, not on the first user query.

## Environment Variables

- `GROQ_API_KEY` (required) — Groq API key for answer generation
- `DEBUG_MODE` (optional, default `false`) — show retrieval scores and pipeline timings
- `HF_HUB_DOWNLOAD_TIMEOUT` (optional, default `120`) — Hugging Face download timeout in seconds
- `HF_HUB_ETAG_TIMEOUT` (optional, default `30`) — Hugging Face etag timeout in seconds

## Known Limitations

- No OCR for scanned PDFs
- Pickle metadata is not encrypted at rest
- Evaluation requires locally indexed PDFs matching the dataset filenames
- No FastAPI layer yet; n8n integration should call future `/ingest`, `/query`, `/health` endpoints

## Future n8n Integration

Recommended external API surface:

- `POST /ingest`
- `POST /query`
- `GET /health`

The Python app remains the core RAG engine; n8n should orchestrate around it.

## Project Structure

```text
app.py
config.py
services/
  pdf_extraction.py
  semantic_chunker.py
  embeddings.py
  ingestion.py
  retriever.py
  bm25_retriever.py
  hybrid_retriever.py
  reranker.py
  context_compressor.py
  evidence_guard.py
  query_pipeline.py
  generator.py
  startup.py
utils/storage.py
evaluation/
scripts/rebuild_index.py
tests/
```
