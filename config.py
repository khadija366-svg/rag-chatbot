"""Central configuration for the RAG pipeline."""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

MIN_CHUNK_CHARS = 150
MAX_CHUNK_CHARS = 1500
SEMANTIC_BREAKPOINT_THRESHOLD_TYPE = "percentile"
SEMANTIC_BREAKPOINT_THRESHOLD_AMOUNT = 90

DENSE_TOP_K = 20
BM25_TOP_K = 20
FINAL_CANDIDATE_K = 30
RERANK_TOP_K = 8
RRF_K = 60

# ms-marco-MiniLM-L-6-v2 outputs raw logits (typically -10 to +10). A low
# threshold keeps marginally relevant passages while blocking clearly bad matches.
MIN_RERANK_SCORE = -2.5
MIN_SENTENCE_RELEVANCE = 0.25

MAX_CONTEXT_CHARS = 6000
MAX_QUERY_LENGTH = 1000

GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_MAX_TOKENS = 1024
GROQ_REQUEST_TIMEOUT = 60.0
GROQ_MAX_RETRIES = 2
GROQ_RETRY_BACKOFF_SECONDS = 1.0

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
HF_HUB_DOWNLOAD_TIMEOUT = int(os.getenv("HF_HUB_DOWNLOAD_TIMEOUT", "120"))
HF_HUB_ETAG_TIMEOUT = int(os.getenv("HF_HUB_ETAG_TIMEOUT", "30"))

FAISS_PATH = "vectorstore/faiss_index.bin"
CHUNKS_PATH = "metadata/chunks.pkl"
DOCUMENTS_PATH = "metadata/documents.pkl"
BM25_PATH = "metadata/bm25.pkl"
STORAGE_LOCK_PATH = "metadata/.storage.lock"

DEBUG_MODE = os.getenv("DEBUG_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}

NOT_FOUND_MESSAGE = "I couldn't find this information in the uploaded documents."

USER_FRIENDLY_ERRORS = {
    "storage": "The document index is unavailable right now. Try uploading your PDF again.",
    "storage_consistency": (
        "The saved index looks inconsistent. Delete vectorstore/ and metadata/, "
        "then re-upload your PDFs."
    ),
    "query": "Something went wrong while answering your question. Please try again.",
    "ingestion": "We couldn't process that PDF. Try a different file or check that it contains selectable text.",
}
