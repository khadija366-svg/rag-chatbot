import hashlib
import logging

import streamlit as st

import config
from services.ingestion import ingest_pdf
from services.query_pipeline import run_query
from services.startup import validate_groq_api_key, warm_up_models
from utils.storage import StorageConsistencyError, StorageError, load_index_and_chunks, load_documents
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SOURCE_EXCERPT_CHARS = 240


def _friendly_storage_error(exc: Exception) -> str:
    if isinstance(exc, StorageConsistencyError):
        return config.USER_FRIENDLY_ERRORS["storage_consistency"]
    return config.USER_FRIENDLY_ERRORS["storage"]


def _source_excerpt(text: str, max_chars: int = SOURCE_EXCERPT_CHARS) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def _escape_dollars(text: str) -> str:
    """Prevent Streamlit from misreading '$...$' in real text as LaTeX math."""
    return str(text).replace("$", "\\$")


if "startup_checked" not in st.session_state:
    try:
        validate_groq_api_key()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()
    st.session_state.startup_checked = True

if "models_ready" not in st.session_state:
    with st.spinner("Warming up models..."):
        try:
            warm_up_models()
        except Exception:
            logger.exception("Model warm-up failed")
            st.error(
                "The app could not load its retrieval models. "
                "Check your network connection and try restarting."
            )
            st.stop()
    st.session_state.models_ready = True

if "uploaded_hash" not in st.session_state:
    st.session_state.uploaded_hash = None

st.title("AI Research Paper Chatbot")

documents = load_documents()
chunks_count = 0
index_count = 0
try:
    index, chunks = load_index_and_chunks()
    chunks_count = len(chunks)
    index_count = 0 if index is None else index.ntotal
except (StorageError, StorageConsistencyError) as exc:
    logger.exception("Failed to load index at startup")
    st.error(_friendly_storage_error(exc))
    st.info("Run `python scripts/rebuild_index.py` after fixing or clearing metadata.")
    index, chunks = None, []

with st.sidebar:
    if config.DEBUG_MODE:
        st.subheader("Index Status")
        st.write(f"Documents: {len(documents)}")
        st.write(f"Chunks: {chunks_count}")
        st.write(f"Vectors: {index_count}")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file is not None:
    st.write(f"File: {uploaded_file.name}")
    st.write(f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB")

    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    documents = load_documents()

    if st.session_state.uploaded_hash == file_hash:
        pass
    elif file_hash in documents:
        st.session_state.uploaded_hash = file_hash
        st.info("PDF already processed. You can ask questions.")
    else:
        with st.spinner("Processing PDF..."):
            success, message = ingest_pdf(uploaded_file, file_hash)
        if success:
            st.session_state.uploaded_hash = file_hash
            st.success(message)
            try:
                index, chunks = load_index_and_chunks()
                if config.DEBUG_MODE:
                    st.write(f"Indexed chunks: {len(chunks)}")
            except (StorageError, StorageConsistencyError) as exc:
                logger.exception("Failed to reload index after ingestion")
                st.error(_friendly_storage_error(exc))
        else:
            st.error(message)

question = st.text_input("Ask something about the document")

if question:
    cleaned = " ".join(question.split())
    if not cleaned:
        st.warning("Please enter a question.")
        st.stop()
    if len(cleaned) > config.MAX_QUERY_LENGTH:
        st.warning(
            f"Question is too long. Maximum length is {config.MAX_QUERY_LENGTH} characters."
        )
        st.stop()

    with st.spinner("Thinking..."):
        try:
            index, chunks = load_index_and_chunks()
        except (StorageError, StorageConsistencyError) as exc:
            logger.exception("Failed to load index for query")
            st.error(_friendly_storage_error(exc))
            st.stop()

        if index is None or not chunks:
            st.warning("Please upload a PDF first.")
            st.stop()

        try:
            result = run_query(cleaned, index, chunks)
        except ValueError as exc:
            st.warning(str(exc))
            st.stop()
        except RuntimeError:
            logger.exception("Query generation failed")
            st.error(config.USER_FRIENDLY_ERRORS["query"])
            st.stop()
        except Exception:
            logger.exception("Unexpected query failure")
            st.error(config.USER_FRIENDLY_ERRORS["query"])
            st.stop()

    st.subheader("Answer")
    st.write(_escape_dollars(result.answer))
    st.caption(f"{result.source_count} sources used.")

    st.subheader("Sources")
    if not result.sources:
        st.write("No supporting passages were retrieved.")
    else:
        for index_number, doc in enumerate(result.sources, start=1):
            source = doc.get("source", "Unknown")
            page = doc.get("page", "Unknown")
            excerpt = _escape_dollars(_source_excerpt(doc.get("text", "")))
            st.markdown(
                f"**{index_number}. {source}** (page {page})  \n"
                f"{excerpt}"
            )

            if config.DEBUG_MODE:
                with st.expander("View full retrieved text"):
                    st.text(doc.get("text", ""))

                with st.expander("Retrieval Details"):
                    details = {
                        key: doc[key]
                        for key in (
                            "dense_score",
                            "bm25_score",
                            "fusion_score",
                            "rerank_score",
                            "dense_rank",
                            "bm25_rank",
                            "chunk_id",
                        )
                        if key in doc
                    }
                    if details:
                        st.json(details)
                    else:
                        st.write("No debug scores available.")

    if config.DEBUG_MODE:
        st.caption(
            f"[debug] {result.candidate_count} candidates considered, "
            f"{result.source_count} sources used."
        )
        if result.timings_ms:
            with st.expander("Pipeline Timings (ms)"):
                st.json(result.timings_ms)