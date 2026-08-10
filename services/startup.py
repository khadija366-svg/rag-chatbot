"""Application startup validation and model warm-up."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

import config

logger = logging.getLogger(__name__)



def validate_groq_api_key() -> None:
    """Fail fast if the Groq API key is missing or still a placeholder."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    placeholder_values = {
        "",
        "your_groq_api_key_here",
        "changeme",
        "replace_me",
    }

    if not api_key or api_key.lower() in placeholder_values:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Copy .env.example to .env "
            "and set a valid Groq API key before starting the app."
        )


def warm_up_models() -> None:
    """Load embedding and reranker models before serving queries."""
    from services.embeddings import embedding_model
    from services.reranker import get_reranker

    logger.info("Warming up embedding model: %s", config.EMBEDDING_MODEL_NAME)
    embedding_model.ensure_loaded()
    logger.info("Warming up reranker model: %s", config.RERANKER_MODEL)
    get_reranker()
    logger.info("Model warm-up complete")
