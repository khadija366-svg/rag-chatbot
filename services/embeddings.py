from __future__ import annotations

import logging
import os

import numpy as np
from sentence_transformers import SentenceTransformer

import config

logger = logging.getLogger(__name__)

MODEL_NAME = config.EMBEDDING_MODEL_NAME


def _configure_hf_hub() -> None:
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", str(config.HF_HUB_DOWNLOAD_TIMEOUT))
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", str(config.HF_HUB_ETAG_TIMEOUT))
    # huggingface_hub reads this module-level constant at download time.
    import huggingface_hub.constants as hf_constants

    hf_constants.HF_HUB_DOWNLOAD_TIMEOUT = config.HF_HUB_DOWNLOAD_TIMEOUT


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize rows so inner product equals cosine similarity."""
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (embeddings / norms).astype("float32")


class SentenceTransformerWrapper:
    """
    Lazily loads the SentenceTransformer model on first use rather than at
    construction time. Call ensure_loaded() at startup to avoid cold-start
    latency on the first query.
    """

    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None

    def ensure_loaded(self) -> SentenceTransformer:
        if self._model is None:
            _configure_hf_hub()
            logger.info("Loading embedding model: %s", MODEL_NAME)
            self._model = SentenceTransformer(MODEL_NAME)
        return self._model

    @property
    def model(self) -> SentenceTransformer:
        return self.ensure_loaded()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return normalize_embeddings(np.asarray(embeddings, dtype="float32")).tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self.model.encode(text, convert_to_numpy=True)
        return normalize_embeddings(np.asarray(embedding, dtype="float32"))[0].tolist()

    def encode(
        self,
        texts: list[str] | str,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
        normalize: bool = True,
    ) -> np.ndarray | list[list[float]]:
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        array = np.asarray(embeddings, dtype="float32")
        if normalize:
            array = normalize_embeddings(array)
        if convert_to_numpy:
            return array
        return array.tolist()


embedding_model = SentenceTransformerWrapper()
