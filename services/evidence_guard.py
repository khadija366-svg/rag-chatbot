"""Evidence sufficiency checks before LLM generation."""

from __future__ import annotations

from typing import Any

import config


def has_sufficient_evidence(documents: list[dict[str, Any]]) -> bool:
    if not documents:
        return False

    top_score = max(float(doc.get("rerank_score", -999.0)) for doc in documents)
    return top_score >= config.MIN_RERANK_SCORE
