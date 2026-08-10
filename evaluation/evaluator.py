"""Retrieval evaluation utilities."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Callable

import config
from evaluation.dataset import EVALUATION_DATASET
from services.bm25_retriever import BM25Retriever
from services.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from services.reranker import rerank
from services.retriever import dense_retrieve
from utils.storage import load_index_and_chunks

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _is_hit(result: dict[str, Any], item: dict[str, Any]) -> bool:
    if not item.get("answerable", True):
        return False
    expected_source = item.get("expected_source")
    expected_pages = set(item.get("expected_pages") or [])
    if expected_source and result.get("source") != expected_source:
        return False
    if expected_pages and int(result.get("page", -1)) not in expected_pages:
        return False
    return True


def _metrics_at_k(results: list[dict[str, Any]], item: dict[str, Any], k: int) -> dict[str, float]:
    top = results[:k]
    hits = [1.0 if _is_hit(result, item) else 0.0 for result in top]
    hit_rate = 1.0 if any(hits) else 0.0
    precision = sum(hits) / max(len(top), 1)
    return {"hit": hit_rate, "precision": precision}


def evaluate_strategy(
    strategy_name: str,
    retrieve_fn: Callable[[str], list[dict[str, Any]]],
    dataset: list[dict] | None = None,
) -> dict[str, Any]:
    dataset = dataset or EVALUATION_DATASET
    ks = (1, 3, 5, 8)
    aggregate = {f"hit@{k}": 0.0 for k in ks}
    aggregate.update({f"precision@{k}": 0.0 for k in ks})
    answerable_count = 0
    mrr_total = 0.0

    for item in dataset:
        if not item.get("answerable", True):
            continue
        answerable_count += 1
        results = retrieve_fn(item["question"])
        for k in ks:
            metrics = _metrics_at_k(results, item, k)
            aggregate[f"hit@{k}"] += metrics["hit"]
            aggregate[f"precision@{k}"] += metrics["precision"]

        reciprocal_rank = 0.0
        for rank, result in enumerate(results, start=1):
            if _is_hit(result, item):
                reciprocal_rank = 1.0 / rank
                break
        mrr_total += reciprocal_rank

    if answerable_count == 0:
        return {"strategy": strategy_name, "error": "No answerable evaluation items."}

    report = {"strategy": strategy_name, "questions": answerable_count, "mrr": mrr_total / answerable_count}
    for k in ks:
        report[f"hit@{k}"] = aggregate[f"hit@{k}"] / answerable_count
        report[f"precision@{k}"] = aggregate[f"precision@{k}"] / answerable_count
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval strategies.")
    parser.add_argument(
        "--output",
        default="evaluation/report.json",
        help="Path to write JSON evaluation report.",
    )
    args = parser.parse_args()

    index, chunks = load_index_and_chunks()
    if index is None or not chunks:
        raise SystemExit(
            "No indexed data found. Upload PDFs and rebuild the index before evaluation."
        )

    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever()

    def dense_only(question: str) -> list[dict[str, Any]]:
        return dense_retrieve(question, index, chunks, top_k=config.RERANK_TOP_K)

    def hybrid_only(question: str) -> list[dict[str, Any]]:
        return hybrid.retrieve(question, index, chunks, bm25=bm25)

    def hybrid_rerank(question: str) -> list[dict[str, Any]]:
        candidates = hybrid.retrieve(question, index, chunks, bm25=bm25)
        return rerank(question, candidates, top_k=config.RERANK_TOP_K)

    reports = [
        evaluate_strategy("dense_only", dense_only),
        evaluate_strategy("hybrid_rrf", hybrid_only),
        evaluate_strategy("hybrid_rerank", hybrid_rerank),
    ]

    print(json.dumps(reports, indent=2))
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(reports, handle, indent=2)
    logger.info("Wrote evaluation report to %s", args.output)


if __name__ == "__main__":
    main()
