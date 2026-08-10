"""
Evaluation dataset for retrieval quality.

Every question below was written against the ACTUAL extracted text of the
one PDF present in this project (data/How artificial intelligence is
transforming the world _ Brookings.pdf), verified page-by-page via
services.pdf_extraction.extract_pdf_pages before being added here. The
previous version of this file referenced three PDFs
(ArtificialIntelligenceWhatisit-RiturajMahato.pdf, Introduction-to-Research.pdf,
The-Rise-of-Deep-Learning.pdf) that do not exist anywhere in this project,
so the evaluator could never have actually run against them.

To evaluate: index the Brookings PDF through the app (or
scripts/rebuild_index.py if chunks already exist), then run
    python -m evaluation.evaluator --output evaluation/report.json
"""

from __future__ import annotations

SOURCE_PDF = "How artificial intelligence is transforming the world _ Brookings.pdf"

EVALUATION_DATASET: list[dict] = [
    {
        "question": "What is artificial intelligence according to this report?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [1],
        "answerable": True,
    },
    {
        "question": "What does the report recommend regarding government funding for AI research?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [2],
        "answerable": True,
    },
    {
        "question": "How do semi-autonomous vehicles adapt to changing road conditions?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [3],
        "answerable": True,
    },
    {
        "question": "How much did investment in financial AI grow between 2013 and 2014?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [4],
        "answerable": True,
    },
    {
        "question": "What is hyperwar?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [5],
        "answerable": True,
    },
    {
        "question": "How does deep learning help identify cancerous lymph nodes?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [6],
        "answerable": True,
    },
    {
        "question": "How has China used AI-powered surveillance and the 'police cloud'?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [7],
        "answerable": True,
    },
    {
        "question": "What happened with Uber's autonomous vehicle in Arizona in 2018?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [8],
        "answerable": True,
    },
    {
        "question": "What racial bias concerns have been raised about Airbnb's platform?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [10],
        "answerable": True,
    },
    {
        "question": "What rights does the GDPR give people regarding algorithmic decisions?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [11],
        "answerable": True,
    },
    {
        "question": "What does the report recommend for improving data access policy in the US?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [12, 13],
        "answerable": True,
    },
    {
        "question": "What is IBM's Teacher Advisor program?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [14],
        "answerable": True,
    },
    {
        "question": "What action did the New York City Council take on algorithmic accountability?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [15],
        "answerable": True,
    },
    {
        "question": "What ethical guidelines does the IEEE Global Initiative propose for AI systems?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [17],
        "answerable": True,
    },
    {
        "question": "Which sectors does the report conclude have already seen significant AI deployment?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [18],
        "answerable": True,
    },
    {
        "question": "What financial and healthcare applications of AI does the report describe?",
        "expected_source": SOURCE_PDF,
        "expected_pages": [4, 6],
        "answerable": True,
    },
    {
        "question": "What is the recipe for chocolate chip cookies?",
        "expected_source": None,
        "expected_pages": [],
        "answerable": False,
    },
    {
        "question": "Who won the Super Bowl in 2024?",
        "expected_source": None,
        "expected_pages": [],
        "answerable": False,
    },
]