"""
Diagnostic script: prints the FULL, untruncated text of every stored chunk
from a given source PDF + page number. Run this from your project root
(same folder as app.py) with your venv activated:

    python check_chunk.py
"""

from utils.storage import load_index_and_chunks

SOURCE_PREFIX = "15-05-2021"  # matches the Alchemist PDF filename
PAGE = 20

_, chunks = load_index_and_chunks()

matches = [
    c for c in chunks
    if c["source"].startswith(SOURCE_PREFIX) and c["page"] == PAGE
]

if not matches:
    print(f"No chunks found for source starting with '{SOURCE_PREFIX}' on page {PAGE}.")
else:
    for i, c in enumerate(matches):
        print(f"--- chunk {i} (page {PAGE}) ---")
        print(c["text"])
        print()