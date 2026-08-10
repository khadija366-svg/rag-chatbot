"""Print chunk statistics from stored metadata."""

from __future__ import annotations

import argparse
import statistics

from utils.storage import load_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Print chunk statistics.")
    parser.parse_args()

    chunks = load_chunks()
    if not chunks:
        print("No chunks found.")
        return

    lengths = [len(str(chunk.get("text", ""))) for chunk in chunks]
    sources = {chunk.get("source") for chunk in chunks}

    print(f"Documents: {len(sources)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Min chunk chars: {min(lengths)}")
    print(f"Max chunk chars: {max(lengths)}")
    print(f"Average chunk chars: {statistics.mean(lengths):.1f}")
    print(f"Median chunk chars: {statistics.median(lengths):.1f}")


if __name__ == "__main__":
    main()
