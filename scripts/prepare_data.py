# SPDX-FileCopyrightText: 2026 Omar Kella
# SPDX-License-Identifier: MIT

"""Download the ML-ArXiv-Papers dataset and build the files the dashboard reads.

Usage (from the project root):
    python -m scripts.prepare_data                # full dataset -> data/papers.parquet
    python -m scripts.prepare_data --sample 3000  # small sample -> data/sample/
    python -m scripts.prepare_data --csv path/to/ML-Arxiv-Papers.csv
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from explorer import data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, help="use a local copy of the CSV instead of downloading it")
    parser.add_argument("--sample", type=int, default=0, help="keep a random sample of N papers (writes data/sample/)")
    parser.add_argument("--topics", type=int, default=12, help="number of topics (default 12)")
    args = parser.parse_args()

    start = time.perf_counter()
    if args.sample and data.PROCESSED_PATH.exists() and not args.csv:
        # Sample the full prepared dataset so the sample keeps the same topics.
        full = pd.read_parquet(data.PROCESSED_PATH)
        sample = full.sample(n=min(args.sample, len(full)), random_state=42).sort_values("paper_id")
        sample = sample.reset_index(drop=True).assign(paper_id=lambda d: range(len(d)))
        data.save(sample, data.load_topics(data.TOPICS_PATH), data.SAMPLE_PATH, data.SAMPLE_TOPICS_PATH)
        print(f"Wrote {len(sample):,} papers to {data.SAMPLE_PATH} (topics of the full dataset).")
        return

    csv_path = args.csv or data.download_dataset()
    print(f"Reading {csv_path} ...")
    papers = data.clean_papers(pd.read_csv(csv_path))
    if args.sample:
        papers = papers.sample(n=min(args.sample, len(papers)), random_state=42)
        papers = papers.reset_index(drop=True).assign(paper_id=lambda d: range(len(d)))
    print(f"{len(papers):,} papers after cleaning; scoring tone and learning {args.topics} topics ...")

    enriched, topics = data.enrich_papers(papers, n_topics=args.topics)
    if args.sample:
        data.save(enriched, topics, data.SAMPLE_PATH, data.SAMPLE_TOPICS_PATH)
        target = data.SAMPLE_PATH
    else:
        data.save(enriched, topics, data.PROCESSED_PATH, data.TOPICS_PATH)
        target = data.PROCESSED_PATH

    print(f"Wrote {target} in {time.perf_counter() - start:.0f}s. Topics:")
    for topic in topics:
        count = int((enriched["topic_id"] == topic.id).sum())
        print(f"  {topic.id:>2}  {topic.label:<45} {count:>7,} papers")


if __name__ == "__main__":
    main()
