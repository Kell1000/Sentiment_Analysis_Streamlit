# SPDX-FileCopyrightText: 2026 Omar Kella
# SPDX-License-Identifier: MIT

"""Download, clean and enrich the ML-ArXiv-Papers dataset.

Pipeline: raw CSV (title, abstract) -> cleaned table -> enriched table with
abstract length, tone (VADER sentiment) and an NMF topic for every paper.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Pinned revision of the dataset, so every run uses exactly the same data.
DATASET_URL = (
    "https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers/resolve/"
    "ac1e7e1b8b8c955793f549c8f9aa2b019090636c/ML-Arxiv-Papers.csv"
)
RAW_PATH = DATA_DIR / "ML-Arxiv-Papers.csv"
PROCESSED_PATH = DATA_DIR / "papers.parquet"
TOPICS_PATH = DATA_DIR / "topics.json"
SAMPLE_PATH = DATA_DIR / "sample" / "papers.parquet"
SAMPLE_TOPICS_PATH = DATA_DIR / "sample" / "topics.json"

TONE_THRESHOLD = 0.05  # standard VADER cut-off for positive / negative

# Words that appear in almost every abstract and say nothing about the topic.
ACADEMIC_STOP_WORDS = {
    "paper", "propose", "proposed", "proposes", "method", "methods", "approach",
    "approaches", "result", "results", "show", "shows", "using", "use", "used",
    "based", "new", "novel", "present", "work", "problem", "problems", "study",
    "demonstrate", "performance", "state", "art", "existing", "different",
    "experiments", "experimental", "however", "also", "two", "one", "well",
    "framework", "provide", "via", "able", "achieve",
}


@dataclass
class Topic:
    id: int
    label: str
    terms: list[str]
    weights: list[float]


def download_dataset(url: str = DATASET_URL, path: Path = RAW_PATH) -> Path:
    """Download the raw CSV once (about 130 MB)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return path
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    tmp.replace(path)
    return path


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def clean_papers(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep title and abstract, normalise whitespace, drop empty rows and duplicates."""
    missing = {"title", "abstract"} - set(raw.columns)
    if missing:
        raise ValueError(f"dataset is missing columns: {sorted(missing)}")
    df = raw[["title", "abstract"]].dropna().copy()
    df["title"] = df["title"].map(_normalise)
    df["abstract"] = df["abstract"].map(_normalise)
    df = df[(df["title"] != "") & (df["abstract"] != "")]
    df = df.drop_duplicates(subset=["title", "abstract"]).reset_index(drop=True)
    df.insert(0, "paper_id", np.arange(len(df)))
    return df


def tone_label(score: float, threshold: float = TONE_THRESHOLD) -> str:
    if score >= threshold:
        return "positive"
    if score <= -threshold:
        return "negative"
    return "neutral"


def add_tone(df: pd.DataFrame) -> pd.DataFrame:
    """VADER compound score of each abstract (-1 very negative ... +1 very positive)."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    out = df.copy()
    out["tone_score"] = [round(analyzer.polarity_scores(t)["compound"], 4) for t in out["abstract"]]
    out["tone"] = out["tone_score"].map(tone_label)
    return out


def topic_label(terms: list[str], size: int = 3) -> str:
    """First `size` distinct terms, skipping plural/singular repeats (graph, graphs)."""
    picked: list[str] = []
    seen: set[str] = set()
    for term in terms:
        key = term.lower().removesuffix("s")
        if key in seen:
            continue
        seen.add(key)
        picked.append(term)
        if len(picked) == size:
            break
    return " · ".join(picked)


def add_topics(df: pd.DataFrame, n_topics: int = 12, random_state: int = 42) -> tuple[pd.DataFrame, list[Topic]]:
    """Assign each paper to one of `n_topics` NMF topics learned from TF-IDF of title + abstract."""
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

    texts = (df["title"] + ". " + df["abstract"]).tolist()
    vectorizer = TfidfVectorizer(
        stop_words=sorted(ENGLISH_STOP_WORDS | ACADEMIC_STOP_WORDS),
        max_features=20000,
        min_df=min(5, max(1, len(texts) // 200)),
        max_df=0.5,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
    )
    matrix = vectorizer.fit_transform(texts)
    model = NMF(n_components=n_topics, init="nndsvda", random_state=random_state, max_iter=800, tol=1e-3)
    doc_topic = model.fit_transform(matrix)
    vocab = np.array(vectorizer.get_feature_names_out())

    topics: list[Topic] = []
    for topic_id, component in enumerate(model.components_):
        top = component.argsort()[::-1][:12]
        terms = vocab[top].tolist()
        weights = [round(float(w), 4) for w in component[top]]
        topics.append(Topic(topic_id, topic_label(terms), terms, weights))

    out = df.copy()
    out["topic_id"] = doc_topic.argmax(axis=1).astype(int)
    out["topic"] = out["topic_id"].map({t.id: t.label for t in topics})
    return out, topics


def enrich_papers(df: pd.DataFrame, n_topics: int = 12) -> tuple[pd.DataFrame, list[Topic]]:
    out = df.copy()
    out["words"] = out["abstract"].str.split().str.len().astype(int)
    out = add_tone(out)
    return add_topics(out, n_topics=n_topics)


def save(df: pd.DataFrame, topics: list[Topic], path: Path, topics_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="zstd")
    topics_path.write_text(json.dumps([t.__dict__ for t in topics], indent=2), encoding="utf-8")


def load_topics(path: Path) -> list[Topic]:
    return [Topic(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def load_papers() -> tuple[pd.DataFrame, list[Topic], bool]:
    """Return (papers, topics, is_sample). Uses the full prepared dataset when present,
    otherwise the small sample shipped with the repository."""
    if PROCESSED_PATH.exists() and TOPICS_PATH.exists():
        return pd.read_parquet(PROCESSED_PATH), load_topics(TOPICS_PATH), False
    return pd.read_parquet(SAMPLE_PATH), load_topics(SAMPLE_TOPICS_PATH), True
