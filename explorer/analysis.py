# SPDX-FileCopyrightText: 2026 Omar Kella
# SPDX-License-Identifier: MIT

"""Text analysis used by the dashboard: search, keyword counts and term comparison."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

from explorer.data import ACADEMIC_STOP_WORDS

STOP_WORDS = sorted(ENGLISH_STOP_WORDS | ACADEMIC_STOP_WORDS)
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b"


def paper_texts(df: pd.DataFrame) -> list[str]:
    return (df["title"] + ". " + df["abstract"]).tolist()


@dataclass
class SearchIndex:
    vectorizer: TfidfVectorizer
    matrix: object  # scipy sparse matrix, rows aligned with paper_ids
    paper_ids: np.ndarray


def build_search_index(df: pd.DataFrame) -> SearchIndex:
    vectorizer = TfidfVectorizer(
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        min_df=2 if len(df) > 50 else 1,
        max_features=200_000,
        sublinear_tf=True,
        token_pattern=TOKEN_PATTERN,
    )
    matrix = vectorizer.fit_transform(paper_texts(df))
    return SearchIndex(vectorizer, matrix, df["paper_id"].to_numpy())


def search(index: SearchIndex, query: str, k: int = 10, allowed_ids: np.ndarray | None = None) -> pd.DataFrame:
    """Top-k papers by cosine similarity to the query (TF-IDF vectors are L2-normalised).

    `allowed_ids` limits the search to these papers, before the k best are picked.
    """
    query = query.strip()
    if not query:
        return pd.DataFrame(columns=["paper_id", "score"])
    scores = (index.matrix @ index.vectorizer.transform([query]).T).toarray().ravel()
    if allowed_ids is not None:
        scores = np.where(np.isin(index.paper_ids, allowed_ids), scores, 0)
    top = np.argsort(scores)[::-1][:k]
    top = top[scores[top] > 0]
    return pd.DataFrame({"paper_id": index.paper_ids[top], "score": scores[top].round(4)})


def top_terms(texts: list[str], n: int = 20, ngram: tuple[int, int] = (1, 1)) -> pd.DataFrame:
    """Most frequent words (or bigrams) and the number of papers that contain them."""
    if not texts:
        return pd.DataFrame(columns=["term", "papers"])
    vectorizer = CountVectorizer(
        stop_words=STOP_WORDS, ngram_range=ngram, binary=True, token_pattern=TOKEN_PATTERN
    )
    try:
        counts = vectorizer.fit_transform(texts)
    except ValueError:  # only stop words left
        return pd.DataFrame(columns=["term", "papers"])
    totals = np.asarray(counts.sum(axis=0)).ravel()
    order = totals.argsort()[::-1][:n]
    terms = vectorizer.get_feature_names_out()[order]
    return pd.DataFrame({"term": terms, "papers": totals[order].astype(int)})


def term_share(texts: list[str], terms: list[str]) -> pd.DataFrame:
    """Share of papers mentioning each term (case-insensitive, whole words)."""
    rows = []
    total = max(len(texts), 1)
    for term in dict.fromkeys(t.strip().lower() for t in terms if t.strip()):
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        hits = sum(1 for text in texts if pattern.search(text))
        rows.append({"term": term, "papers": hits, "share": round(100 * hits / total, 2)})
    return pd.DataFrame(rows, columns=["term", "papers", "share"])


def arxiv_search_url(title: str) -> str:
    return f"https://arxiv.org/search/?query={quote_plus(title)}&searchtype=title"
