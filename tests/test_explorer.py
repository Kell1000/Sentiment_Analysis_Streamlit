# SPDX-FileCopyrightText: 2026 Omar Kella
# SPDX-License-Identifier: MIT

import pandas as pd
import pytest

from explorer import analysis, data

ABSTRACTS = [
    ("Graph neural networks for molecules", "We train graph neural networks on molecular graphs and improve accuracy."),
    ("Transformers for translation", "A transformer language model outperforms recurrent baselines on translation."),
    ("Robust reinforcement learning", "Reinforcement learning agents fail under noise; we study this limitation."),
    ("Convolutional image segmentation", "A convolutional network for image segmentation, strong results."),
    ("Graph attention for citation networks", "Attention over graph nodes improves node classification on citations."),
    ("Language model pretraining", "Pretraining large language models with transformers improves transfer."),
]


@pytest.fixture
def papers() -> pd.DataFrame:
    raw = pd.DataFrame(ABSTRACTS, columns=["title", "abstract"])
    raw.insert(0, "Unnamed: 0", range(len(raw)))  # extra index column, as in the Hugging Face CSV
    return data.clean_papers(raw)


def test_clean_papers_normalises_and_deduplicates():
    raw = pd.DataFrame(
        {
            "title": ["  A  title\n", "A title", None, "Other"],
            "abstract": ["Some\n abstract  text", "Some abstract text", "x", "   "],
        }
    )
    clean = data.clean_papers(raw)
    assert clean["title"].tolist() == ["A title"]
    assert clean["abstract"].tolist() == ["Some abstract text"]
    assert clean["paper_id"].tolist() == [0]


def test_clean_papers_requires_title_and_abstract():
    with pytest.raises(ValueError):
        data.clean_papers(pd.DataFrame({"title": ["x"]}))


@pytest.mark.parametrize("score, label", [(0.6, "positive"), (0.05, "positive"), (0.0, "neutral"),
                                          (-0.049, "neutral"), (-0.3, "negative")])
def test_tone_label(score, label):
    assert data.tone_label(score) == label


def test_topic_label_skips_plural_repeats():
    assert data.topic_label(["graph", "graphs", "node", "nodes", "gnn"]) == "graph · node · gnn"


def test_enrich_adds_tone_topics_and_length(papers):
    enriched, topics = data.enrich_papers(papers, n_topics=2)
    assert {"words", "tone_score", "tone", "topic_id", "topic"} <= set(enriched.columns)
    assert len(topics) == 2 and all(t.terms for t in topics)
    assert enriched["tone_score"].between(-1, 1).all()
    assert set(enriched["topic_id"]) <= {0, 1}
    negative = enriched.loc[enriched["title"] == "Robust reinforcement learning", "tone"].item()
    assert negative == "negative"


def test_save_and_load_round_trip(tmp_path, papers):
    enriched, topics = data.enrich_papers(papers, n_topics=2)
    data.save(enriched, topics, tmp_path / "p.parquet", tmp_path / "t.json")
    assert pd.read_parquet(tmp_path / "p.parquet").shape == enriched.shape
    assert data.load_topics(tmp_path / "t.json") == topics


def test_search_ranks_the_matching_paper_first(papers):
    index = analysis.build_search_index(papers)
    hits = analysis.search(index, "graph neural networks molecules", k=3)
    first = papers.set_index("paper_id").loc[hits["paper_id"].iloc[0], "title"]
    assert first == "Graph neural networks for molecules"
    assert analysis.search(index, "   ").empty


def test_search_filters_before_keeping_the_best(papers):
    index = analysis.build_search_index(papers)
    query = "graph neural networks language"
    language = papers.loc[papers["title"] == "Language model pretraining", "paper_id"].to_numpy()
    assert language[0] not in analysis.search(index, query, k=1)["paper_id"].tolist()
    assert analysis.search(index, query, k=1, allowed_ids=language)["paper_id"].tolist() == language.tolist()
    assert analysis.search(index, query, allowed_ids=[]).empty


def test_top_terms_counts_papers_not_occurrences(papers):
    top = analysis.top_terms(analysis.paper_texts(papers), n=50)
    counts = dict(zip(top["term"], top["papers"]))
    assert counts["graph"] == 2  # "graph" appears in two papers
    assert "the" not in counts and "propose" not in counts  # stop words removed


def test_term_share_matches_whole_words(papers):
    shares = analysis.term_share(analysis.paper_texts(papers), ["graph", "Graph ", "transformer", ""])
    assert shares["term"].tolist() == ["graph", "transformer"]  # trimmed, lower-cased, deduplicated
    graph = shares.set_index("term").loc["graph"]
    assert graph["papers"] == 2 and graph["share"] == pytest.approx(33.33)


def test_arxiv_search_url_is_encoded():
    assert analysis.arxiv_search_url("A & B?") == "https://arxiv.org/search/?query=A+%26+B%3F&searchtype=title"


@pytest.fixture
def dashboard(monkeypatch):
    from streamlit.testing.v1 import AppTest

    # Always the sample, even when the full dataset has been prepared on this machine.
    monkeypatch.setattr(data, "PROCESSED_PATH", data.DATA_DIR / "absent.parquet")
    return AppTest.from_file("../app/app.py", default_timeout=120).run()


def test_dashboard_renders_with_the_sample(dashboard):
    assert not dashboard.exception
    assert [t.label for t in dashboard.tabs] == ["Overview", "Topics", "Tone", "Keywords", "Search"]
    dashboard.text_input[1].set_value("neural network").run()
    assert not dashboard.exception


def test_dashboard_search_respects_the_topic_filter(dashboard):
    topics = data.load_topics(data.SAMPLE_TOPICS_PATH)
    search_box = next(box for box in dashboard.text_input if box.label == "Search titles and abstracts")
    search_box.set_value("graph neural networks")
    for word in ("language", "image", "federated"):
        topic = next(t for t in topics if word in t.terms)
        dashboard.sidebar.multiselect[0].set_value([topic.id]).run()
        assert not dashboard.exception
        found = [m.value for m in dashboard.markdown if "Relevance" in m.value]
        assert len(found) == 10 and all(topic.label in text for text in found)
