# SPDX-FileCopyrightText: 2026 Omar Kella
# SPDX-License-Identifier: MIT

"""ML arXiv Papers Explorer: topics, tone and search over machine-learning abstracts.

Run from the project root:  streamlit run app/app.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

# `streamlit run app/app.py` only puts app/ on the import path; add the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explorer import analysis, data  # noqa: E402

st.set_page_config(page_title="ML arXiv Papers Explorer", page_icon="📄", layout="wide")

TONE_COLORS = {"positive": "#2f9e44", "neutral": "#868e96", "negative": "#c92a2a"}
TONE_ORDER = ["positive", "neutral", "negative"]
ACCENT = "#b31b1b"

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1280px;}
      .hero h1 {font-size: 2.3rem; line-height: 1.1; margin: 0 0 .35rem 0;}
      .hero p {color: #5c5f66; font-size: 1.05rem; margin: 0;}
      div[data-testid="stMetric"] {background: var(--secondary-background-color);
        border-radius: 10px; padding: .8rem 1rem;}
      .paper-meta {color: #5c5f66; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading papers ...")
def load() -> tuple[pd.DataFrame, list, bool]:
    return data.load_papers()


@st.cache_resource(show_spinner="Building the search index ...")
def search_index(_papers: pd.DataFrame, n_papers: int) -> analysis.SearchIndex:
    return analysis.build_search_index(_papers)


papers, topics, is_sample = load()
topic_labels = {t.id: t.label for t in topics}

# ---------------------------------------------------------------- header
st.markdown(
    f"""
    <div class="hero">
      <h1>ML arXiv Papers Explorer</h1>
      <p>Topics, tone and search across {len(papers):,} machine-learning paper abstracts from arXiv.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
if is_sample:
    st.info(
        "You are viewing the small sample shipped with the repository. "
        "Run `python -m scripts.prepare_data` to build the full dataset.",
        icon="ℹ️",
    )

# ---------------------------------------------------------------- filters
with st.sidebar:
    st.header("Filters")
    chosen_topics = st.multiselect(
        "Topics", options=[t.id for t in topics], format_func=topic_labels.get,
        placeholder="All topics",
    )
    chosen_tones = st.multiselect("Tone", TONE_ORDER, placeholder="All tones")
    lo, hi = int(papers["words"].min()), int(papers["words"].max())
    words_range = st.slider("Abstract length (words)", lo, hi, (lo, hi))
    title_filter = st.text_input("Title contains", placeholder="e.g. transformer")

    st.divider()
    st.caption(
        "Data: [ML-ArXiv-Papers](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers) "
        "by [CShorten](https://huggingface.co/CShorten) on Hugging Face. "
        "Tone is the VADER sentiment score of each abstract; topics come from an NMF model."
    )

view = papers[papers["words"].between(*words_range)]
if chosen_topics:
    view = view[view["topic_id"].isin(chosen_topics)]
if chosen_tones:
    view = view[view["tone"].isin(chosen_tones)]
if title_filter.strip():
    view = view[view["title"].str.contains(title_filter.strip(), case=False, regex=False)]

if view.empty:
    st.warning("No paper matches these filters. Widen them in the sidebar.")
    st.stop()

# ---------------------------------------------------------------- KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Papers", f"{len(view):,}", help="Papers matching the sidebar filters")
k2.metric("Topics", view["topic_id"].nunique())
k3.metric("Median abstract", f"{int(view['words'].median())} words")
k4.metric("Positive tone", f"{(view['tone'] == 'positive').mean():.0%}")

overview, topics_tab, tone_tab, keywords_tab, search_tab = st.tabs(
    ["Overview", "Topics", "Tone", "Keywords", "Search"]
)

# ---------------------------------------------------------------- overview
with overview:
    left, right = st.columns([3, 2])
    share = (
        view.groupby("topic", as_index=False).size().sort_values("size")
        .rename(columns={"size": "papers"})
    )
    left.subheader("Papers per topic")
    fig = px.bar(share, x="papers", y="topic", orientation="h", color_discrete_sequence=[ACCENT])
    fig.update_layout(height=460, margin=dict(l=0, r=10, t=10, b=0), yaxis_title=None)
    left.plotly_chart(fig, width="stretch")

    right.subheader("Abstract length")
    fig = px.histogram(view, x="words", nbins=40, color_discrete_sequence=["#495057"])
    fig.update_layout(height=460, margin=dict(l=0, r=10, t=10, b=0), xaxis_title="words", yaxis_title="papers")
    right.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- topics
with topics_tab:
    topic_id = st.selectbox("Topic", [t.id for t in topics], format_func=topic_labels.get)
    topic = next(t for t in topics if t.id == topic_id)
    in_topic = view[view["topic_id"] == topic_id]

    left, right = st.columns([2, 3])
    left.subheader("Defining terms")
    terms = pd.DataFrame({"term": topic.terms, "weight": topic.weights}).iloc[::-1]
    fig = px.bar(terms, x="weight", y="term", orientation="h", color_discrete_sequence=[ACCENT])
    fig.update_layout(height=420, margin=dict(l=0, r=10, t=10, b=0), yaxis_title=None)
    left.plotly_chart(fig, width="stretch")

    right.subheader(f"{len(in_topic):,} papers in this topic")
    if in_topic.empty:
        right.write("No paper of this topic matches the current filters.")
    for _, row in in_topic.sample(n=min(6, len(in_topic)), random_state=1).iterrows():
        with right.expander(row["title"]):
            st.markdown(f"<div class='paper-meta'>Tone: {row['tone']} ({row['tone_score']:+.2f}) · "
                        f"{row['words']} words</div>", unsafe_allow_html=True)
            st.write(row["abstract"])
            st.link_button("Find on arXiv", analysis.arxiv_search_url(row["title"]))

# ---------------------------------------------------------------- tone
with tone_tab:
    left, right = st.columns(2)
    left.subheader("Tone score distribution")
    fig = px.histogram(view, x="tone_score", color="tone", nbins=40,
                       color_discrete_map=TONE_COLORS, category_orders={"tone": TONE_ORDER})
    fig.update_layout(height=420, margin=dict(l=0, r=10, t=10, b=0),
                      xaxis_title="VADER compound score", yaxis_title="papers", legend_title=None)
    left.plotly_chart(fig, width="stretch")

    right.subheader("Tone by topic")
    by_topic = view.groupby(["topic", "tone"], as_index=False).size()
    by_topic["share"] = by_topic["size"] / by_topic.groupby("topic")["size"].transform("sum")
    fig = px.bar(by_topic, x="share", y="topic", color="tone", orientation="h",
                 color_discrete_map=TONE_COLORS, category_orders={"tone": TONE_ORDER})
    fig.update_layout(height=420, margin=dict(l=0, r=10, t=10, b=0), xaxis_tickformat=".0%",
                      xaxis_title=None, yaxis_title=None, legend_title=None)
    right.plotly_chart(fig, width="stretch")

    st.caption("Scientific abstracts are written in a neutral register; the score mostly reflects "
               "words such as *improve* or *outperform* versus *fail* or *limitation*.")
    pos, neg = st.columns(2)
    for column, title, rows in (
        (pos, "Most positive abstracts", view.nlargest(3, "tone_score")),
        (neg, "Most negative abstracts", view.nsmallest(3, "tone_score")),
    ):
        column.subheader(title)
        for _, row in rows.iterrows():
            with column.expander(f"{row['tone_score']:+.2f} · {row['title']}"):
                st.write(row["abstract"])

# ---------------------------------------------------------------- keywords
with keywords_tab:
    texts = analysis.paper_texts(view.sample(n=min(len(view), 20000), random_state=0))
    left, right = st.columns(2)
    ngram = left.radio("Terms", ["Words", "Two-word phrases"], horizontal=True)
    top = analysis.top_terms(texts, n=20, ngram=(1, 1) if ngram == "Words" else (2, 2))
    fig = px.bar(top.iloc[::-1], x="papers", y="term", orientation="h", color_discrete_sequence=[ACCENT])
    fig.update_layout(height=520, margin=dict(l=0, r=10, t=10, b=0), yaxis_title=None)
    left.plotly_chart(fig, width="stretch")

    right.subheader("Word cloud")
    if not top.empty:
        from wordcloud import WordCloud

        cloud = WordCloud(width=800, height=520, background_color="white", colormap="Reds",
                          stopwords=set(analysis.STOP_WORDS)).generate(" ".join(texts))
        cloud_fig, ax = plt.subplots(figsize=(8, 5.2))
        ax.imshow(cloud, interpolation="bilinear")
        ax.axis("off")
        right.pyplot(cloud_fig)
        plt.close(cloud_fig)

    st.subheader("Compare terms")
    wanted = st.text_input("Terms, separated by commas", "transformer, convolutional, reinforcement, graph")
    shares = analysis.term_share(analysis.paper_texts(view), wanted.split(","))
    if not shares.empty:
        fig = px.bar(shares, x="term", y="share", text="share", color_discrete_sequence=[ACCENT])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0),
                          yaxis_title="% of papers mentioning the term", xaxis_title=None)
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- search
with search_tab:
    query = st.text_input("Search titles and abstracts", placeholder="e.g. graph neural networks for molecules")
    if query.strip():
        index = search_index(papers, len(papers))
        hits = analysis.search(index, query, k=10, allowed_ids=view["paper_id"].to_numpy())
        results = hits.merge(view, on="paper_id")
        if results.empty:
            st.write("No matching paper with the current filters.")
        for _, row in results.iterrows():
            with st.expander(f"{row['title']}"):
                st.markdown(f"<div class='paper-meta'>Relevance {row['score']:.2f} · {row['topic']} · "
                            f"tone {row['tone']}</div>", unsafe_allow_html=True)
                st.write(row["abstract"])
                st.link_button("Find on arXiv", analysis.arxiv_search_url(row["title"]))
    else:
        st.caption("Results are ranked by TF-IDF similarity and respect the sidebar filters.")
