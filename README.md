# ML arXiv Papers Explorer

An interactive Streamlit dashboard to explore **112,569 machine-learning paper abstracts from arXiv**: which topics they cover, the tone they are written in, the words they use, and a search engine over titles and abstracts.

![Overview](images/overview.png)

## Features

| Tab | What it shows |
| :--- | :--- |
| **Overview** | Number of papers per topic and the distribution of abstract lengths |
| **Topics** | The 12 topics found in the corpus, the terms that define each one, and example papers |
| **Tone** | Sentiment score of every abstract (positive, neutral, negative), tone by topic, and the most positive and negative abstracts |
| **Keywords** | Most frequent words and two-word phrases, a word cloud, and a comparison of how many papers mention given terms |
| **Search** | Papers ranked by similarity to a free-text query, with a link to find each one on arXiv |

The sidebar filters (topic, tone, abstract length, words in the title) apply to every tab.

| Topics | Tone |
| :---: | :---: |
| ![Topics](images/topics.png) | ![Tone](images/tone.png) |
| **Keywords** | **Search** |
| ![Keywords](images/keywords.png) | ![Search](images/search.png) |

## How it works

1. **Data**: the CSV is downloaded from a pinned revision on Hugging Face, then titles and abstracts are cleaned (whitespace normalised, empty rows and duplicates removed).
2. **Tone**: each abstract gets a [VADER](https://github.com/cjhutto/vaderSentiment) compound score from −1 to +1; scores of at least +0.05 count as positive and at most −0.05 as negative.
3. **Topics**: a TF-IDF matrix of titles and abstracts is factorised with NMF into 12 topics; each paper is assigned its strongest topic, and each topic is named after its three most important distinct terms.
4. **Search**: TF-IDF vectors with one- and two-word terms, ranked by cosine similarity.

Steps 1 to 3 run once, in `scripts/prepare_data.py`, and are saved to `data/papers.parquet`. The dashboard only reads that file, so it starts quickly.

> Scientific abstracts are written in a neutral register, so the tone score mostly reflects words such as *improve* or *outperform* versus *fail* or *limitation*. 80% of abstracts score as positive.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The repository includes a 3,000-paper sample (`data/sample/`), so the dashboard runs straight away. To use the full dataset (a 140 MB download, then about 3 minutes of processing):

```bash
python -m scripts.prepare_data
```

Other options: `--csv path/to/ML-Arxiv-Papers.csv` to use a local copy, `--topics 15` to change the number of topics, `--sample 3000` to rebuild the sample.

## Project structure

```
app/app.py                 Streamlit dashboard
explorer/data.py           download, cleaning, tone and topic model
explorer/analysis.py       search, keyword counts, term comparison
scripts/prepare_data.py    builds data/papers.parquet and data/topics.json
data/sample/               3,000-paper sample used when the full data is absent
tests/                     unit tests and a dashboard smoke test
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Data and acknowledgements

- Dataset: [ML-ArXiv-Papers](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers), published on Hugging Face by [CShorten](https://huggingface.co/CShorten).
- The first version of this dashboard started from [a Streamlit template](https://github.com/rakibhhridoy/SentimentAnalysisInDashboard-WebApp) by [Rakib H. Hridoy](https://www.linkedin.com/in/rakibhhridoy), which has no licence file. The current version no longer contains its code or images, but the first commits of this repository do.

## License

Only these source files are under the [MIT License](LICENSES/MIT.txt), Copyright (c) 2026 Omar Kella:

- `app/app.py`
- `explorer/analysis.py`
- `explorer/data.py`
- `scripts/prepare_data.py`
- `tests/test_explorer.py`

Each one carries an SPDX license header. The MIT License covers them from the commit that added it, not in earlier commits. No other file in this repository is under the MIT License.

**Third-party data** keeps its own licenses:

- **ML-ArXiv-Papers**, sampled in `data/sample/`: [Academic Free License 3.0](LICENSES/AFL-3.0.txt)
- **arXiv titles and abstracts:** [CC0 1.0](LICENSES/CC0-1.0.txt)

See [the data notice](data/sample/NOTICE.md) for the changes made to the sample.

## Author

**Omar Kella** · [LinkedIn](https://www.linkedin.com/in/omar-kella/) · [GitHub](https://github.com/Kell1000)
