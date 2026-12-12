# Mini Search Engine

A from-scratch Information Retrieval engine built with Python 3.10+ standard library modules and a minimalist Streamlit web interface (`app.py`) for comparing **Simple Keyword Match** vs. **Cosine-Normalized TF-IDF** ranking and benchmarking query-time speedups against a **Brute-Force** linear scan.

## Project Structure

```text
├── app.py                     # Minimalist Streamlit UI (entry point)
├── requirements.txt           # streamlit
├── scripts/
│   └── fetch_corpus.py        # Fetches 150+ Wikipedia articles (+ offline fallback)
├── data/
│   ├── raw/                   # 150+ .txt articles
│   └── queries.txt            # 12 curated test queries
├── src/
│   ├── loader.py              # Corpus ingestion & Document dataclasses
│   ├── preprocessor.py        # NFKC normalization, tokenization & stop-word removal
│   ├── index.py               # Hash-map inverted index, smoothed IDF, L2 norms & JSON I/O
│   ├── rankers.py             # KeywordMatchRanker, TFIDFRanker & BruteForceRanker
│   ├── engine.py              # SearchEngine facade, snippet highlighter & nanosecond timer
│   └── analytics.py           # Side-by-side comparison metrics & scaling benchmarks
└── tests/
    ├── test_core.py           # Hand-calculated 3-doc math & edge-case tests
    ├── test_pipeline.py       # JSON save/reload & deterministic ranking tests
    └── test_perf.py           # Latency (<5 ms) & speedup vs. brute-force tests
```

## Quickstart

1. **Install Streamlit:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Fetch 150+ real Wikipedia articles into `data/raw/`:**
   ```bash
   python scripts/fetch_corpus.py
   ```
   *(If offline, use `python scripts/fetch_corpus.py --synthetic`, or launch the app directly — it automatically populates the corpus if `data/raw/` is empty.)*

3. **Run all unit, pipeline, and performance tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
