"""Minimalist Streamlit web interface for the Mini Search Engine."""

from __future__ import annotations

import html
import time
from pathlib import Path

import streamlit as st

from scripts.fetch_corpus import CURATED_QUERIES, ensure_corpus
from src.analytics import compare_query, run_scaling_benchmark
from src.engine import SearchEngine, SearchResult
from src.index import InvertedIndex
from src.loader import CorpusLoader, Document
from src.preprocessor import Preprocessor

RAW_DIR = Path("data/raw")
QUERIES_PATH = Path("data/queries.txt")

SAMPLE_QUERIES = [
    "space telescope launch",
    "neural network training",
    "apple market release",
    "history of the roman empire",
]

st.set_page_config(page_title="Mini Search Engine", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1140px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .result-card {
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 10px;
        padding: 0.95rem 1.1rem 0.65rem 1.1rem;
        margin-bottom: 0.45rem;
        background-color: rgba(128, 128, 128, 0.03);
    }
    .result-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.75rem;
        margin-bottom: 0.35rem;
    }
    .result-title {
        font-size: 1.02rem;
        font-weight: 600;
        line-height: 1.35;
    }
    .score-badge {
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        border: 1px solid rgba(128, 128, 128, 0.32);
        white-space: nowrap;
        opacity: 0.9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing articles...")
def load_engine_and_corpus() -> tuple[SearchEngine, list[Document], float]:
    """Load corpus (auto-populating if empty) and build the inverted index once."""
    ensure_corpus(RAW_DIR, QUERIES_PATH, prefer_synthetic=True, min_docs=150)
    documents = CorpusLoader.load_directory(RAW_DIR)
    preprocessor = Preprocessor()
    t0 = time.perf_counter_ns()
    index = InvertedIndex.build(documents, preprocessor)
    build_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    engine = SearchEngine(index=index, preprocessor=preprocessor, documents=documents)
    return engine, documents, build_ms


def load_benchmark_queries() -> list[str]:
    """Read curated queries from disk, falling back to built-in defaults."""
    if QUERIES_PATH.is_file():
        lines = [
            line.strip()
            for line in QUERIES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if lines:
            return lines
    return list(CURATED_QUERIES)


def _set_sample_query(sample: str) -> None:
    st.session_state["query_input"] = sample
    st.session_state["active_query"] = sample


def _render_result_card(rank: int, result: SearchResult, is_keyword: bool) -> None:
    score_label = (
        f"{int(round(result.score))} matches"
        if is_keyword
        else f"{result.score:.3f}"
    )
    safe_title = html.escape(result.title)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-header">
                <div class="result-title">{rank}. {safe_title}</div>
                <span class="score-badge">{score_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(result.snippet)
    with st.expander("Read full article"):
        st.write(result.full_text)


def main() -> None:
    engine, documents, build_ms = load_engine_and_corpus()

    st.title("Mini Search Engine")
    st.caption("Compare Simple Keyword Match vs. TF-IDF ranking over 100+ articles.")
    st.caption(f"{len(documents)} articles indexed • Built in {build_ms:.1f} ms")

    tab_search, tab_perf = st.tabs(["Search & Compare", "Query-Time Analysis"])

    with tab_search:
        col_q, col_k, col_btn = st.columns([6, 1.3, 1.2], vertical_alignment="bottom")
        with col_q:
            query_text = st.text_input(
                "Search",
                key="query_input",
                placeholder="Search articles (e.g., space telescope launch)...",
                label_visibility="collapsed",
            )
        with col_k:
            top_k = st.selectbox(
                "Top results",
                options=[3, 5, 10],
                index=1,
            )
        with col_btn:
            submitted = st.button("Search", type="primary", use_container_width=True)

        sample_cols = st.columns(len(SAMPLE_QUERIES))
        for col, sample in zip(sample_cols, SAMPLE_QUERIES):
            with col:
                st.button(
                    sample,
                    key=f"sample_{sample}",
                    on_click=_set_sample_query,
                    args=(sample,),
                    use_container_width=True,
                )

        if submitted:
            st.session_state["active_query"] = query_text

        active_query = st.session_state.get("active_query", "").strip()
        if active_query:
            comparison = compare_query(engine, active_query, top_k=top_k)
            kw_resp = comparison.keyword_response
            tf_resp = comparison.tfidf_response

            st.divider()
            m1, m2, m3 = st.columns(3)
            m1.metric("Keyword Match Time", f"{kw_resp.elapsed_ms:.2f} ms")
            m2.metric("TF-IDF Time", f"{tf_resp.elapsed_ms:.2f} ms")
            m3.metric("Top-k Overlap", f"{round(comparison.jaccard_overlap * 100)}%")

            if not kw_resp.results and not tf_resp.results:
                st.info("No matching articles found. Try different keywords.")
            else:
                left_col, right_col = st.columns(2, gap="large")
                with left_col:
                    st.subheader("Simple Keyword Match")
                    st.caption("Ranks by raw matched word count")
                    if not kw_resp.results:
                        st.info("No matching articles found. Try different keywords.")
                    else:
                        for idx, res in enumerate(kw_resp.results, start=1):
                            _render_result_card(idx, res, is_keyword=True)

                with right_col:
                    st.subheader("TF-IDF Ranking")
                    st.caption("Weights rare, specific words higher & normalizes document length")
                    if not tf_resp.results:
                        st.info("No matching articles found. Try different keywords.")
                    else:
                        for idx, res in enumerate(tf_resp.results, start=1):
                            _render_result_card(idx, res, is_keyword=False)

    with tab_perf:
        if st.button("Run Latency Benchmark", type="primary"):
            with st.spinner("Running scaling benchmark..."):
                bench_queries = load_benchmark_queries()
                st.session_state["benchmark_rows"] = run_scaling_benchmark(
                    documents=documents,
                    queries=bench_queries,
                    sizes=(50, 100, 250, 500),
                    runs=30,
                )

        rows = st.session_state.get("benchmark_rows")
        if rows:
            latest = rows[-1]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("TF-IDF Avg Latency", f"{latest['tfidf_ms']:.3f} ms")
            c2.metric("Brute-Force Avg Latency", f"{latest['brute_force_ms']:.3f} ms")
            c3.metric("Inverted Index Speedup", f"{latest['speedup']:.1f}x faster")
            c4.metric("Index Build Time", f"{latest['index_build_ms']:.1f} ms")

            st.divider()
            chart_data = [
                {
                    "Documents": row["documents"],
                    "Brute-Force Scan": row["brute_force_ms"],
                    "Inverted Index (Keyword)": row["keyword_ms"],
                    "Inverted Index (TF-IDF)": row["tfidf_ms"],
                }
                for row in rows
            ]
            st.line_chart(
                chart_data,
                x="Documents",
                y=[
                    "Brute-Force Scan",
                    "Inverted Index (Keyword)",
                    "Inverted Index (TF-IDF)",
                ],
                y_label="Average Query Time (ms)",
            )

            table_data = [
                {
                    "Documents": row["documents"],
                    "Index Build (ms)": f"{row['index_build_ms']:.2f}",
                    "Brute-Force (ms)": f"{row['brute_force_ms']:.4f}",
                    "Keyword Match (ms)": f"{row['keyword_ms']:.4f}",
                    "TF-IDF (ms)": f"{row['tfidf_ms']:.4f}",
                    "Speedup": f"{row['speedup']:.1f}x",
                }
                for row in rows
            ]
            st.dataframe(table_data, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
