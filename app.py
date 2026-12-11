
import streamlit as st
from pypdf import PdfReader

from src.embeddings import SemanticSearch
from src.keyword_search import KeywordSearch
from src.hybrid_search import HybridSearch
from src.reranker import ReRanker


st.set_page_config(
    page_title="SmartSearch AI",
    page_icon="🔎",
    layout="wide"
)


@st.cache_resource
def load_models():
    semantic = SemanticSearch()
    reranker = ReRanker()
    return semantic, reranker


st.title("🔎 SmartSearch AI")
st.subheader("Hybrid Semantic Search Engine")
st.write(
    "Search recipes, news, legal documents and course material "
    "using AI-powered hybrid search."
)


# Category selection
category = st.selectbox(
    "Select your search domain",
    ["Course Material", "Recipes", "News Articles", "Legal Documents"]
)


# File upload
uploaded_files = st.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)


def extract_text(file):

    if file.name.endswith(".pdf"):
        reader = PdfReader(file)

        return [
            page.extract_text()
            for page in reader.pages
            if page.extract_text()
        ]

    content = file.read().decode("utf-8", errors="ignore")

    return [content]


documents = []

if uploaded_files:

    for file in uploaded_files:
        documents.extend(extract_text(file))


# Search input
query = st.text_input(
    "Enter your search query",
    placeholder="Example: Explain machine learning concepts"
)


search_type = st.selectbox(
    "Search method",
    ["Hybrid Search", "Semantic Search", "Keyword Search"]
)


if st.button("🔍 Search", use_container_width=True):

    if not documents:
        st.warning("Please upload at least one document.")

    elif not query.strip():
        st.warning("Please enter a search query.")

    else:
        with st.spinner("Searching documents..."):

            semantic, reranker = load_models()

            semantic.build_index(documents)

            keyword = KeywordSearch()
            keyword.build_index(documents)

            hybrid = HybridSearch(semantic, keyword)

            if search_type == "Semantic Search":
                results = semantic.search(query, top_k=10)

            elif search_type == "Keyword Search":
                results = keyword.search(query, top_k=10)

            else:
                results = hybrid.search(query, top_k=10)

            final_results = reranker.rerank(
                query,
                results,
                top_k=5
            )

        st.success(f"Found {len(final_results)} relevant results!")

        for i, result in enumerate(final_results, 1):

            with st.container(border=True):

                st.markdown(f"### Result {i}")

                st.write(result["document"])

                st.caption(
                    f"Re-ranking score: {result['score']:.4f}"
                )


if st.button("Clear Search"):
    st.rerun()
