
import streamlit as st
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(
    page_title="PaperPath",
    page_icon="📚",
    layout="wide"
)

@st.cache_resource
def load_resources():

    path = Path(__file__).parent / "papers.csv"
    df = pd.read_csv(path)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = (
        df["title"] + ". " + df["description"]
    ).tolist()

    embeddings = model.encode(texts)

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    return df, model, embeddings, vectorizer, tfidf_matrix


df, model, embeddings, vectorizer, tfidf_matrix = load_resources()

difficulty_map = {
    "Beginner": 1,
    "Intermediate": 2,
    "Advanced": 3
}

st.title("📚 PaperPath")

st.subheader("Intelligent Research Paper Discovery")

st.write(
    "Discover research papers based on your interests "
    "and preferred difficulty level."
)

c1, c2, c3 = st.columns(3)

c1.metric("Papers Indexed", len(df))
c2.metric("Research Domains", df["domain"].nunique())
c3.metric("Embedding Dimensions", embeddings.shape[1])

st.sidebar.header("Search Settings")

method = st.sidebar.radio(
    "Search Method",
    ["Personalized", "Semantic", "TF-IDF"]
)

level = st.sidebar.selectbox(
    "Preferred Difficulty",
    ["Beginner", "Intermediate", "Advanced"]
)

top_k = st.sidebar.slider(
    "Number of Results", 1, len(df), 5
)

query = st.text_input(
    "What do you want to research?",
    placeholder="e.g. Using neural networks to solve equations"
)

if st.button("Find Research Papers"):

    if not query.strip():

        st.warning("Please enter a research topic.")

    else:

        results = df.copy()

        if method == "TF-IDF":

            query_vector = vectorizer.transform([query])

            scores = cosine_similarity(
                query_vector, tfidf_matrix
            )[0]

        else:

            query_vector = model.encode([query])

            scores = cosine_similarity(
                query_vector, embeddings
            )[0]

        results["similarity"] = scores

        if method == "Personalized":

            user_difficulty = difficulty_map[level]

            paper_difficulty = results["difficulty"].map(
                difficulty_map
            )

            results["compatibility"] = (
                1 - abs(paper_difficulty - user_difficulty) / 2
            )

            results["final_score"] = (
                0.8 * results["similarity"]
                + 0.2 * results["compatibility"]
            )

        else:

            results["final_score"] = results["similarity"]

        results = results.sort_values(
            "final_score", ascending=False
        ).head(top_k)

        st.subheader("Recommended Papers")

        for rank, (_, paper) in enumerate(
            results.iterrows(), start=1
        ):

            with st.container(border=True):

                st.markdown(
                    f"### {rank}. {paper['title']}"
                )

                st.caption(
                    f"{paper['domain']} | {paper['difficulty']}"
                )

                st.write(paper["description"])

                st.write(
                    f"Relevance Score: {paper['similarity']:.4f}"
                )

                if method == "Personalized":

                    st.write(
                        f"Personalized Score: "
                        f"{paper['final_score']:.4f}"
                    )

                st.markdown(
                    f"[Read Research Paper]({paper['url']})"
                )

st.divider()

st.subheader("Search Performance")

comparison = pd.DataFrame({
    "Method": ["TF-IDF", "Semantic Search"],
    "Hit Rate@3": [0.75, 1.00],
    "MRR@3": [0.6875, 1.00]
})

st.dataframe(comparison, hide_index=True)

st.image(str(Path(__file__).parent / "evaluation.png"))
)

st.caption(
    "Evaluation based on 8 manually labelled test queries."
)

st.caption(
    "Prototype using 12 curated arXiv papers. "
    "Difficulty labels are manually assigned. "
    "Similarity scores are not probabilities."
)
