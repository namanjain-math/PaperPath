# PaperPath — Personalized Research Paper Recommender

PaperPath is a Python-based research discovery prototype that retrieves papers using natural-language queries and re-ranks them according to a user's preferred reading difficulty.

## Features

- Semantic retrieval using the pretrained `all-MiniLM-L6-v2` Sentence Transformer and 384-dimensional embeddings.
- TF-IDF keyword retrieval as a baseline.
- Cosine similarity ranking and difficulty-aware personalization.
- Streamlit interface with paper descriptions, relevance scores and original arXiv links.
- Retrieval evaluation using Hit Rate@3 and Mean Reciprocal Rank (MRR@3).

## How it works

1. Load the curated paper metadata from `papers.csv`.
2. Encode paper titles and short descriptions into vectors.
3. Encode the user's query and compute cosine similarity with paper vectors (or use TF-IDF in keyword mode).
4. In personalized mode, compute `final_score = 0.8 * similarity + 0.2 * compatibility`.
5. Sort by score and display the top results.

Difficulty levels are encoded as Beginner = 1, Intermediate = 2 and Advanced = 3. Compatibility is `1 - abs(paper_level - preferred_level) / 2`. The weights are manually chosen.

## Evaluation

| Search method | Hit Rate@3 | MRR@3 |
|---|---:|---:|
| TF-IDF | 0.7500 | 0.6875 |
| Semantic search | 1.0000 | 1.0000 |

![Retrieval evaluation](evaluation.png)

The results are from eight manually labelled queries over a curated collection of 12 arXiv papers across six research domains. Semantic search retrieved a designated relevant result at rank one for all eight queries. These are demonstration results, not evidence of general search accuracy or personalization quality.

## Run locally

Install Python, open a terminal in the project folder, and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. The first run requires internet access to download the pretrained model.

## Project structure

```text
app.py              # Streamlit interface and ranking logic
papers.csv          # Curated paper metadata
requirements.txt    # Python dependencies
evaluation.png      # Retrieval evaluation graph
PaperPath.ipynb     # Development and evaluation notebook
README.md           # Documentation
```

## Limitations and future improvements

- The dataset is small and static; the system searches titles and short descriptions rather than full papers.
- Reading difficulty is manually estimated, not independently validated.
- The benchmark is small and manually labelled; the ranking weights have not been tuned or validated on user feedback.
- Zero-score TF-IDF results can be returned when there are insufficient keyword matches; tied ranks depend on ordering.
- Future work could include live arXiv ingestion, a larger evaluation set and preference feedback.

## Tech stack

Python, Pandas, NumPy, Sentence Transformers, scikit-learn, Streamlit and Matplotlib.
