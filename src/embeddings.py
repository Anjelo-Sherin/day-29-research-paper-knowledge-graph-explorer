"""
GraphScholar AI — Semantic Embedding & Similarity Engine
Builds L2-normalized dense latent semantic vectors (TF-IDF + TruncatedSVD)
for research papers, computes SIMILAR_TO knowledge graph edges, and powers
instant semantic search across titles and abstracts.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


class SemanticEmbeddingEngine:
    """Computes dense semantic embeddings and similarity links for papers."""

    def __init__(self, n_components: int = 16):
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=3500,
            sublinear_tf=True,
        )
        self.svd: TruncatedSVD | None = None
        self.paper_ids: List[str] = []
        self.embeddings: np.ndarray = np.empty((0, 0))
        self.tfidf_matrix = None

    def fit(self, papers: List[Dict]) -> None:
        """Fit embeddings over the full paper corpus."""
        if not papers:
            self.paper_ids = []
            self.embeddings = np.empty((0, 0))
            return

        self.paper_ids = [p["id"] for p in papers]
        corpus = [
            f"{p.get('title', '')} {p.get('title', '')} {p.get('category', '')} "
            f"{p.get('abstract', '')} {' '.join(p.get('methods', []))} "
            f"{' '.join(p.get('concepts', []))} {' '.join(p.get('datasets', []))}"
            for p in papers
        ]

        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        # Combine raw TF-IDF similarity with dense SVD projection for high precision & semantic recall
        max_dim = min(self.n_components, self.tfidf_matrix.shape[0] - 1, self.tfidf_matrix.shape[1] - 1)
        if max_dim >= 4:
            self.svd = TruncatedSVD(n_components=max_dim, random_state=42)
            dense = self.svd.fit_transform(self.tfidf_matrix)
            self.embeddings = normalize(dense, norm="l2")
        else:
            self.svd = None
            self.embeddings = normalize(self.tfidf_matrix.toarray(), norm="l2")

    def compute_similarity_edges(
        self,
        threshold: float = 0.24,
        max_per_paper: int = 4,
    ) -> List[Tuple[str, str, float]]:
        """
        Return undirected semantic similarity pairs (paper_a, paper_b, score)
        blending lexical TF-IDF cosine similarity and dense SVD cosine similarity.
        """
        n = len(self.paper_ids)
        if n < 2 or self.tfidf_matrix is None:
            return []

        tfidf_sim = cosine_similarity(self.tfidf_matrix)
        dense_sim = cosine_similarity(self.embeddings)
        blended = 0.35 * tfidf_sim + 0.65 * np.clip(dense_sim, 0.0, 1.0)
        np.fill_diagonal(blended, 0.0)

        edge_map: Dict[Tuple[str, str], float] = {}
        for i in range(n):
            row = blended[i]
            top_indices = np.argsort(row)[::-1][:max_per_paper]
            for j in top_indices:
                score = float(row[j])
                if score >= threshold:
                    a, b = self.paper_ids[i], self.paper_ids[j]
                    pair = (a, b) if a < b else (b, a)
                    edge_map[pair] = max(edge_map.get(pair, 0.0), round(score, 3))

        edges = [(a, b, s) for (a, b), s in edge_map.items()]
        edges.sort(key=lambda x: x[2], reverse=True)
        return edges

    def semantic_search(self, query: str, top_k: int = 8) -> List[Tuple[str, float]]:
        """Rank papers by semantic similarity to a free-text query."""
        if not self.paper_ids or not query.strip() or self.tfidf_matrix is None:
            return []

        q_tfidf = self.vectorizer.transform([query])
        tfidf_scores = cosine_similarity(q_tfidf, self.tfidf_matrix).ravel()

        if self.svd is not None:
            q_dense = normalize(self.svd.transform(q_tfidf), norm="l2")
            dense_scores = np.clip(cosine_similarity(q_dense, self.embeddings).ravel(), 0.0, 1.0)
            scores = 0.6 * tfidf_scores + 0.4 * dense_scores
        else:
            scores = tfidf_scores

        order = np.argsort(scores)[::-1][:top_k]
        return [
            (self.paper_ids[idx], round(float(scores[idx]), 3))
            for idx in order
            if float(scores[idx]) > 0.03
        ]
