"""
embedding.py — Custom Offline Embedding Pipeline
==================================================
Student: Samuel Owusu Asante | Roll: 10211100307 | CS4241

Converts text into fixed-length dense vectors using sklearn's
HashingVectorizer with bigram tokenisation and L2 normalisation.

Design decisions:
  - HashingVectorizer avoids vocabulary fitting, so new queries embed
    identically at inference time with zero API dependency.
  - Bigram range (1, 2) captures adjacent word pairs ("fiscal deficit",
    "John Mahama") that are critical for this domain.
  - L2 normalisation places all vectors on the unit hypersphere, making
    cosine similarity equivalent to a fast dot product.
  - 4096 hash buckets balance collision probability against memory
    (4096 x float32 = 16 KB per document).
"""

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class EmbeddingPipeline:
    """Lightweight, offline embedding pipeline for GhanaLens."""

    def __init__(self, n_features: int = 4096):
        self.n_features = n_features
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm=None,
            ngram_range=(1, 2),
            stop_words="english",
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        mat = self.vectorizer.transform(texts).astype(np.float32)
        return normalize(mat, norm="l2", axis=1).toarray()

    def embed_query(self, query: str) -> np.ndarray:
        mat = self.vectorizer.transform([query]).astype(np.float32)
        return normalize(mat, norm="l2", axis=1).toarray()[0]

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        matrix = self.embed_documents(texts)
        return [matrix[i] for i in range(matrix.shape[0])]

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-9
        return float(np.dot(vec_a, vec_b) / denom)
