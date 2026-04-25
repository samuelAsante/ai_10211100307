"""
retrieval.py — Custom Vector Store & Hybrid Retrieval
======================================================
Student: Samuel Owusu Asante | Roll: 10211100307 | CS4241

CustomVectorStore
    In-memory brute-force cosine search over numpy embeddings.  Suitable
    for corpora up to ~50 K chunks without external infrastructure.

HybridRetriever
    Re-ranks vector results by blending cosine similarity with TF-IDF
    keyword scores and applying domain-specific score boosts:
      +0.05 if a budget query hits a PDF chunk (or election query hits CSV)
      +0.03 if the query's explicit year matches chunk metadata

Failure Case Demo
    get_failure_case_demo() shows that pure vector search returns non-zero
    scores even for completely off-topic queries because cosine similarity
    is relative.  The relevance threshold + prompt abstention guard are
    the defence.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

RELEVANCE_THRESHOLD = 0.05


class CustomVectorStore:
    """In-memory cosine-similarity vector index backed by numpy."""

    def __init__(self):
        self.embeddings: np.ndarray | None = None
        self.docs: list[dict] | None = None

    def add(self, embeddings: np.ndarray, docs: list[dict]) -> None:
        self.embeddings = np.array(embeddings, dtype=np.float32)
        self.docs = docs

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict]:
        qv = np.array(query_vector, dtype=np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(qv) + 1e-9
        scores = (self.embeddings @ qv) / norms
        idx = np.argsort(scores)[::-1][:top_k]
        return [{"doc": self.docs[i], "score": float(scores[i])} for i in idx]

    def get_failure_case_demo(self, query_vector: np.ndarray, top_k: int = 3) -> dict:
        results = self.search(query_vector, top_k=top_k)
        max_score = max((r["score"] for r in results), default=0.0)
        return {
            "results": results,
            "max_score": round(max_score, 4),
            "is_relevant": max_score >= RELEVANCE_THRESHOLD,
            "threshold_used": RELEVANCE_THRESHOLD,
            "explanation": (
                "Pure vector search always returns the closest docs. "
                "For an out-of-domain query the max score is {:.4f} which is {} "
                "the relevance threshold ({:.2f}). "
                "Fix: the prompt abstention guard rejects responses when no source "
                "tag is present, and hybrid re-ranking further depresses scores for "
                "truly irrelevant queries."
            ).format(
                max_score,
                "ABOVE" if max_score >= RELEVANCE_THRESHOLD else "BELOW",
                RELEVANCE_THRESHOLD,
            ),
        }


class HybridRetriever:
    """
    Hybrid keyword + vector retriever with domain-aware scoring.

    Fits a TF-IDF model on all document texts at init time, then blends
    keyword scores with incoming vector scores at query time.
    """

    def __init__(self, docs: list[dict], alpha: float = 0.75):
        self.docs = docs
        self.alpha = alpha
        self.index_by_id: dict[str, int] = {d["id"]: i for i, d in enumerate(docs)}
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.doc_texts = [d["text"] for d in docs]
        self.tfidf = self.vectorizer.fit_transform(self.doc_texts)

    def keyword_scores(self, query: str) -> np.ndarray:
        q = self.vectorizer.transform([query])
        return (self.tfidf @ q.T).toarray().ravel()

    def rerank(self, vector_results: list[dict], query: str, alpha: float | None = None) -> list[dict]:
        _alpha = alpha if alpha is not None else self.alpha
        kw = self.keyword_scores(query)
        q_lower = query.lower()
        rescored = []

        budget_terms = ["budget", "fiscal", "deficit", "revenue", "policy", "tax"]
        election_terms = ["votes", "region", "candidate", "election", "ndc", "npp",
                          "presidential", "won", "winner"]

        import re as _re
        year_m = _re.search(r"\b(19|20)\d{2}\b", query)

        for item in vector_results:
            doc = item["doc"]
            vec_score = item["score"]
            idx = self.index_by_id[doc["id"]]
            kscore = float(kw[idx])
            blended = _alpha * vec_score + (1 - _alpha) * kscore

            md = doc.get("metadata", {})
            source = md.get("source", "")
            boost = 0.0
            if any(t in q_lower for t in budget_terms) and source == "pdf":
                boost += 0.05
            if any(t in q_lower for t in election_terms) and source == "csv":
                boost += 0.05
            if year_m and "year" in md:
                if str(md["year"]) == year_m.group(0):
                    boost += 0.03

            rescored.append({
                "doc": doc,
                "score": blended + boost,
                "vector_score": vec_score,
                "keyword_score": kscore,
                "domain_boost": boost,
            })

        rescored.sort(key=lambda x: x["score"], reverse=True)
        return rescored
